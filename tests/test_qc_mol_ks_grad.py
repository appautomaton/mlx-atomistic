"""Analytical molecular RI-RKS/RI-UKS nuclear gradient, Becke weight, and KSForceTerm tests."""

from __future__ import annotations

import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic.qc.mol_ks_grad as _mol_ks_grad_mod
from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc._gto_grad_kernels import (
    contract_eri_2c_gradient,
    contract_eri_3c_gradient,
)
from mlx_atomistic.qc.basis import default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.grad import QCForceTerm, run_rhf_gradient
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import MolecularGrid, build_molecular_grid, eval_ao_on_grid
from mlx_atomistic.qc.mol_ks import (
    RKSConfig,
    RKSResult,
    UKSConfig,
    UKSResult,
    build_ri_b_lr_tensor,
    compute_eri_2c_lr,
    compute_eri_3c_lr,
    run_ri_rks,
    run_ri_uks,
    run_rks,
    run_uks,
)
from mlx_atomistic.qc.mol_ks_grad import (
    KSForceTerm,
    RKSGradientResult,
    UKSGradientResult,
    contract_becke_weight_gradient,
    contract_eri_2c_lr_gradient,
    contract_eri_3c_lr_gradient,
    contract_xc_gradient_rks,
    contract_xc_gradient_uks,
    eval_ao_on_grid_deriv2,
    ri_rks_gradient,
    ri_uks_gradient,
    run_rks_gradient,
    run_uks_gradient,
)
from mlx_atomistic.qc.mol_tda_grad import contract_tda_xc_gradient_rks, run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import run_ri_tda, run_ri_tddft, run_ri_utda
from mlx_atomistic.qc.mol_xc import build_vxc_matrix, build_vxc_matrix_uks, resolve_functional
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem

ALL_FUNCTIONALS = ("lda", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp")


def _bent_h2o() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.45, 1.12],
            [0.10, -1.40, 1.08],
        ],
        unit="bohr",
    )


def _oh_radical() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["O", "H"],
        [[0.0, 0.0, 0.0], [0.12, -0.18, 1.85]],
        spin=1,
        unit="bohr",
    )


def _ch2_triplet() -> MolecularSystem:
    return MolecularSystem.from_positions(
        ["C", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.85, 0.85],
            [0.06, -1.80, 0.88],
        ],
        spin=2,
        unit="bohr",
    )


def _tight_rks_cfg(functional: str, grid_level: str = "coarse") -> RKSConfig:
    return RKSConfig(
        functional=functional,
        grid_level=grid_level,  # type: ignore[arg-type]
        max_iterations=150,
        energy_tol=1e-12,
        density_tol=1e-10,
        grad_tol=1e-10,
    )


def _tight_uks_cfg(functional: str, grid_level: str = "coarse") -> UKSConfig:
    return UKSConfig(
        functional=functional,
        grid_level=grid_level,  # type: ignore[arg-type]
        max_iterations=200,
        energy_tol=1e-12,
        density_tol=1e-10,
        grad_tol=1e-10,
    )


def _displaced_system(
    system: MolecularSystem,
    atom_idx: int,
    axis: int,
    delta: float,
) -> MolecularSystem:
    pos = system.positions_bohr.copy()
    pos[atom_idx, axis] += delta
    return MolecularSystem.from_positions(
        system.symbols,
        pos,
        charge=system.charge,
        spin=system.spin,
        unit="bohr",
    )


def test_eval_ao_on_grid_deriv2_matches_fd_spherical_and_cartesian() -> None:
    """Verify deriv=2 AO values, gradients, and Hessians across s, p, d, f shells."""

    mol = _bent_h2o()
    pts = np.array(
        [[0.31, -0.68, 0.52], [1.05, 0.41, -0.23], [-0.42, 0.87, 1.29]],
        dtype=np.float64,
    )
    h = 1e-5
    hess_idx = {(0, 0): 4, (0, 1): 5, (0, 2): 6, (1, 1): 7, (1, 2): 8, (2, 2): 9}

    for basis_name in ("def2-svp", "def2-tzvp"):
        for spherical in (True, False):
            basis = load_basis(mol, basis_name, spherical=spherical)
            ao2 = eval_ao_on_grid_deriv2(basis, pts)
            ao1 = eval_ao_on_grid(basis, pts, deriv=1)
            assert ao2.shape == (10, pts.shape[0], basis.n_ao)
            assert np.max(np.abs(ao2[:4] - ao1)) < 1e-14
            assert eval_ao_on_grid_deriv2(basis, np.empty((0, 3))).shape == (10, 0, basis.n_ao)

            for a in range(3):
                step = np.zeros(3, dtype=np.float64)
                step[a] = h
                fd = (
                    -eval_ao_on_grid(basis, pts + 2.0 * step[None, :], deriv=1)[1:4]
                    + 8.0 * eval_ao_on_grid(basis, pts + step[None, :], deriv=1)[1:4]
                    - 8.0 * eval_ao_on_grid(basis, pts - step[None, :], deriv=1)[1:4]
                    + eval_ao_on_grid(basis, pts - 2.0 * step[None, :], deriv=1)[1:4]
                ) / (12.0 * h)
                for b in range(a, 3):
                    err = float(np.max(np.abs(ao2[hess_idx[(a, b)]] - fd[b])))
                    assert err < 1e-10, f"{basis_name} sph={spherical} ({a},{b}): err={err:.3e}"


def test_becke_weight_derivative_fd_parity_and_invariance() -> None:
    """Verify exact analytical dw_g / dR_B against finite differences on heteroatomic systems."""

    cases = (
        ("LiH", ["Li", "H"], [[0.0, 0.0, 0.0], [0.21, -0.13, 3.02]], 0),
        ("OH-", ["O", "H"], [[0.0, 0.0, 0.0], [0.15, -0.22, 1.82]], -1),
        (
            "H2O",
            ["O", "H", "H"],
            [[0.0, 0.0, 0.0], [0.0, 1.45, 1.12], [0.10, -1.40, 1.08]],
            0,
        ),
    )
    h = 1e-5
    for label, syms, pos, charge in cases:
        mol = MolecularSystem.from_positions(syms, pos, charge=charge, unit="bohr")
        grid = build_molecular_grid(
            mol,
            level="coarse",
            n_radial=10,
            angular_degree=5,
            weight_cutoff=0.0,
        )
        raw_vals = np.exp(-0.5 * np.sum(grid.coords_bohr**2, axis=1))
        vals = raw_vals / max(1.0, float(np.dot(grid.weights, raw_vals)))

        grad_ana = contract_becke_weight_gradient(mol, grid, vals)
        assert float(np.max(np.abs(np.sum(grad_ana, axis=0)))) < 1e-14

        grad_fd = np.zeros_like(grad_ana)
        for a in range(mol.n_atoms):
            for k in range(3):
                gp = build_molecular_grid(
                    _displaced_system(mol, a, k, +h),
                    level="coarse",
                    n_radial=10,
                    angular_degree=5,
                    weight_cutoff=0.0,
                )
                gm = build_molecular_grid(
                    _displaced_system(mol, a, k, -h),
                    level="coarse",
                    n_radial=10,
                    angular_degree=5,
                    weight_cutoff=0.0,
                )
                grad_fd[a, k] = float(np.dot(gp.weights - gm.weights, vals)) / (2.0 * h)

        err = float(np.max(np.abs(grad_ana - grad_fd)))
        assert err < 1e-10, f"{label} Becke weight derivative err={err:.3e}"

    # Verify unsorted atom_indices in a custom MolecularGrid match sorted order exactly.
    mol_h2o = _bent_h2o()
    grid_sorted = build_molecular_grid(
        mol_h2o,
        level="coarse",
        n_radial=8,
        angular_degree=5,
        weight_cutoff=0.0,
    )
    perm = np.arange(grid_sorted.n_grid)[::-1]
    grid_rev = MolecularGrid(
        coords_bohr=grid_sorted.coords_bohr[perm],
        weights=grid_sorted.weights[perm],
        atom_indices=grid_sorted.atom_indices[perm],
        level=grid_sorted.level,
        atom_positions_bohr=mol_h2o.positions_bohr,
        atomic_numbers=np.array(mol_h2o.atomic_numbers),
    )
    vals_s = np.exp(-0.4 * np.sum(grid_sorted.coords_bohr**2, axis=1))
    g_sorted = contract_becke_weight_gradient(mol_h2o, grid_sorted, vals_s)
    g_rev = contract_becke_weight_gradient(mol_h2o, grid_rev, vals_s[perm])
    assert float(np.max(np.abs(g_sorted - g_rev))) < 1e-14


def test_xc_ao_pulay_fixed_grid_and_moving_grid_fd_parity() -> None:
    """Verify fixed-grid and moving-grid AO XC gradients to < 1e-10 Ha/Bohr."""

    mol = _bent_h2o()
    basis = load_basis(mol, "sto-3g")
    grid = build_molecular_grid(mol, level="coarse", n_radial=10, angular_degree=5)
    # Finite differences below hold these points still while the atoms move.
    free_grid = replace(grid, atom_positions_bohr=None, atomic_numbers=None)
    rks_ref = run_ri_rks(mol, basis, functional="pbe", grid=grid, config=_tight_rks_cfg("pbe"))
    d_fixed = rks_ref.density_matrix
    # 4-point Richardson FD eliminates O(h^2) truncation from sharp 1s core shells.
    h = 1e-4

    def _richardson(eval_fn) -> float:
        return (
            -eval_fn(2.0 * h) + 8.0 * eval_fn(h) - 8.0 * eval_fn(-h) + eval_fn(-2.0 * h)
        ) / (12.0 * h)

    coords_check = ((0, 2), (1, 1), (2, 0))
    for func in ("lda", "pbe", "cam-b3lyp"):
        g_fixed, g_wt_zero = contract_xc_gradient_rks(
            mol,
            basis,
            grid,
            d_fixed,
            func,
            include_grid_translation=False,
            include_weight_gradient=False,
        )
        assert float(np.max(np.abs(g_wt_zero))) == 0.0

        g_moving, _ = contract_xc_gradient_rks(
            mol,
            basis,
            grid,
            d_fixed,
            func,
            include_grid_translation=True,
            include_weight_gradient=False,
        )
        assert float(np.max(np.abs(np.sum(g_moving, axis=0)))) < 1e-14

        for a, k in coords_check:
            atom_mask = grid.atom_indices == a

            def _e_fixed(delta: float, _a: int = a, _k: int = k, _f: str = func) -> float:
                b_d = load_basis(_displaced_system(mol, _a, _k, delta), "sto-3g")
                return build_vxc_matrix(b_d, free_grid, d_fixed, _f)[0]

            def _e_moving(
                delta: float,
                _a: int = a,
                _k: int = k,
                _f: str = func,
                _mask: np.ndarray = atom_mask,
            ) -> float:
                b_d = load_basis(_displaced_system(mol, _a, _k, delta), "sto-3g")
                c_d = grid.coords_bohr.copy()
                c_d[_mask, _k] += delta
                g_d = MolecularGrid(c_d, grid.weights, grid.atom_indices, grid.level)
                return build_vxc_matrix(b_d, g_d, d_fixed, _f)[0]

            assert abs(g_fixed[a, k] - _richardson(_e_fixed)) < 1e-10
            assert abs(g_moving[a, k] - _richardson(_e_moving)) < 1e-10

    # Open-shell UKS fixed-grid and moving-grid AO XC gradient parity on OH radical.
    oh = _oh_radical()
    b_oh = load_basis(oh, "sto-3g")
    g_oh = build_molecular_grid(oh, level="coarse", n_radial=10, angular_degree=5)
    free_g_oh = replace(g_oh, atom_positions_bohr=None, atomic_numbers=None)
    uks_ref = run_ri_uks(oh, b_oh, functional="pbe", grid=g_oh, config=_tight_uks_cfg("pbe"))
    pa = uks_ref.density_matrix_alpha
    pb = uks_ref.density_matrix_beta

    g_uks_fixed, _ = contract_xc_gradient_uks(
        oh,
        b_oh,
        g_oh,
        pa,
        pb,
        "pbe",
        include_grid_translation=False,
        include_weight_gradient=False,
    )
    g_uks_moving, _ = contract_xc_gradient_uks(
        oh,
        b_oh,
        g_oh,
        pa,
        pb,
        "pbe",
        include_grid_translation=True,
        include_weight_gradient=False,
    )
    assert float(np.max(np.abs(np.sum(g_uks_moving, axis=0)))) < 1e-14

    for a, k in ((0, 2), (1, 0)):
        atom_mask = g_oh.atom_indices == a

        def _eu_fixed(delta: float, _a: int = a, _k: int = k) -> float:
            b_d = load_basis(_displaced_system(oh, _a, _k, delta), "sto-3g")
            return build_vxc_matrix_uks(b_d, free_g_oh, pa, pb, "pbe")[0]

        def _eu_moving(
            delta: float,
            _a: int = a,
            _k: int = k,
            _mask: np.ndarray = atom_mask,
        ) -> float:
            b_d = load_basis(_displaced_system(oh, _a, _k, delta), "sto-3g")
            c_d = g_oh.coords_bohr.copy()
            c_d[_mask, _k] += delta
            g_d = MolecularGrid(c_d, g_oh.weights, g_oh.atom_indices, g_oh.level)
            return build_vxc_matrix_uks(b_d, g_d, pa, pb, "pbe")[0]

        assert abs(g_uks_fixed[a, k] - _richardson(_eu_fixed)) < 1e-10
        assert abs(g_uks_moving[a, k] - _richardson(_eu_moving)) < 1e-10


def test_grid_for_another_geometry_is_rejected() -> None:
    """Verify energies, response, and gradients check which geometry the grid was built for."""

    mol = _bent_h2o()
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux)
    grid = build_molecular_grid(mol, level="coarse", n_radial=8, angular_degree=5)
    rks_cfg = RKSConfig(functional="lda", grid_level="coarse", backend="cpu")
    uks_cfg = UKSConfig(functional="lda", grid_level="coarse", backend="cpu")
    rks = run_rks(ints, basis, grid, config=rks_cfg)
    uks = run_uks(ints, basis, grid, config=uks_cfg)
    density = rks.density_matrix
    half = 0.5 * density
    response = {"system": mol, "basis": basis, "n_roots": 1}
    options = {"functional": "lda", "aux_basis": aux, "integrals": ints, "backend": "cpu"}

    energies = (
        lambda g: run_rks(ints, basis, g, config=rks_cfg),
        lambda g: run_uks(ints, basis, g, config=uks_cfg),
        lambda g: build_vxc_matrix(basis, g, density, "lda"),
        lambda g: build_vxc_matrix_uks(basis, g, half, half, "lda"),
        lambda g: run_ri_tda(rks, ints, grid=g, **response),
        lambda g: run_ri_tddft(rks, ints, grid=g, **response),
        lambda g: run_ri_utda(uks, ints, grid=g, **response),
    )
    gradients = (
        lambda g: contract_becke_weight_gradient(mol, g, np.ones(g.n_grid)),
        lambda g: contract_xc_gradient_rks(mol, basis, g, density, "lda"),
        lambda g: contract_xc_gradient_uks(mol, basis, g, half, half, "lda"),
        lambda g: contract_tda_xc_gradient_rks(mol, basis, g, density, density, density, "lda"),
        lambda g: run_rks_gradient(mol, basis, grid=g, rks_result=rks, **options),
        lambda g: run_uks_gradient(mol, basis, grid=g, uks_result=uks, **options),
        lambda g: run_ri_tda_gradient(mol, basis, grid=g, rks_result=rks, **options),
    )
    moved = build_molecular_grid(
        _displaced_system(mol, 1, 1, 1e-4), level="coarse", n_radial=8, angular_degree=5
    )
    for consume in energies + gradients:
        with pytest.raises(ValueError, match="built for a different geometry"):
            consume(moved)

    # The same positions with other elements have other Becke weights. Energies accept that
    # quadrature, but gradients would differentiate the wrong weights.
    sulfide = MolecularSystem.from_positions(("S", "H", "H"), mol.positions_bohr, unit="bohr")
    other_elements = build_molecular_grid(sulfide, level="coarse", n_radial=8, angular_degree=5)
    for consume in energies:
        consume(other_elements)
    for consume in gradients:
        with pytest.raises(ValueError, match="built for atomic numbers"):
            consume(other_elements)

    # Hand-built points without positions can integrate energies but cannot move with the atoms.
    unlabelled = replace(grid, atom_positions_bohr=None, atomic_numbers=None)
    assert run_rks(ints, basis, unlabelled, config=rks_cfg).total_energy == rks.total_energy
    for consume in gradients:
        with pytest.raises(ValueError, match="no atom_positions_bohr"):
            consume(unlabelled)

    # Unit conversion and FP32 coordinates of the same geometry are accepted, also far from the
    # origin as in PDB frames. A real move is still rejected there.
    fast = {"level": "coarse", "n_radial": 8, "angular_degree": 5}
    for offset_ang in (0.0, 100.0):
        pos_ang = mol.positions_bohr * BOHR_TO_ANGSTROM + offset_ang
        placed = MolecularSystem.from_positions(mol.symbols, pos_ang, unit="angstrom")
        placed_basis = load_basis(placed, "sto-3g")
        for dtype in (np.float64, np.float32):
            rounded = MolecularSystem.from_positions(
                mol.symbols, np.asarray(pos_ang, dtype=dtype), unit="angstrom"
            )
            near = build_molecular_grid(rounded, **fast)
            contract_xc_gradient_rks(placed, placed_basis, near, density, "lda")
        far = build_molecular_grid(_displaced_system(placed, 1, 1, 1e-4), **fast)
        with pytest.raises(ValueError, match="built for a different geometry"):
            contract_xc_gradient_rks(placed, placed_basis, far, density, "lda")

    # A fragment basis can use the grid of the whole molecule, but not the other way round.
    oh = MolecularSystem.from_positions(
        mol.symbols[:2], mol.positions_bohr[:2], charge=-1, unit="bohr"
    )
    oh_basis = load_basis(oh, "sto-3g")
    oh_density = run_ri_rks(oh, oh_basis, functional="lda").density_matrix
    own, whole = (
        build_vxc_matrix(oh_basis, build_molecular_grid(m, level="medium"), oh_density, "lda")
        for m in (oh, mol)
    )
    assert abs(own[0] - whole[0]) < 1e-4
    with pytest.raises(ValueError, match="was built for 2 atom"):
        build_vxc_matrix(basis, build_molecular_grid(oh, level="coarse"), density, "lda")

    with pytest.raises(ValueError, match="atom_positions_bohr must be finite"):
        replace(grid, atom_positions_bohr=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="atom_indices must be below"):
        replace(
            grid,
            atom_positions_bohr=mol.positions_bohr[:2],
            atomic_numbers=np.array(mol.atomic_numbers[:2]),
        )
    with pytest.raises(ValueError, match="together, or neither"):
        replace(grid, atomic_numbers=None)
    with pytest.raises(ValueError, match="atomic_numbers must hold 3 positive integers"):
        replace(grid, atomic_numbers=np.array([8, 1]))


def test_range_separated_eri_2c_and_3c_gradients_limit_and_fd() -> None:
    """Verify erf(omega r12)/r12 2c and 3c RI gradients at omega=0, 0.33, and 1e6."""

    mol = _bent_h2o()
    rng = np.random.default_rng(7)
    h = 1e-5

    for orb_name, spherical, fd_coords in (
        ("def2-svp", True, ((0, 2), (1, 1))),
        ("sto-3g", False, ((0, 2),)),
    ):
        orb = load_basis(mol, orb_name, spherical=spherical)
        aux = load_basis(mol, "def2-svp-jkfit", spherical=spherical)
        g2_raw = rng.standard_normal((aux.n_ao, aux.n_ao)) / float(aux.n_ao)
        g2 = 0.5 * (g2_raw + g2_raw.T)
        g3_raw = rng.standard_normal((aux.n_ao, orb.n_ao, orb.n_ao)) / float(aux.n_ao)
        g3 = 0.5 * (g3_raw + g3_raw.transpose(0, 2, 1))

        assert np.all(contract_eri_2c_lr_gradient(aux, g2, 0.0, n_atoms=mol.n_atoms) == 0.0)
        assert np.all(contract_eri_3c_lr_gradient(orb, aux, g3, 0.0, n_atoms=mol.n_atoms) == 0.0)

        g2_full = contract_eri_2c_gradient(aux, g2, n_atoms=mol.n_atoms)
        g2_inf = contract_eri_2c_lr_gradient(aux, g2, 1e6, n_atoms=mol.n_atoms)
        assert float(np.max(np.abs(g2_inf - g2_full))) < 1e-10

        g3_full = contract_eri_3c_gradient(orb, aux, g3, n_atoms=mol.n_atoms, backend="cpu")
        g3_inf = contract_eri_3c_lr_gradient(orb, aux, g3, 1e6, n_atoms=mol.n_atoms)
        assert float(np.max(np.abs(g3_inf - g3_full))) < 1e-10

        omega = 0.33
        g2_lr = contract_eri_2c_lr_gradient(aux, g2, omega, n_atoms=mol.n_atoms)
        g3_lr = contract_eri_3c_lr_gradient(orb, aux, g3, omega, n_atoms=mol.n_atoms)
        assert float(np.max(np.abs(np.sum(g2_lr, axis=0)))) < 1e-13
        assert float(np.max(np.abs(np.sum(g3_lr, axis=0)))) < 1e-13

        for a, k in fd_coords:
            mp = _displaced_system(mol, a, k, +h)
            mm = _displaced_system(mol, a, k, -h)
            aux_p = load_basis(mp, "def2-svp-jkfit", spherical=spherical)
            aux_m = load_basis(mm, "def2-svp-jkfit", spherical=spherical)
            orb_p = load_basis(mp, orb_name, spherical=spherical)
            orb_m = load_basis(mm, orb_name, spherical=spherical)

            fd2 = float(
                np.sum(g2 * (compute_eri_2c_lr(aux_p, omega) - compute_eri_2c_lr(aux_m, omega)))
            ) / (2.0 * h)
            fd3 = float(
                np.sum(
                    g3
                    * (
                        compute_eri_3c_lr(orb_p, aux_p, omega)
                        - compute_eri_3c_lr(orb_m, aux_m, omega)
                    )
                )
            ) / (2.0 * h)
            assert abs(g2_lr[a, k] - fd2) < 1e-9
            assert abs(g3_lr[a, k] - fd3) < 1e-9


def test_rks_gradient_fd_all_six_functionals_sto3g_and_def2svp() -> None:
    """Verify RKS analytical gradients across all 6 functionals on STO-3G and def2-SVP."""

    mol = _bent_h2o()
    h = 1e-4

    # Check all 6 functionals on STO-3G and def2-SVP (J_2c_lr naturally drops modes at 1e-12).
    basis_plans = (
        ("sto-3g", [(0, 2)], 1e-12),
        ("def2-svp", [(1, 1)], 1e-12),
    )
    for basis_name, coords_to_check, lindep in basis_plans:
        aux_name = default_aux_basis(basis_name, role="jkfit")
        orb0 = load_basis(mol, basis_name)
        aux0 = load_basis(mol, aux_name)
        grid0 = build_molecular_grid(mol, level="coarse", n_radial=6, angular_degree=5)
        ints0 = build_ri_integrals(mol, orb0, aux_basis=aux0, lindep=lindep)
        blr0 = build_ri_b_lr_tensor(orb0, aux0, 0.33, lindep=lindep)

        displaced: dict[tuple[int, int, int], tuple] = {}
        for a, k in coords_to_check:
            for sign in (+1, -1):
                ms = _displaced_system(mol, a, k, sign * h)
                bs = load_basis(ms, basis_name)
                as_ = load_basis(ms, aux_name)
                gs = build_molecular_grid(ms, level="coarse", n_radial=6, angular_degree=5)
                is_ = build_ri_integrals(ms, bs, aux_basis=as_, lindep=lindep)
                blrs = build_ri_b_lr_tensor(bs, as_, 0.33, lindep=lindep)
                displaced[(a, k, sign)] = (bs, gs, is_, blrs)

        pbe0_res: RKSGradientResult | None = None
        for func in ALL_FUNCTIONALS:
            cfg = _tight_rks_cfg(func, grid_level="coarse")
            b_lr_use = blr0 if func == "cam-b3lyp" else None
            ref = run_rks(ints0, orb0, grid0, functional=func, b_tensor_lr=b_lr_use, config=cfg)
            res = run_rks_gradient(
                mol,
                orb0,
                functional=func,
                aux_basis=aux0,
                grid=grid0,
                rks_result=ref,
                integrals=ints0,
                b_tensor_lr=b_lr_use,
                lindep=lindep,
            )
            if func == "pbe0":
                pbe0_res = res
            assert isinstance(res, RKSGradientResult)
            assert res.functional == func
            assert res.gradient.flags.writeable is False
            assert np.allclose(res.forces, -res.gradient, atol=0.0, rtol=0.0)
            assert np.allclose(
                res.gradient,
                res.nuclear_gradient
                + res.one_electron_gradient
                + res.two_electron_gradient
                + res.xc_gradient,
                atol=1e-14,
                rtol=0.0,
            )
            assert np.allclose(
                res.xc_gradient,
                res.xc_ao_gradient + res.xc_weight_gradient,
                atol=1e-14,
                rtol=0.0,
            )
            assert float(np.max(np.abs(np.sum(res.forces, axis=0)))) < 1e-10
            assert float(np.max(np.abs(np.sum(res.xc_gradient, axis=0)))) < 1e-12

            for a, k in coords_to_check:
                bp, gp, ip, blrp = displaced[(a, k, +1)]
                bm, gm, im, blrm = displaced[(a, k, -1)]
                ep = run_rks(
                    ip,
                    bp,
                    gp,
                    functional=func,
                    b_tensor_lr=blrp if func == "cam-b3lyp" else None,
                    config=cfg,
                    initial_density=ref.density_matrix,
                ).total_energy
                em = run_rks(
                    im,
                    bm,
                    gm,
                    functional=func,
                    b_tensor_lr=blrm if func == "cam-b3lyp" else None,
                    config=cfg,
                    initial_density=ref.density_matrix,
                ).total_energy
                fd_val = (ep - em) / (2.0 * h)
                err = abs(float(res.gradient[a, k]) - fd_val)
                assert err < 2e-6, f"{basis_name} {func} ({a},{k}): err={err:.3e}"

        if basis_name == "sto-3g":
            assert pbe0_res is not None
            g_arr = ri_rks_gradient(
                mol,
                orb0,
                functional="pbe0",
                aux_basis=aux0,
                grid=grid0,
                integrals=ints0,
            )
            assert g_arr.shape == (mol.n_atoms, 3)
            assert float(np.max(np.abs(g_arr - pbe0_res.gradient))) < 1e-13

            res_hf_ks = run_rks_gradient(
                mol,
                orb0,
                functional="hf",
                aux_basis=aux0,
                grid=grid0,
                integrals=ints0,
            )
            res_rhf = run_rhf_gradient(mol, orb0, aux_basis=aux0, integrals=ints0, backend="cpu")
            assert float(np.max(np.abs(res_hf_ks.xc_gradient))) == 0.0
            assert float(np.max(np.abs(res_hf_ks.gradient - res_rhf.gradient))) < 1e-10

    # Single-atom system has exact zero gradient.
    he = MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]], unit="bohr")
    g_he = build_molecular_grid(he, level="coarse", n_radial=8, angular_degree=5)
    res_he = run_rks_gradient(he, "sto-3g", functional="pbe", grid=g_he)
    assert float(np.max(np.abs(res_he.gradient))) == 0.0

    # Explicit aggressive dropped-eigenvalue check on both J_2c and J_2c_lr (lindep=1e-4).
    g_drop = build_molecular_grid(mol, level="coarse", n_radial=6, angular_degree=5)
    cfg_cam = _tight_rks_cfg("cam-b3lyp", grid_level="coarse")
    ref_drop = run_ri_rks(
        mol, "sto-3g", functional="cam-b3lyp", grid=g_drop, config=cfg_cam, lindep=1e-4
    )
    res_drop = run_rks_gradient(
        mol,
        "sto-3g",
        functional="cam-b3lyp",
        grid=g_drop,
        rks_result=ref_drop,
        lindep=1e-4,
    )
    mp = _displaced_system(mol, 2, 0, +h)
    mm = _displaced_system(mol, 2, 0, -h)
    ep_d = run_ri_rks(
        mp,
        "sto-3g",
        functional="cam-b3lyp",
        grid=build_molecular_grid(mp, level="coarse", n_radial=6, angular_degree=5),
        config=cfg_cam,
        lindep=1e-4,
        initial_density=ref_drop.density_matrix,
    ).total_energy
    em_d = run_ri_rks(
        mm,
        "sto-3g",
        functional="cam-b3lyp",
        grid=build_molecular_grid(mm, level="coarse", n_radial=6, angular_degree=5),
        config=cfg_cam,
        lindep=1e-4,
        initial_density=ref_drop.density_matrix,
    ).total_energy
    assert abs(float(res_drop.gradient[2, 0]) - (ep_d - em_d) / (2.0 * h)) < 2e-6


def test_rks_rotational_torque_improves_with_grid_level() -> None:
    """Verify net rotational torque drops systematically from coarse -> medium -> fine."""

    mol = _bent_h2o()
    orb = load_basis(mol, "sto-3g")
    aux = load_basis(mol, "def2-svp-jkfit")
    ints = build_ri_integrals(mol, orb, aux_basis=aux)
    torques: list[float] = []
    prev_d: np.ndarray | None = None
    for level in ("coarse", "medium", "fine"):
        cfg = _tight_rks_cfg("lda", grid_level=level)
        grid = build_molecular_grid(mol, level=level)
        rks_res = run_rks(ints, orb, grid, functional="lda", config=cfg, initial_density=prev_d)
        prev_d = rks_res.density_matrix
        res = run_rks_gradient(
            mol,
            orb,
            functional="lda",
            aux_basis=aux,
            grid=grid,
            rks_result=rks_res,
            integrals=ints,
        )
        torque = float(np.max(np.abs(np.sum(np.cross(mol.positions_bohr, res.forces), axis=0))))
        torques.append(torque)
    assert torques[1] < 5e-6
    assert torques[2] < torques[1] < torques[0]


def test_uks_open_shell_doublet_triplet_and_n_beta_zero_fd_parity() -> None:
    """Verify UKS analytical gradients for doublet OH, triplet CH2, H2+, and closed-shell match."""

    h = 1e-4

    systems = (
        ("OH_doublet", _oh_radical(), [(0, 2)]),
        ("CH2_triplet", _ch2_triplet(), [(1, 1)]),
    )
    for label, mol, coords_to_check in systems:
        orb0 = load_basis(mol, "sto-3g")
        aux0 = load_basis(mol, "def2-svp-jkfit")
        grid0 = build_molecular_grid(mol, level="coarse", n_radial=6, angular_degree=5)
        ints0 = build_ri_integrals(mol, orb0, aux_basis=aux0)
        blr0 = build_ri_b_lr_tensor(orb0, aux0, 0.33)

        displaced: dict[tuple[int, int, int], tuple] = {}
        for a, k in coords_to_check:
            for sign in (+1, -1):
                ms = _displaced_system(mol, a, k, sign * h)
                bs = load_basis(ms, "sto-3g")
                as_ = load_basis(ms, "def2-svp-jkfit")
                gs = build_molecular_grid(ms, level="coarse", n_radial=6, angular_degree=5)
                is_ = build_ri_integrals(ms, bs, aux_basis=as_)
                blrs = build_ri_b_lr_tensor(bs, as_, 0.33)
                displaced[(a, k, sign)] = (bs, gs, is_, blrs)

        for func in ("pbe0", "cam-b3lyp"):
            cfg = _tight_uks_cfg(func, grid_level="coarse")
            b_lr_use = blr0 if func == "cam-b3lyp" else None
            ref = run_uks(
                ints0,
                orb0,
                grid0,
                spin=mol.spin,
                functional=func,
                b_tensor_lr=b_lr_use,
                config=cfg,
            )
            res = run_uks_gradient(
                mol,
                orb0,
                functional=func,
                aux_basis=aux0,
                grid=grid0,
                uks_result=ref,
                integrals=ints0,
                b_tensor_lr=b_lr_use,
            )
            assert isinstance(res, UKSGradientResult)
            assert res.functional == func
            assert float(np.max(np.abs(np.sum(res.forces, axis=0)))) < 1e-10

            for a, k in coords_to_check:
                bp, gp, ip, blrp = displaced[(a, k, +1)]
                bm, gm, im, blrm = displaced[(a, k, -1)]
                ep = run_uks(
                    ip,
                    bp,
                    gp,
                    spin=mol.spin,
                    functional=func,
                    b_tensor_lr=blrp if func == "cam-b3lyp" else None,
                    config=cfg,
                    initial_density=(ref.density_matrix_alpha, ref.density_matrix_beta),
                ).total_energy
                em = run_uks(
                    im,
                    bm,
                    gm,
                    spin=mol.spin,
                    functional=func,
                    b_tensor_lr=blrm if func == "cam-b3lyp" else None,
                    config=cfg,
                    initial_density=(ref.density_matrix_alpha, ref.density_matrix_beta),
                ).total_energy
                fd_val = (ep - em) / (2.0 * h)
                err = abs(float(res.gradient[a, k]) - fd_val)
                assert err < 2e-6, f"{label} {func} ({a},{k}): err={err:.3e}"

    # Verify fully polarized n_beta == 0 (H2+ doublet) matches standalone run_ri_uks FD.
    h2_plus = MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
        charge=1,
        spin=1,
        unit="bohr",
    )
    cfg_p = _tight_uks_cfg("pbe0", grid_level="coarse")
    g_h2p0 = build_molecular_grid(h2_plus, level="coarse", n_radial=8, angular_degree=5)
    ref_h2p = run_ri_uks(h2_plus, "sto-3g", functional="pbe0", grid=g_h2p0, config=cfg_p)
    g_h2p = ri_uks_gradient(
        h2_plus, "sto-3g", functional="pbe0", grid=g_h2p0, uks_result=ref_h2p
    )
    h2p_p = _displaced_system(h2_plus, 1, 2, +h)
    h2p_m = _displaced_system(h2_plus, 1, 2, -h)
    ep = run_ri_uks(
        h2p_p,
        "sto-3g",
        functional="pbe0",
        grid=build_molecular_grid(h2p_p, level="coarse", n_radial=8, angular_degree=5),
        config=cfg_p,
        initial_density_alpha=ref_h2p.density_matrix_alpha,
        initial_density_beta=ref_h2p.density_matrix_beta,
    ).total_energy
    em = run_ri_uks(
        h2p_m,
        "sto-3g",
        functional="pbe0",
        grid=build_molecular_grid(h2p_m, level="coarse", n_radial=8, angular_degree=5),
        config=cfg_p,
        initial_density_alpha=ref_h2p.density_matrix_alpha,
        initial_density_beta=ref_h2p.density_matrix_beta,
    ).total_energy
    assert abs(float(g_h2p[1, 2]) - (ep - em) / (2.0 * h)) < 2e-6
    assert float(np.max(np.abs(np.sum(g_h2p, axis=0)))) < 1e-10

    # Closed-shell UKS gradient matches RKS gradient identically.
    mol_h2o = _bent_h2o()
    g_small = build_molecular_grid(mol_h2o, level="coarse", n_radial=10, angular_degree=5)
    ints_h2o = build_ri_integrals(mol_h2o, "sto-3g")
    g_rks = ri_rks_gradient(
        mol_h2o, "sto-3g", functional="b3lyp", grid=g_small, integrals=ints_h2o
    )
    g_uks = ri_uks_gradient(
        mol_h2o, "sto-3g", functional="b3lyp", grid=g_small, integrals=ints_h2o
    )
    assert float(np.max(np.abs(g_rks - g_uks))) < 1e-10


def test_qmmm_point_charge_embedding_rks_and_uks_fd_parity() -> None:
    """Verify QM nuclear and MM point-charge gradients and total force conservation."""

    mol = _bent_h2o()
    h = 1e-4
    pc_coords = np.array([[2.6, 0.7, -1.3], [-2.2, -1.4, 1.8]], dtype=np.float64)
    pc_charges = np.array([0.45, -0.38], dtype=np.float64)
    grid0 = build_molecular_grid(mol, level="coarse", n_radial=6, angular_degree=5)
    qm_disp = {}
    for a, k in ((0, 2), (1, 1)):
        for sign in (+1, -1):
            ms = _displaced_system(mol, a, k, sign * h)
            qm_disp[(a, k, sign)] = (
                ms,
                build_molecular_grid(ms, level="coarse", n_radial=6, angular_degree=5),
            )

    for include_nuc_mm, qm_pairs, mm_pairs in (
        (True, ((1, 1),), ((0, 0), (1, 2))),
        (False, ((1, 1),), ((0, 0),)),
    ):
        pc = PointChargeField(
            coords_bohr=pc_coords,
            charges=pc_charges,
            include_nuc_mm=include_nuc_mm,
        )
        cfg = _tight_rks_cfg("pbe0", grid_level="coarse")
        ref = run_ri_rks(mol, "sto-3g", functional="pbe0", grid=grid0, config=cfg, point_charges=pc)
        res = run_rks_gradient(
            mol,
            "sto-3g",
            functional="pbe0",
            grid=grid0,
            rks_result=ref,
            point_charges=pc,
        )
        assert res.mm_gradient is not None and res.mm_forces is not None
        assert res.mm_gradient.shape == (2, 3)
        assert np.allclose(res.mm_forces, -res.mm_gradient, atol=0.0, rtol=0.0)
        if include_nuc_mm:
            tot_force = np.sum(res.forces, axis=0) + np.sum(res.mm_forces, axis=0)
            assert float(np.max(np.abs(tot_force))) < 1e-10

        for a, k in qm_pairs:
            mp, gp = qm_disp[(a, k, +1)]
            mm, gm = qm_disp[(a, k, -1)]
            ep = run_ri_rks(
                mp,
                "sto-3g",
                functional="pbe0",
                grid=gp,
                config=cfg,
                point_charges=pc,
                initial_density=ref.density_matrix,
            ).total_energy
            em = run_ri_rks(
                mm,
                "sto-3g",
                functional="pbe0",
                grid=gm,
                config=cfg,
                point_charges=pc,
                initial_density=ref.density_matrix,
            ).total_energy
            assert abs(float(res.gradient[a, k]) - (ep - em) / (2.0 * h)) < 2e-6

        for m_idx, k in mm_pairs:
            cp = pc_coords.copy()
            cm = pc_coords.copy()
            cp[m_idx, k] += h
            cm[m_idx, k] -= h
            ep_m = run_ri_rks(
                mol,
                "sto-3g",
                functional="pbe0",
                grid=grid0,
                config=cfg,
                point_charges=PointChargeField(cp, pc_charges, include_nuc_mm=include_nuc_mm),
                initial_density=ref.density_matrix,
            ).total_energy
            em_m = run_ri_rks(
                mol,
                "sto-3g",
                functional="pbe0",
                grid=grid0,
                config=cfg,
                point_charges=PointChargeField(cm, pc_charges, include_nuc_mm=include_nuc_mm),
                initial_density=ref.density_matrix,
            ).total_energy
            assert abs(float(res.mm_gradient[m_idx, k]) - (ep_m - em_m) / (2.0 * h)) < 2e-6

    # Open-shell UKS QM/MM check on doublet OH radical.
    oh = _oh_radical()
    pc_oh = PointChargeField(coords_bohr=pc_coords, charges=pc_charges, include_nuc_mm=True)
    g_oh = build_molecular_grid(oh, level="coarse", n_radial=10, angular_degree=5)
    cfg_u = _tight_uks_cfg("pbe0", grid_level="coarse")
    ref_u = run_ri_uks(
        oh, "sto-3g", functional="pbe0", grid=g_oh, config=cfg_u, point_charges=pc_oh
    )
    res_u = run_uks_gradient(
        oh,
        "sto-3g",
        functional="pbe0",
        grid=g_oh,
        uks_result=ref_u,
        point_charges=pc_oh,
    )
    assert res_u.mm_forces is not None and res_u.mm_gradient is not None
    tot_u = np.sum(res_u.forces, axis=0) + np.sum(res_u.mm_forces, axis=0)
    assert float(np.max(np.abs(tot_u))) < 1e-10
    cp = pc_coords.copy()
    cm = pc_coords.copy()
    cp[0, 1] += h
    cm[0, 1] -= h
    ep_u = run_ri_uks(
        oh,
        "sto-3g",
        functional="pbe0",
        grid=g_oh,
        config=cfg_u,
        point_charges=PointChargeField(cp, pc_charges, include_nuc_mm=True),
        initial_density_alpha=ref_u.density_matrix_alpha,
        initial_density_beta=ref_u.density_matrix_beta,
    ).total_energy
    em_u = run_ri_uks(
        oh,
        "sto-3g",
        functional="pbe0",
        grid=g_oh,
        config=cfg_u,
        point_charges=PointChargeField(cm, pc_charges, include_nuc_mm=True),
        initial_density_alpha=ref_u.density_matrix_alpha,
        initial_density_beta=ref_u.density_matrix_beta,
    ).total_energy
    assert abs(float(res_u.mm_gradient[0, 1]) - (ep_u - em_u) / (2.0 * h)) < 2e-6


def test_uks_gradient_names_a_suspected_charge_transfer() -> None:
    """Verify He+ next to Ne, which fails the test in run_uks, is not called an SCF failure."""

    positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]])
    mol = MolecularSystem.from_positions(["He", "Ne"], positions, charge=1, spin=1, unit="bohr")
    options = {"functional": "pbe", "grid_level": "coarse"}
    config = UKSConfig(backend="cpu")
    with pytest.warns(RuntimeWarning, match="reported as not converged"):
        flagged = run_ri_uks(mol, "def2-svp", config=config, **options)
    assert flagged.converged is False
    reason = "charge-transfer test of run_uks"
    with pytest.raises(ValueError, match=f"requires a converged UKSResult. .*{reason}"):
        run_uks_gradient(mol, "def2-svp", uks_result=flagged, backend="cpu", **options)
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match=reason):
        run_uks_gradient(mol, "def2-svp", backend="cpu", uks_config=config, **options)

    term = KSForceTerm(
        ["He", "Ne"], "def2-svp", charge=1, spin=1, unrestricted=True, backend="cpu", **options
    )
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match=reason):
        term.energy_forces(positions * BOHR_TO_ANGSTROM)


def _equal_size_grids(system: MolecularSystem) -> tuple[MolecularGrid, MolecularGrid]:
    """Return two different quadratures with the same level and point count."""

    grid_a, grid_b = (
        build_molecular_grid(
            system,
            level="coarse",
            n_radial=n_radial,
            angular_degree=degree,
            prune=False,
            weight_cutoff=0.0,
        )
        for n_radial, degree in ((25, 7), (16, 9))
    )
    assert grid_a.n_grid == grid_b.n_grid
    return grid_a, grid_b


@pytest.mark.parametrize("supply_integrals", [True, False])
@pytest.mark.parametrize("functional", ["lda", "pbe0", "cam-b3lyp"])
def test_rks_gradient_requires_a_result_that_fits_the_inputs(
    functional: str, supply_integrals: bool
) -> None:
    """Verify a supplied RKS result is checked for the quantities its gradient uses."""

    mol = _bent_h2o()
    charges = PointChargeField(coords_bohr=np.array([[0.0, 0.0, 7.0]]), charges=np.array([0.4]))
    grid_a, grid_b = _equal_size_grids(mol)
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux, point_charges=charges)
    spec = resolve_functional(functional)
    b_lr = (
        build_ri_b_lr_tensor(basis, aux, spec.range_sep_omega_bohr_inv)
        if spec.lr_exchange_beta
        else None
    )
    # The default SCF thresholds must pass.
    config = RKSConfig(functional=functional, grid_level="coarse", backend="cpu")
    rks = run_rks(ints, basis, grid_a, b_tensor_lr=b_lr, config=config)
    options = {
        "functional": functional,
        "aux_basis": aux,
        "point_charges": charges,
        "backend": "cpu",
        "eri_backend": "cpu",
        **({"integrals": ints} if supply_integrals else {}),
    }

    def gradient(result: RKSResult | None, grid: MolecularGrid = grid_a) -> np.ndarray:
        return run_rks_gradient(mol, basis, grid=grid, rks_result=result, **options).gradient

    np.testing.assert_allclose(gradient(rks), gradient(None), rtol=0.0, atol=1e-6)

    advice = "max Fock residual.*point charges and integrals.*grid and functional.*density_floor"
    with pytest.raises(ValueError, match=advice):
        gradient(rks, grid_b)
    ramp = 1e-3 * np.arange(rks.n_mo)
    with pytest.raises(ValueError, match="max Fock residual"):
        gradient(replace(rks, orbital_energies=rks.orbital_energies + ramp))
    # The gradient does not use these, so they are neither checked nor certified.
    virtual = np.where(np.arange(rks.n_mo) < rks.n_occ, 0.0, 1e-2)
    for edited in (
        replace(rks, orbital_energies=rks.orbital_energies + virtual),
        replace(rks, density_matrix=0.999 * rks.density_matrix),
    ):
        np.testing.assert_array_equal(gradient(edited), gradient(rks))


@pytest.mark.parametrize("supply_integrals", [True, False])
@pytest.mark.parametrize("functional", ["pbe", "b3lyp", "cam-b3lyp"])
def test_uks_gradient_requires_occupied_orbitals_that_fit_the_inputs(
    functional: str, supply_integrals: bool
) -> None:
    """Verify a supplied UKS result is checked for the quantities its gradient uses."""

    mol = _oh_radical()
    charges = PointChargeField(coords_bohr=np.array([[0.0, 0.0, 7.0]]), charges=np.array([0.4]))
    grid_a, grid_b = _equal_size_grids(mol)
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux, point_charges=charges)
    spec = resolve_functional(functional)
    b_lr = (
        build_ri_b_lr_tensor(basis, aux, spec.range_sep_omega_bohr_inv)
        if spec.lr_exchange_beta
        else None
    )
    # The default SCF thresholds must pass.
    config = UKSConfig(functional=functional, grid_level="coarse", backend="cpu")
    uks = run_uks(ints, basis, grid_a, spin=1, b_tensor_lr=b_lr, config=config)
    options = {
        "functional": functional,
        "aux_basis": aux,
        "point_charges": charges,
        "backend": "cpu",
        "eri_backend": "cpu",
        **({"integrals": ints} if supply_integrals else {}),
    }

    def gradient(result: UKSResult | None, grid: MolecularGrid = grid_a) -> np.ndarray:
        return run_uks_gradient(mol, basis, grid=grid, uks_result=result, **options).gradient

    np.testing.assert_allclose(gradient(uks), gradient(None), rtol=0.0, atol=1e-6)

    ramp = 1e-3 * np.arange(uks.n_mo)
    with pytest.raises(ValueError, match="max Fock residual"):
        gradient(uks, grid_b)
    for name in ("mo_energies_alpha", "mo_energies_beta"):
        with pytest.raises(ValueError, match="max Fock residual"):
            gradient(replace(uks, **{name: getattr(uks, name) + ramp}))
    # The gradient does not use virtual orbitals, so they are neither checked nor certified.
    virtual = np.where(np.arange(uks.n_mo) < uks.n_beta, 0.0, 1e-2)
    edited = replace(uks, mo_energies_beta=uks.mo_energies_beta + virtual)
    np.testing.assert_array_equal(gradient(edited), gradient(uks))


@pytest.mark.parametrize("unrestricted", [False, True])
def test_ks_gradient_checks_the_stored_fock_matrix_only_when_it_is_used(
    unrestricted: bool,
) -> None:
    """Verify an edited Fock matrix is rejected when the basis has dropped functions."""

    mol = _oh_radical() if unrestricted else _bent_h2o()
    basis = load_basis(mol, "sto-3g")
    aux = load_basis(mol, default_aux_basis("sto-3g", role="jkfit"))
    ints = build_ri_integrals(mol, basis, aux_basis=aux)
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    cutoff = 1.01 * float(np.linalg.eigvalsh(ints.overlap)[0])
    options = {"functional": "blyp", "aux_basis": aux, "integrals": ints, "backend": "cpu"}

    def solve(lindep_ao: float) -> RKSResult | UKSResult:
        settings = {"grid_level": "coarse", "backend": "cpu", "lindep_ao": lindep_ao}
        if unrestricted:
            config = UKSConfig(functional="blyp", **settings)
            return run_uks(ints, basis, grid, spin=1, config=config)
        return run_rks(ints, basis, grid, config=RKSConfig(functional="blyp", **settings))

    def gradient(result: RKSResult | UKSResult) -> np.ndarray:
        if unrestricted:
            res = run_uks_gradient(mol, basis, grid=grid, uks_result=result, **options)
        else:
            res = run_rks_gradient(mol, basis, grid=grid, rks_result=result, **options)
        return res.gradient

    full, dropped = solve(1e-10), solve(cutoff)
    assert (full.n_mo, dropped.n_mo) == (basis.n_ao, basis.n_ao - 1)
    gradient(dropped)
    names = ("fock_matrix_alpha", "fock_matrix_beta") if unrestricted else ("fock_matrix",)
    for name in names:
        edited = replace(full, **{name: getattr(full, name) + 1e-3})
        np.testing.assert_array_equal(gradient(edited), gradient(full))
        with pytest.raises(ValueError, match="max Fock residual"):
            gradient(replace(dropped, **{name: getattr(dropped, name) + 1e-3}))


def _benzene() -> MolecularSystem:
    angles = np.arange(6) * np.pi / 3.0
    unit = np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=1)
    positions = np.concatenate([1.397 * unit, 2.481 * unit])
    return MolecularSystem.from_positions(["C"] * 6 + ["H"] * 6, positions, unit="angstrom")


def test_rks_gradient_accepts_a_result_when_it_rebuilds_fp32_integrals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify rounded integrals, which change only the virtual block noticeably, are accepted."""

    mol = _benzene()
    basis = load_basis(mol, "def2-svp")
    ints = build_ri_integrals(mol, basis, eri_backend="cpu")
    grid = build_molecular_grid(mol, level="coarse", n_radial=12, angular_degree=7)
    config = RKSConfig(functional="pbe", grid_level="coarse", backend="cpu")
    rks = run_rks(ints, basis, grid, config=config)
    options = {"functional": "pbe", "grid": grid, "rks_result": rks, "backend": "cpu"}
    reference = run_rks_gradient(mol, basis, integrals=ints, **options).gradient

    build = _mol_ks_grad_mod.compute_eri_3c_for_grad
    rounded = []

    def build_rounded(*args, **kwargs) -> np.ndarray:
        rounded.append(build(*args, **kwargs).astype(np.float32).astype(np.float64))
        return rounded[-1]

    monkeypatch.setattr(_mol_ks_grad_mod, "compute_eri_3c_for_grad", build_rounded)
    supplied = run_rks_gradient(mol, basis, schwarz_tol=0.0, eri_backend="cpu", **options).gradient
    assert len(rounded) == 1
    np.testing.assert_allclose(supplied, reference, rtol=0.0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("functional", ["pbe", "pbe0"])
def test_rks_gradient_accepts_a_float64_result_when_metal_rebuilds_the_integrals(
    functional: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify a float64 SCF result passes when omitted integrals are rebuilt in FP32."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    mol = _benzene()
    basis = load_basis(mol, "def2-svp")
    ints = build_ri_integrals(mol, basis, eri_backend="cpu")
    grid = build_molecular_grid(mol, level="coarse")
    config = RKSConfig(functional=functional, grid_level="coarse", backend="cpu")
    rks = run_rks(ints, basis, grid, config=config)
    options = {"functional": functional, "grid": grid, "rks_result": rks}
    reference = run_rks_gradient(mol, basis, integrals=ints, backend="cpu", **options).gradient

    build = _mol_ks_grad_mod.compute_eri_3c_for_grad
    routes = []

    def record(*args, **kwargs) -> np.ndarray:
        routes.append((kwargs["precision"], kwargs["backend"]))
        return build(*args, **kwargs)

    monkeypatch.setattr(_mol_ks_grad_mod, "compute_eri_3c_for_grad", record)
    supplied = run_rks_gradient(
        mol, basis, schwarz_tol=0.0, backend="metal", eri_backend="metal", **options
    ).gradient
    assert routes == [("fp32", "metal")]
    np.testing.assert_allclose(supplied, reference, rtol=0.0, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("functional", ["pbe", "pbe0"])
def test_uks_gradient_accepts_fp32_results_with_empty_beta_regions(functional: str) -> None:
    """Verify FP32 results pass although the PBE potential of empty orbitals is imprecise."""

    if not mx.metal.is_available():
        pytest.skip("Metal GPU not available")

    systems = (
        (["N", "He"], [[0.0, 0.0, 0.0], [0.0, 0.0, 16.0]], 3),
        (["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]], 2),
        (["O", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.282]], 2),
    )
    for symbols, positions, spin in systems:
        mol = MolecularSystem.from_positions(symbols, positions, spin=spin, unit="bohr")
        basis = load_basis(mol, "def2-svp")
        ints = build_ri_integrals(mol, basis)
        grid = build_molecular_grid(mol, level="coarse")
        options = {"functional": functional, "grid": grid, "integrals": ints, "backend": "cpu"}
        reference = run_uks_gradient(mol, basis, **options).gradient
        for backend, grid_backend in (("cpu", "mlx_fp32"), ("mlx_fp32", "mlx_fp32")):
            config = UKSConfig(
                functional=functional,
                grid_level="coarse",
                backend=backend,
                grid_backend=grid_backend,
                energy_tol=1e-6,
                density_tol=1e-5,
                grad_tol=1e-5,
            )
            uks = run_uks(ints, basis, grid, spin=spin, config=config)
            assert uks.converged is True
            supplied = run_uks_gradient(mol, basis, uks_result=uks, **options).gradient
            np.testing.assert_allclose(supplied, reference, rtol=0.0, atol=5e-5)


def test_ks_gradient_fail_closed_validation() -> None:
    """Verify fail-closed ValueErrors on unconverged or mismatched KS references."""

    mol = _bent_h2o()
    g_small = build_molecular_grid(mol, level="coarse", n_radial=8, angular_degree=5)
    ints = build_ri_integrals(mol, "sto-3g")
    orb = load_basis(mol, "sto-3g")
    aux = load_basis(mol, "def2-svp-jkfit")

    unconv_rks = run_rks(
        ints,
        orb,
        g_small,
        functional="pbe",
        config=RKSConfig(functional="pbe", grid_level="coarse", max_iterations=1),
    )
    assert not unconv_rks.converged
    with pytest.raises(ValueError, match="converged RKSResult"):
        run_rks_gradient(
            mol, orb, functional="pbe", aux_basis=aux, grid=g_small, rks_result=unconv_rks
        )

    oh = _oh_radical()
    g_oh = build_molecular_grid(oh, level="coarse", n_radial=8, angular_degree=5)
    unconv_uks = run_ri_uks(
        oh,
        "sto-3g",
        functional="pbe",
        grid=g_oh,
        config=UKSConfig(functional="pbe", grid_level="coarse", max_iterations=1),
    )
    assert not unconv_uks.converged
    with pytest.raises(ValueError, match="converged UKSResult"):
        run_uks_gradient(oh, "sto-3g", functional="pbe", grid=g_oh, uks_result=unconv_uks)

    conv_rks = run_rks(ints, orb, g_small, functional="pbe")
    with pytest.raises(ValueError, match="functional"):
        run_rks_gradient(
            mol, orb, functional="b3lyp", aux_basis=aux, grid=g_small, rks_result=conv_rks
        )
    with pytest.raises(ValueError, match="grid"):
        run_rks_gradient(
            mol, orb, functional="pbe", aux_basis=aux, grid_level="medium", rks_result=conv_rks
        )

    # Wrong-omega b_tensor_lr fails closed on gauge check.
    bad_b_lr = build_ri_b_lr_tensor(orb, aux, 0.80)
    with pytest.raises(ValueError, match="b_tensor_lr"):
        run_rks_gradient(
            mol,
            orb,
            functional="cam-b3lyp",
            aux_basis=aux,
            grid=g_small,
            integrals=ints,
            b_tensor_lr=bad_b_lr,
        )

    # Immutability and equality checks.
    res_ok = run_rks_gradient(
        mol, orb, functional="pbe", aux_basis=aux, grid=g_small, rks_result=conv_rks, integrals=ints
    )
    assert res_ok == res_ok
    assert res_ok != object()
    with pytest.raises(ValueError):
        res_ok.gradient[0, 0] = 0.0

    with pytest.raises(ValueError, match="closed-shell"):
        KSForceTerm(["O", "H"], "sto-3g", spin=1, unrestricted=False)
    with pytest.raises(ValueError, match="energy_unit"):
        KSForceTerm(["H", "H"], "sto-3g", energy_unit="joules")


def test_ks_force_term_units_mm_and_geometry_minimization() -> None:
    """Verify KSForceTerm unit consistency with QCForceTerm and 2-step relaxation."""

    h2_bohr = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.75]], dtype=np.float64)
    h2_ang = h2_bohr * BOHR_TO_ANGSTROM

    term_ha = KSForceTerm(
        ["H", "H"],
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        unit="bohr",
        energy_unit="hartree",
    )
    term_kj = KSForceTerm(
        ["H", "H"],
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        unit="angstrom",
        energy_unit="kj_mol",
    )
    term_ev = KSForceTerm(
        ["H", "H"],
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        unit="angstrom",
        energy_unit="ev",
    )
    term_kcal = KSForceTerm(
        ["H", "H"],
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        unit="angstrom",
        energy_unit="kcal_mol",
    )
    assert term_ha.uses_neighbor_list is False
    assert term_ha.supports_virial is False
    assert term_ha.supports_npt is False
    assert term_ha.supports_compile is False

    e_ha, f_ha = term_ha.energy_forces(mx.array(h2_bohr, dtype=mx.float64))
    e_kj, f_kj = term_kj.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    e_ev, f_ev = term_ev.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    e_kcal, f_kcal = term_kcal.energy_forces(mx.array(h2_ang, dtype=mx.float64))

    ha_to_ev = 27.211386245988
    ha_to_kj = ha_to_ev * 96.48533212331001
    ha_to_kcal = ha_to_kj / 4.184
    assert math.isclose(float(e_kj), float(e_ha) * ha_to_kj, rel_tol=1e-12)
    assert math.isclose(float(e_ev), float(e_ha) * ha_to_ev, rel_tol=1e-12)
    assert math.isclose(float(e_kcal), float(e_ha) * ha_to_kcal, rel_tol=1e-12)
    assert np.allclose(
        np.asarray(f_kj),
        np.asarray(f_ha) * (ha_to_kj / BOHR_TO_ANGSTROM),
        atol=1e-10,
    )

    # Exact consistency with QCForceTerm at functional="hf".
    ks_hf = KSForceTerm(
        ["H", "H"],
        "sto-3g",
        functional="hf",
        grid_level="coarse",
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    qc_rhf = QCForceTerm(
        ["H", "H"],
        "sto-3g",
        method="rhf",
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    e_ks_hf, f_ks_hf = ks_hf.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    e_qc_hf, f_qc_hf = qc_rhf.energy_forces(mx.array(h2_ang, dtype=mx.float64))
    assert math.isclose(float(e_ks_hf), float(e_qc_hf), abs_tol=1e-8)
    assert np.allclose(np.asarray(f_ks_hf), np.asarray(f_qc_hf), atol=1e-8)

    # Periodic cell must be rejected.
    with pytest.raises(ValueError, match="non-periodic"):
        term_kj.energy_forces(mx.array(h2_ang, dtype=mx.float64), cell=Cell.cubic(10.0))

    # 2-step steepest-descent relaxation lowers energy monotonically at every step.
    sd_res = minimize_energy(
        mx.array(h2_ang, dtype=mx.float64),
        term_kj,
        method="steepest_descent",
        max_steps=2,
        force_tolerance=1e-6,
    )
    sd_hist = np.asarray(sd_res.energy_history, dtype=np.float64)
    assert sd_hist.shape[0] == 3
    assert sd_hist[1] < sd_hist[0] and sd_hist[2] < sd_hist[1]
    pos_rel = np.asarray(sd_res.positions, dtype=np.float64)
    r_rel_bohr = float(np.linalg.norm(pos_rel[1] - pos_rel[0])) / BOHR_TO_ANGSTROM
    assert r_rel_bohr < 1.75

    # Open-shell UKS KSForceTerm with point_charges via energy_forces_with_mm.
    pc = PointChargeField(coords_bohr=[[2.2, 0.5, -0.7]], charges=[0.25], include_nuc_mm=True)
    oh_term = KSForceTerm(
        ["O", "H"],
        "sto-3g",
        functional="pbe0",
        grid_level="coarse",
        spin=1,
        unit="bohr",
        energy_unit="hartree",
        point_charges=pc,
    )
    assert oh_term.unrestricted is True
    e_oh, f_oh, f_mm = oh_term.energy_forces_with_mm(
        mx.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.85]], dtype=mx.float64)
    )
    assert math.isfinite(float(e_oh))
    assert f_mm is not None and f_mm.shape == (1, 3)
    tot_f = np.sum(np.asarray(f_oh), axis=0) + np.sum(np.asarray(f_mm), axis=0)
    assert float(np.max(np.abs(tot_f))) < 1e-10


@pytest.mark.gpu
def test_ks_gradient_metal_backend_parity() -> None:
    """Verify backend='metal' 3c and point-charge gradient contractions match CPU."""

    if not mx.metal.is_available():
        pytest.skip("Apple Silicon Metal GPU is unavailable")

    mol = _bent_h2o()
    pc = PointChargeField(
        coords_bohr=[[2.5, 0.7, -1.2], [-2.1, -1.5, 1.9]],
        charges=[0.42, -0.35],
        include_nuc_mm=True,
    )
    res_cpu = run_rks_gradient(
        mol,
        "def2-svp",
        functional="cam-b3lyp",
        grid_level="coarse",
        point_charges=pc,
        backend="cpu",
    )
    res_gpu = run_rks_gradient(
        mol,
        "def2-svp",
        functional="cam-b3lyp",
        grid_level="coarse",
        point_charges=pc,
        backend="metal",
    )
    assert res_cpu.mm_gradient is not None and res_gpu.mm_gradient is not None
    assert float(np.max(np.abs(res_gpu.gradient - res_cpu.gradient))) < 1e-4
    assert float(np.max(np.abs(res_gpu.mm_gradient - res_cpu.mm_gradient))) < 1e-4

    oh = _oh_radical()
    u_cpu = run_uks_gradient(oh, "def2-svp", functional="pbe0", grid_level="coarse", backend="cpu")
    u_gpu = run_uks_gradient(
        oh, "def2-svp", functional="pbe0", grid_level="coarse", backend="metal"
    )
    assert float(np.max(np.abs(u_gpu.gradient - u_cpu.gradient))) < 1e-4


def test_ks_force_term_inherits_omitted_settings_from_config() -> None:
    """Verify omitted functional and grid level come from the config, explicit ones win."""

    symbols = _bent_h2o().symbols
    rks_cfg = RKSConfig(functional="b3lyp", grid_level="coarse")
    uks_cfg = UKSConfig(functional="b3lyp", grid_level="coarse")
    for options in ({"rks_config": rks_cfg}, {"uks_config": uks_cfg, "unrestricted": True}):
        inherited = KSForceTerm(symbols, "sto-3g", **options)
        assert (inherited.functional.name, inherited.grid_level) == ("b3lyp", "coarse")
        explicit = KSForceTerm(
            symbols, "sto-3g", functional="blyp", grid_level="fine", **options
        )
        assert (explicit.functional.name, explicit.grid_level) == ("blyp", "fine")

    default = KSForceTerm(symbols, "sto-3g")
    assert (default.functional.name, default.grid_level) == ("pbe", "medium")
