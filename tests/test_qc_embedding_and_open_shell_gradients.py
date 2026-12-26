"""QM/MM point-charge embedding and open-shell RI-UHF/RI-UMP2 gradient tests."""

from __future__ import annotations

import importlib
import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.qc import (
    BasisSet,
    MolecularSystem,
    PointChargeField,
    QCForceTerm,
    RHFConfig,
    RHFGradientResult,
    RIMP2Config,
    RIMP2GradientResult,
    RIUMP2Config,
    RIUMP2GradientConfig,
    RIUMP2GradientResult,
    UHFConfig,
    UHFGradientResult,
    build_ri_integrals,
    compute_point_charge_attraction,
    contract_point_charge_gradients,
    load_basis,
    nuclear_mm_repulsion_energy,
    nuclear_mm_repulsion_gradients,
    ri_mp2_gradient,
    ri_rhf_gradient,
    ri_uhf_gradient,
    ri_ump2_gradient,
    run_rhf,
    run_rhf_gradient,
    run_ri_mp2,
    run_ri_rhf,
    run_ri_uhf,
    run_ri_ump2,
    run_rimp2,
    run_rimp2_gradient,
    run_riump2,
    run_riump2_gradient,
    run_uhf,
    run_uhf_gradient,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM

_H2O_BOHR = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, -1.4305, 1.1093)),
    ("H", (0.0, 1.4305, 1.1093)),
]
_OH_BOHR = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.85)),
]
_NH2_BOHR = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.52, 1.21)),
    ("H", (0.0, -1.52, 1.21)),
]
# Asymmetric bent triplet CH2 so all Cartesian coordinates carry nonzero forces.
_CH2_TRIPLET_BOHR = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.15, 1.82, 0.85)),
    ("H", (-0.08, -1.78, 0.92)),
]
# Pyramidalized non-planar triplet T1 formaldehyde (C=O stretched, H's bent out of plane).
_H2CO_T1_BOHR = [
    ("C", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.52)),
    ("H", (0.45, 1.72, -1.05)),
    ("H", (0.42, -1.70, -1.08)),
]
_O2_TRIPLET_BOHR = [
    ("O", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.0, 2.30)),
]
_H2_PLUS_BOHR = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 2.10)),
]
_H2_TRIPLET_BOHR = [
    ("H", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 1.80)),
]
_BEH_BOHR = [
    ("Be", (0.0, 0.0, 0.0)),
    ("H", (0.0, 0.0, 2.55)),
]

# Asymmetric classical MM point-charge cluster (water-like charges in Bohr).
_MM_COORDS_BOHR = np.array(
    [
        [3.6, 1.4, -0.9],
        [4.5, 2.5, -0.2],
        [2.9, 0.8, 0.7],
    ],
    dtype=np.float64,
)
_MM_CHARGES = np.array([-0.834, 0.417, 0.417], dtype=np.float64)

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)
_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=250,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)


def _make_system(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
    unit: str = "bohr",
) -> MolecularSystem:
    symbols = [sym for sym, _ in atoms]
    coords = [pos for _, pos in atoms]
    return MolecularSystem.from_positions(
        symbols,
        coords,
        charge=charge,
        spin=spin,
        unit=unit,
    )


def _random_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q_mat, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    return q_mat


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.mp"),
        importlib.import_module("pyscf.qmmm"),
        importlib.import_module("pyscf.scf"),
    )


def _eval_energy(
    system: MolecularSystem,
    basis_name: str,
    *,
    method: str,
    aux_basis: str | BasisSet | None = None,
    aux_basis_mp2: str | BasisSet | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    mp2_config: RIMP2Config | None = None,
    ump2_config: RIUMP2Config | None = None,
    rhf_config: RHFConfig | None = None,
    uhf_config: UHFConfig | None = None,
    lindep: float = 1e-12,
) -> float:
    ri = build_ri_integrals(
        system,
        basis_name,
        aux_basis=aux_basis,
        aux_basis_mp2=aux_basis_mp2,
        spherical=spherical,
        lindep=lindep,
        point_charges=point_charges,
    )
    if method in ("rhf", "rimp2"):
        rhf = run_rhf(ri, config=_TIGHT_RHF_CFG if rhf_config is None else rhf_config)
        assert rhf.converged
        if method == "rhf":
            return rhf.total_energy
        return run_rimp2(rhf, ri, system=system, config=mp2_config).total_energy
    uhf = run_uhf(
        ri,
        spin=system.spin,
        config=_TIGHT_UHF_CFG if uhf_config is None else uhf_config,
    )
    assert uhf.converged
    if method == "uhf":
        return uhf.total_energy
    return run_riump2(uhf, ri, system=system, config=ump2_config).total_energy


def _central_fd_qm_and_mm(
    system: MolecularSystem,
    basis_name: str,
    *,
    method: str,
    aux_basis: str | None = None,
    aux_basis_mp2: str | None = None,
    point_charges: PointChargeField | None = None,
    spherical: bool | None = None,
    mp2_config: RIMP2Config | None = None,
    ump2_config: RIUMP2Config | None = None,
    rhf_config: RHFConfig | None = None,
    uhf_config: UHFConfig | None = None,
    lindep: float = 1e-12,
    step: float = 5e-5,
    qm_mask: list[tuple[int, int]] | None = None,
    mm_mask: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    coords0 = system.positions_bohr.copy()
    grad_qm = np.zeros_like(coords0)
    targets_qm = (
        qm_mask
        if qm_mask is not None
        else [(a, ax) for a in range(system.n_atoms) for ax in range(3)]
    )
    for atom_idx, axis in targets_qm:
        vals: list[float] = []
        for sign in (-1.0, 1.0):
            c = coords0.copy()
            c[atom_idx, axis] += sign * step
            disp_sys = MolecularSystem.from_positions(
                system.symbols,
                c,
                charge=system.charge,
                spin=system.spin,
                unit="bohr",
            )
            vals.append(
                _eval_energy(
                    disp_sys,
                    basis_name,
                    method=method,
                    aux_basis=aux_basis,
                    aux_basis_mp2=aux_basis_mp2,
                    point_charges=point_charges,
                    spherical=spherical,
                    mp2_config=mp2_config,
                    ump2_config=ump2_config,
                    rhf_config=rhf_config,
                    uhf_config=uhf_config,
                    lindep=lindep,
                )
            )
        grad_qm[atom_idx, axis] = (vals[1] - vals[0]) / (2.0 * step)

    if point_charges is None:
        return grad_qm, None

    mm0 = point_charges.coords_bohr.copy()
    grad_mm = np.zeros_like(mm0)
    targets_mm = (
        mm_mask
        if mm_mask is not None
        else [(m, ax) for m in range(point_charges.n_charges) for ax in range(3)]
    )
    for mm_idx, axis in targets_mm:
        vals = []
        for sign in (-1.0, 1.0):
            mc = mm0.copy()
            mc[mm_idx, axis] += sign * step
            disp_pc = PointChargeField(
                coords_bohr=mc,
                charges=point_charges.charges,
                include_nuc_mm=point_charges.include_nuc_mm,
            )
            vals.append(
                _eval_energy(
                    system,
                    basis_name,
                    method=method,
                    aux_basis=aux_basis,
                    aux_basis_mp2=aux_basis_mp2,
                    point_charges=disp_pc,
                    spherical=spherical,
                    mp2_config=mp2_config,
                    ump2_config=ump2_config,
                    rhf_config=rhf_config,
                    uhf_config=uhf_config,
                    lindep=lindep,
                )
            )
        grad_mm[mm_idx, axis] = (vals[1] - vals[0]) / (2.0 * step)
    return grad_qm, grad_mm


def test_fixed_geometry_embedding_shares_ri_factors_and_matches_fresh_build(monkeypatch):
    system = _make_system(_H2O_BOHR)
    basis = load_basis(system, "sto-3g")
    field = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)
    options = dict(aux_basis_mp2="def2-svp-ri", eri_backend="cpu", schwarz_tol=1e-10)
    vacuum = build_ri_integrals(system, basis, **options)
    fresh = build_ri_integrals(system, basis, point_charges=field, **options)
    assert vacuum.b_tensor_mp2 is not None

    def forbidden(*args, **kwargs):
        pytest.fail("Changing the field must not rebuild or refreeze three-center factors")

    kernels = importlib.import_module("mlx_atomistic.qc.integrals")
    for name in ("compute_eri_2c_matrix", "_compute_eri_3c_with_info", "_freeze_ri_b_tensor"):
        monkeypatch.setattr(kernels, name, forbidden)

    embedded = vacuum.with_point_charges(system, basis, field)
    for name in ("b_tensor", "b_tensor_mp2", "overlap", "kinetic"):
        assert getattr(embedded, name) is getattr(vacuum, name)
        assert not getattr(embedded, name).flags.writeable
    assert not embedded.nuclear.flags.writeable
    assert embedded.point_charges is field and vacuum.point_charges is None
    np.testing.assert_array_equal(embedded.nuclear, fresh.nuclear)
    assert embedded.nuclear_repulsion_energy == fresh.nuclear_repulsion_energy
    for name in (
        "eri_precision",
        "eri_schwarz_tol",
        "eri_schwarz_tol_mp2",
        "basis_fingerprint",
        "aux_basis_fingerprint",
        "aux_basis_mp2_fingerprint",
        "geometry_basis_fingerprint",
        "electronic_embedding_fingerprint",
        "core_hamiltonian_fingerprint",
    ):
        assert getattr(embedded, name) == getattr(fresh, name)
    electronic = vacuum.with_point_charges(system, basis, replace(field, include_nuc_mm=False))
    assert electronic.nuclear_repulsion_energy == vacuum.nuclear_repulsion_energy
    assert electronic.nuclear_repulsion_energy != embedded.nuclear_repulsion_energy
    assert electronic.core_hamiltonian_fingerprint == embedded.core_hamiltonian_fingerprint
    assert electronic.electronic_embedding_fingerprint == embedded.electronic_embedding_fingerprint
    assert vacuum.core_hamiltonian_fingerprint != embedded.core_hamiltonian_fingerprint


def test_fixed_geometry_embedding_rejects_wrong_inputs_before_contraction(monkeypatch):
    system = _make_system(_H2O_BOHR)
    basis = load_basis(system, "sto-3g")
    field = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)
    vacuum = build_ri_integrals(system, basis, eri_backend="cpu")
    embedded = vacuum.with_point_charges(system, basis, field)

    def forbidden(*args, **kwargs):
        pytest.fail("Reject incompatible reuse before computing the new potential")

    kernels = importlib.import_module("mlx_atomistic.qc.integrals")
    monkeypatch.setattr(kernels, "compute_point_charge_attraction", forbidden)
    moved = replace(system, positions_bohr=system.positions_bohr + 0.1)
    with pytest.raises(ValueError, match="geometry"):
        vacuum.with_point_charges(moved, load_basis(moved, "sto-3g"), field)
    with pytest.raises(ValueError, match="orbital basis"):
        vacuum.with_point_charges(system, load_basis(system, "6-31g*"), field)
    with pytest.raises(ValueError, match="electron count"):
        vacuum.with_point_charges(replace(system, charge=1, spin=1), basis, field)
    with pytest.raises(ValueError, match="original vacuum"):
        embedded.with_point_charges(system, basis, field)
    # Removing the field label leaves its potential in the matrix.
    with pytest.raises(ValueError, match="original vacuum"):
        replace(embedded, point_charges=None).with_point_charges(system, basis, field)
    vacuum.b_tensor.setflags(write=True)
    with pytest.raises(ValueError, match="read-only"):
        vacuum.with_point_charges(system, basis, field)
    vacuum.b_tensor.setflags(write=False)
    vacuum.nuclear.setflags(write=True)
    vacuum.nuclear[0, 0] += 0.1
    vacuum.nuclear.setflags(write=False)
    with pytest.raises(ValueError, match="one-electron integrals have changed"):
        vacuum.with_point_charges(system, basis, field)


def test_point_charge_field_validation_and_primitives() -> None:
    """Validate PointChargeField, nuclear-MM, V_mm, and electronic QM/MM kernels."""

    pc_bohr = PointChargeField.from_positions(_MM_COORDS_BOHR, _MM_CHARGES, unit="bohr")
    pc_ang = PointChargeField.from_angstrom(_MM_COORDS_BOHR * BOHR_TO_ANGSTROM, _MM_CHARGES)
    assert pc_bohr.n_charges == 3
    assert pc_bohr.include_nuc_mm is True
    np.testing.assert_allclose(pc_ang.coords_bohr, pc_bohr.coords_bohr, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(pc_ang.charges, pc_bohr.charges)
    assert pc_bohr == PointChargeField(_MM_COORDS_BOHR.copy(), _MM_CHARGES.copy())
    assert pc_bohr != PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES, include_nuc_mm=False)

    with pytest.raises(ValueError, match="read-only"):
        pc_bohr.coords_bohr[0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        pc_bohr.charges[0] = 0.0

    # Empty fields are supported cleanly.
    pc_empty = PointChargeField.from_positions([], [])
    assert pc_empty.n_charges == 0
    assert pc_empty.coords_bohr.shape == (0, 3)
    assert pc_empty.charges.shape == (0,)
    assert pc_empty == PointChargeField(np.empty((0, 3)), np.empty((0,)))

    # Validation failures.
    with pytest.raises(ValueError, match="include_nuc_mm"):
        PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES, include_nuc_mm=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        PointChargeField(np.zeros((3, 2)), _MM_CHARGES)
    with pytest.raises(ValueError, match="length"):
        PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES[:2])
    with pytest.raises(ValueError, match="finite"):
        PointChargeField(np.array([[np.nan, 0.0, 0.0]]), np.array([1.0]))
    with pytest.raises(ValueError, match="finite"):
        PointChargeField(np.array([[1.0, 0.0, 0.0]]), np.array([np.inf]))
    with pytest.raises(ValueError, match="real-valued"):
        PointChargeField(np.zeros((1, 3), dtype=np.complex128), np.array([1.0]))
    with pytest.raises(ValueError, match="real numeric"):
        PointChargeField(np.zeros((1, 3)), np.array([True]))
    with pytest.raises(ValueError, match="unit"):
        PointChargeField.from_positions(_MM_COORDS_BOHR, _MM_CHARGES, unit="nm")

    h2o = _make_system(_H2O_BOHR)

    # Coincident QM-MM fails closed when include_nuc_mm=True.
    pc_coinc = PointChargeField(h2o.positions_bohr[:1], np.array([-0.5]), include_nuc_mm=True)
    with pytest.raises(ValueError, match="Coincident"):
        nuclear_mm_repulsion_energy(h2o, pc_coinc)
    with pytest.raises(ValueError, match="Coincident"):
        nuclear_mm_repulsion_gradients(h2o, pc_coinc)

    # include_nuc_mm=False returns exact 0.0 and zero gradients.
    pc_no_nuc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES, include_nuc_mm=False)
    assert nuclear_mm_repulsion_energy(h2o, pc_no_nuc) == 0.0
    g_qm_zero, g_mm_zero = nuclear_mm_repulsion_gradients(h2o, pc_no_nuc)
    np.testing.assert_array_equal(g_qm_zero, np.zeros((3, 3)))
    np.testing.assert_array_equal(g_mm_zero, np.zeros((3, 3)))

    # Empty field returns zeros for nuclear-MM and V_mm.
    orb_h2o = load_basis(h2o, "def2-svp")
    assert nuclear_mm_repulsion_energy(h2o, pc_empty) == 0.0
    g_qm_e, g_mm_e = nuclear_mm_repulsion_gradients(h2o, pc_empty)
    assert g_qm_e.shape == (3, 3) and g_mm_e.shape == (0, 3)
    np.testing.assert_array_equal(
        compute_point_charge_attraction(pc_empty, orb_h2o),
        np.zeros((orb_h2o.n_ao, orb_h2o.n_ao)),
    )
    rng = np.random.default_rng(17)
    p_sym = rng.standard_normal((orb_h2o.n_ao, orb_h2o.n_ao))
    p_sym = 0.5 * (p_sym + p_sym.T)
    ge_qm, ge_mm = contract_point_charge_gradients(h2o, orb_h2o, pc_empty, p_sym)
    assert ge_qm.shape == (3, 3) and ge_mm.shape == (0, 3)
    np.testing.assert_array_equal(ge_qm, np.zeros((3, 3)))

    # Close QM-MM distance (1e-110 Bohr) does not underflow r^3.
    h_sys = MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], spin=1, unit="bohr")
    pc_close = PointChargeField([[0.0, 0.0, 1e-110]], [0.5])
    gq_c, gm_c = nuclear_mm_repulsion_gradients(h_sys, pc_close)
    assert np.all(np.isfinite(gq_c)) and np.all(np.isfinite(gm_c))
    assert math.isclose(gq_c[0, 2], 0.5e220, rel_tol=1e-12)
    assert math.isclose(gm_c[0, 2], -0.5e220, rel_tol=1e-12)

    # Exact central FD (<= 1e-9 Ha/Bohr) and translational invariance on primitives.
    step = 1e-5
    for bas_name, sph in (("def2-svp", True), ("6-31g*", False)):
        orb = load_basis(h2o, bas_name, spherical=sph)
        p_mat = rng.standard_normal((orb.n_ao, orb.n_ao))
        p_mat = 0.5 * (p_mat + p_mat.T)

        gn_qm, gn_mm = nuclear_mm_repulsion_gradients(h2o, pc_bohr)
        ge_qm, ge_mm = contract_point_charge_gradients(h2o, orb, pc_bohr, p_mat)
        np.testing.assert_allclose(
            np.sum(gn_qm, axis=0) + np.sum(gn_mm, axis=0), 0.0, rtol=0.0, atol=1e-13
        )
        np.testing.assert_allclose(
            np.sum(ge_qm, axis=0) + np.sum(ge_mm, axis=0), 0.0, rtol=0.0, atol=1e-13
        )

        # FD w.r.t. QM nuclei.
        fd_n_qm = np.zeros_like(gn_qm)
        fd_e_qm = np.zeros_like(ge_qm)
        for a in range(h2o.n_atoms):
            for ax in range(3):
                cp = h2o.positions_bohr.copy()
                cm = h2o.positions_bohr.copy()
                cp[a, ax] += step
                cm[a, ax] -= step
                sp = MolecularSystem.from_positions(h2o.symbols, cp, unit="bohr")
                sm = MolecularSystem.from_positions(h2o.symbols, cm, unit="bohr")
                op = load_basis(sp, bas_name, spherical=sph)
                om = load_basis(sm, bas_name, spherical=sph)
                fd_n_qm[a, ax] = (
                    nuclear_mm_repulsion_energy(sp, pc_bohr)
                    - nuclear_mm_repulsion_energy(sm, pc_bohr)
                ) / (2.0 * step)
                vp = compute_point_charge_attraction(pc_bohr, op)
                vm = compute_point_charge_attraction(pc_bohr, om)
                fd_e_qm[a, ax] = float(np.sum(p_mat * (vp - vm))) / (2.0 * step)
        np.testing.assert_allclose(gn_qm, fd_n_qm, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(ge_qm, fd_e_qm, rtol=0.0, atol=1e-9)

        # FD w.r.t. MM point charges.
        fd_n_mm = np.zeros_like(gn_mm)
        fd_e_mm = np.zeros_like(ge_mm)
        for m in range(pc_bohr.n_charges):
            for ax in range(3):
                mp = pc_bohr.coords_bohr.copy()
                mm = pc_bohr.coords_bohr.copy()
                mp[m, ax] += step
                mm[m, ax] -= step
                fp = PointChargeField(mp, pc_bohr.charges)
                fm = PointChargeField(mm, pc_bohr.charges)
                fd_n_mm[m, ax] = (
                    nuclear_mm_repulsion_energy(h2o, fp) - nuclear_mm_repulsion_energy(h2o, fm)
                ) / (2.0 * step)
                vp = compute_point_charge_attraction(fp, orb)
                vm = compute_point_charge_attraction(fm, orb)
                fd_e_mm[m, ax] = float(np.sum(p_mat * (vp - vm))) / (2.0 * step)
        np.testing.assert_allclose(gn_mm, fd_n_mm, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(ge_mm, fd_e_mm, rtol=0.0, atol=1e-9)

    # Double-counting and mismatch guards on RIIntegrals + gradient wrappers.
    ri_emb = build_ri_integrals(h2o, "sto-3g", point_charges=pc_bohr)
    ri_gas = build_ri_integrals(h2o, "sto-3g")
    assert ri_emb.has_point_charges is True and ri_emb.point_charges == pc_bohr
    assert ri_gas.has_point_charges is False and ri_gas.point_charges is None

    pc_other = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES * 0.5)
    with pytest.raises(ValueError, match="point_charges"):
        run_rhf_gradient(h2o, "sto-3g", integrals=ri_emb)
    with pytest.raises(ValueError, match="point_charges"):
        run_rhf_gradient(h2o, "sto-3g", integrals=ri_gas, point_charges=pc_bohr)
    with pytest.raises(ValueError, match="does not match"):
        run_rhf_gradient(h2o, "sto-3g", integrals=ri_emb, point_charges=pc_other)

    g_auto = run_rhf_gradient(h2o, "sto-3g", point_charges=pc_bohr)
    g_pre = run_rhf_gradient(h2o, "sto-3g", integrals=ri_emb, point_charges=pc_bohr)
    np.testing.assert_allclose(g_pre.gradient, g_auto.gradient, rtol=0.0, atol=1e-12)
    assert g_pre.mm_gradient is not None and g_auto.mm_gradient is not None
    np.testing.assert_allclose(g_pre.mm_gradient, g_auto.mm_gradient, rtol=0.0, atol=1e-12)

    # High-level convenience runners match low-level build + run exactly.
    rhf_hi = run_ri_rhf(h2o, "sto-3g", point_charges=pc_bohr, config=_TIGHT_RHF_CFG)
    rhf_lo = run_rhf(ri_emb, config=_TIGHT_RHF_CFG)
    assert abs(rhf_hi.total_energy - rhf_lo.total_energy) <= 1e-14

    mp2_hi = run_ri_mp2(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        point_charges=pc_bohr,
        rhf_config=_TIGHT_RHF_CFG,
        mp2_config=RIMP2Config(frozen_core=True),
    )
    ri_split = build_ri_integrals(
        h2o,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        point_charges=pc_bohr,
    )
    mp2_lo = run_rimp2(
        run_rhf(ri_split, config=_TIGHT_RHF_CFG),
        ri_split,
        system=h2o,
        config=RIMP2Config(frozen_core=True),
    )
    assert abs(mp2_hi.total_energy - mp2_lo.total_energy) <= 1e-14

    oh = _make_system(_OH_BOHR, spin=1)
    uhf_hi = run_ri_uhf(oh, "sto-3g", point_charges=pc_bohr, config=_TIGHT_UHF_CFG)
    uhf_auto = run_uhf(oh, "sto-3g", point_charges=pc_bohr, config=_TIGHT_UHF_CFG)
    assert abs(uhf_hi.total_energy - uhf_auto.total_energy) <= 1e-14

    ump2_hi = run_ri_ump2(
        oh,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        point_charges=pc_bohr,
        uhf_config=_TIGHT_UHF_CFG,
        ump2_config=RIUMP2Config(frozen_core=True),
    )
    ri_oh_split = build_ri_integrals(
        oh,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        point_charges=pc_bohr,
    )
    ump2_lo = run_riump2(
        run_uhf(ri_oh_split, spin=1, config=_TIGHT_UHF_CFG),
        ri_oh_split,
        system=oh,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(ump2_hi.total_energy - ump2_lo.total_energy) <= 1e-14

    with pytest.raises(ValueError, match="initial_density_alpha"):
        run_ri_uhf(oh, "sto-3g", initial_density_alpha=uhf_hi.density_matrix_alpha)


def test_qmmm_gradients_fd_and_translational_invariance() -> None:
    """Verify QM and MM gradients against central FD for RHF, MP2, UHF, and UMP2."""

    h2o = _make_system(_H2O_BOHR)
    oh = _make_system(_OH_BOHR, spin=1)

    for include_nuc_mm in (True, False):
        pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES, include_nuc_mm=include_nuc_mm)

        # 1. Closed-shell RI-RHF with MM embedding.
        res_rhf = run_rhf_gradient(
            h2o, "def2-svp", aux_basis="def2-svp-jkfit", point_charges=pc
        )
        assert res_rhf.mm_gradient is not None and res_rhf.mm_forces is not None
        fd_qm, fd_mm = _central_fd_qm_and_mm(
            h2o, "def2-svp", method="rhf", aux_basis="def2-svp-jkfit", point_charges=pc
        )
        assert fd_mm is not None
        np.testing.assert_allclose(res_rhf.gradient, fd_qm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(res_rhf.mm_gradient, fd_mm, rtol=0.0, atol=1e-8)
        np.testing.assert_array_equal(res_rhf.mm_forces, -res_rhf.mm_gradient)
        np.testing.assert_allclose(
            np.sum(res_rhf.gradient, axis=0) + np.sum(res_rhf.mm_gradient, axis=0),
            0.0,
            rtol=0.0,
            atol=1e-12,
        )

        # 2. Closed-shell RI-MP2 (split-aux + frozen-core) with MM embedding.
        res_mp2 = run_rimp2_gradient(
            h2o,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            mp2_config=RIMP2Config(frozen_core=True),
            point_charges=pc,
        )
        assert res_mp2.cphf_converged
        assert res_mp2.mm_gradient is not None and res_mp2.mm_forces is not None
        # MP2 relaxed correlation density must contribute to the MM gradient.
        assert float(np.max(np.abs(res_mp2.mm_gradient - res_rhf.mm_gradient))) > 1e-4
        fd_qm, fd_mm = _central_fd_qm_and_mm(
            h2o,
            "def2-svp",
            method="rimp2",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            mp2_config=RIMP2Config(frozen_core=True),
            point_charges=pc,
        )
        assert fd_mm is not None
        np.testing.assert_allclose(res_mp2.gradient, fd_qm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(res_mp2.mm_gradient, fd_mm, rtol=0.0, atol=1e-8)
        np.testing.assert_array_equal(res_mp2.mm_forces, -res_mp2.mm_gradient)
        np.testing.assert_allclose(
            np.sum(res_mp2.gradient, axis=0) + np.sum(res_mp2.mm_gradient, axis=0),
            0.0,
            rtol=0.0,
            atol=1e-12,
        )

        # 3. Open-shell RI-UHF on OH doublet with MM embedding.
        res_uhf = run_uhf_gradient(oh, "def2-svp", aux_basis="def2-svp-jkfit", point_charges=pc)
        assert res_uhf.mm_gradient is not None and res_uhf.mm_forces is not None
        fd_qm, fd_mm = _central_fd_qm_and_mm(
            oh, "def2-svp", method="uhf", aux_basis="def2-svp-jkfit", point_charges=pc
        )
        assert fd_mm is not None
        np.testing.assert_allclose(res_uhf.gradient, fd_qm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(res_uhf.mm_gradient, fd_mm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(
            np.sum(res_uhf.gradient, axis=0) + np.sum(res_uhf.mm_gradient, axis=0),
            0.0,
            rtol=0.0,
            atol=1e-12,
        )

        # 4. Open-shell RI-UMP2 (split-aux + frozen-core) on OH doublet with MM embedding.
        res_ump2 = run_riump2_gradient(
            oh,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            ump2_config=RIUMP2Config(frozen_core=True),
            point_charges=pc,
        )
        assert res_ump2.cphf_converged
        assert res_ump2.mm_gradient is not None and res_ump2.mm_forces is not None
        assert float(np.max(np.abs(res_ump2.mm_gradient - res_uhf.mm_gradient))) > 1e-4
        fd_qm, fd_mm = _central_fd_qm_and_mm(
            oh,
            "def2-svp",
            method="riump2",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
            ump2_config=RIUMP2Config(frozen_core=True),
            point_charges=pc,
        )
        assert fd_mm is not None
        np.testing.assert_allclose(res_ump2.gradient, fd_qm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(res_ump2.mm_gradient, fd_mm, rtol=0.0, atol=1e-8)
        np.testing.assert_allclose(
            np.sum(res_ump2.gradient, axis=0) + np.sum(res_ump2.mm_gradient, axis=0),
            0.0,
            rtol=0.0,
            atol=1e-12,
        )

    # Empty PointChargeField matches gas-phase QM gradient identically and returns (0, 3) MM.
    pc_empty = PointChargeField.from_positions([], [])
    g_gas = run_rimp2_gradient(h2o, "sto-3g")
    g_emp = run_rimp2_gradient(h2o, "sto-3g", point_charges=pc_empty)
    assert g_gas.mm_gradient is None and g_gas.mm_forces is None
    assert g_emp.mm_gradient is not None and g_emp.mm_gradient.shape == (0, 3)
    assert g_emp.mm_forces is not None and g_emp.mm_forces.shape == (0, 3)
    np.testing.assert_allclose(g_emp.gradient, g_gas.gradient, rtol=0.0, atol=1e-14)


def test_closed_shell_equivalence_uhf_ump2_vs_rhf_rimp2() -> None:
    """Closed-shell RI-UHF and RI-UMP2 gradients match RI-RHF and RI-MP2 tightly."""

    assert ri_rhf_gradient is run_rhf_gradient
    assert ri_mp2_gradient is run_rimp2_gradient
    assert ri_uhf_gradient is run_uhf_gradient
    assert ri_ump2_gradient is run_riump2_gradient

    h2o = _make_system(_H2O_BOHR)
    pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)

    for bas, aux, sph, field in (
        ("def2-svp", "def2-svp-jkfit", True, None),
        ("6-31g*", "def2-svp-jkfit", False, pc),
    ):
        g_rhf = run_rhf_gradient(
            h2o,
            bas,
            aux_basis=aux,
            spherical=sph,
            point_charges=field,
            rhf_config=_TIGHT_RHF_CFG,
        )
        g_uhf = run_uhf_gradient(
            h2o,
            bas,
            aux_basis=aux,
            spherical=sph,
            point_charges=field,
            uhf_config=_TIGHT_UHF_CFG,
        )
        assert abs(g_uhf.total_energy - g_rhf.total_energy) <= 1e-12
        assert abs(g_uhf.s_squared) <= 1e-13
        np.testing.assert_allclose(g_uhf.gradient, g_rhf.gradient, rtol=0.0, atol=1e-11)
        if field is not None:
            assert g_uhf.mm_gradient is not None and g_rhf.mm_gradient is not None
            np.testing.assert_allclose(g_uhf.mm_gradient, g_rhf.mm_gradient, rtol=0.0, atol=1e-11)

    for aux2, fc, field in (
        (None, False, None),
        ("def2-svp-ri", False, None),
        (None, True, None),
        ("def2-svp-ri", True, pc),
    ):
        g_rmp2 = run_rimp2_gradient(
            h2o,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2=aux2,
            rhf_config=_TIGHT_RHF_CFG,
            mp2_config=RIMP2Config(frozen_core=fc),
            point_charges=field,
        )
        g_ump2 = run_riump2_gradient(
            h2o,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2=aux2,
            uhf_config=_TIGHT_UHF_CFG,
            ump2_config=RIUMP2Config(frozen_core=fc),
            point_charges=field,
        )
        assert g_rmp2.cphf_converged and g_ump2.cphf_converged
        assert abs(g_ump2.total_energy - g_rmp2.total_energy) <= 1e-12
        assert abs(g_ump2.correlation_energy - g_rmp2.correlation_energy) <= 1e-12
        np.testing.assert_allclose(g_ump2.gradient, g_rmp2.gradient, rtol=0.0, atol=1e-10)
        if field is not None:
            assert g_ump2.mm_gradient is not None and g_rmp2.mm_gradient is not None
            np.testing.assert_allclose(
                g_ump2.mm_gradient, g_rmp2.mm_gradient, rtol=0.0, atol=1e-10
            )


def test_open_shell_gradients_fd_doublets_triplets_and_edge_cases() -> None:
    """Verify open-shell RI-UHF and RI-UMP2 gradients on doublets, triplets, and edge cases."""

    oh = _make_system(_OH_BOHR, spin=1)
    nh2 = _make_system(_NH2_BOHR, spin=1)
    ch2 = _make_system(_CH2_TRIPLET_BOHR, spin=2)
    h2co_t1 = _make_system(_H2CO_T1_BOHR, spin=2)
    o2 = _make_system(_O2_TRIPLET_BOHR, spin=2)
    h2_plus = _make_system(_H2_PLUS_BOHR, charge=1, spin=1)
    h2_trip = _make_system(_H2_TRIPLET_BOHR, spin=2)
    beh = _make_system(_BEH_BOHR, spin=1)
    pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)

    cases = [
        ("OH AE single", oh, "sto-3g", "def2-svp-ri", None, None, RIUMP2Config(), None, None),
        (
            "NH2 FC split",
            nh2,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIUMP2Config(frozen_core=True),
            None,
            [(0, 2), (1, 1), (1, 2)],
        ),
        (
            "CH2 T1 AE single",
            ch2,
            "sto-3g",
            "def2-svp-ri",
            None,
            None,
            RIUMP2Config(),
            None,
            None,
        ),
        (
            "CH2 T1 FC split cart",
            ch2,
            "6-31g*",
            "def2-svp-jkfit",
            "def2-svp-ri",
            False,
            RIUMP2Config(frozen_core=True),
            pc,
            [(0, 0), (1, 1), (2, 2)],
        ),
        (
            "H2CO T1 FC split",
            h2co_t1,
            "sto-3g",
            "def2-svp-jkfit",
            "def2-svp-ri",
            None,
            RIUMP2Config(frozen_core=True),
            None,
            [(0, 2), (1, 2), (2, 0), (2, 1)],
        ),
        (
            "O2 triplet FC split",
            o2,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIUMP2Config(frozen_core=True),
            None,
            [(0, 2), (1, 2)],
        ),
        (
            "H2+ 1e n_beta=0",
            h2_plus,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIUMP2Config(),
            None,
            None,
        ),
        (
            "H2 triplet n_beta=0 aa-only",
            h2_trip,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIUMP2Config(),
            None,
            None,
        ),
        (
            "BeH n_ob=1 aa+ab no-bb",
            beh,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            RIUMP2Config(n_frozen=1),
            None,
            [(0, 2), (1, 2)],
        ),
    ]

    for label, sys0, bas, aux, aux2, sph, ucfg, field, qm_mask in cases:
        g_uhf = ri_uhf_gradient(
            sys0, bas, aux_basis=aux, spherical=sph, point_charges=field
        )
        g_ump2 = ri_ump2_gradient(
            sys0,
            bas,
            aux_basis=aux,
            aux_basis_mp2=aux2,
            spherical=sph,
            ump2_config=ucfg,
            point_charges=field,
        )
        assert g_ump2.cphf_converged, f"{label}: CPHF failed"
        assert g_ump2.cphf_residual <= 1e-11
        np.testing.assert_array_equal(g_uhf.forces, -g_uhf.gradient)
        np.testing.assert_array_equal(g_ump2.forces, -g_ump2.gradient)
        np.testing.assert_allclose(
            g_ump2.uhf_gradient + g_ump2.mp2_correlation_gradient,
            g_ump2.gradient,
            rtol=0.0,
            atol=1e-13,
            err_msg=label,
        )
        if field is None:
            np.testing.assert_allclose(
                np.sum(g_uhf.gradient, axis=0), 0.0, rtol=0.0, atol=1e-12, err_msg=label
            )
            np.testing.assert_allclose(
                np.sum(g_ump2.gradient, axis=0), 0.0, rtol=0.0, atol=1e-12, err_msg=label
            )
        else:
            assert g_uhf.mm_gradient is not None and g_ump2.mm_gradient is not None
            np.testing.assert_allclose(
                np.sum(g_ump2.gradient, axis=0) + np.sum(g_ump2.mm_gradient, axis=0),
                0.0,
                rtol=0.0,
                atol=1e-12,
                err_msg=label,
            )

        mm_mask = [(0, 0), (1, 2)] if field is not None else None
        fd_u_qm, fd_u_mm = _central_fd_qm_and_mm(
            sys0,
            bas,
            method="uhf",
            aux_basis=aux,
            spherical=sph,
            point_charges=field,
            qm_mask=qm_mask,
            mm_mask=mm_mask,
        )
        fd_m_qm, fd_m_mm = _central_fd_qm_and_mm(
            sys0,
            bas,
            method="riump2",
            aux_basis=aux,
            aux_basis_mp2=aux2,
            spherical=sph,
            ump2_config=ucfg,
            point_charges=field,
            qm_mask=qm_mask,
            mm_mask=mm_mask,
        )
        targets_qm = (
            qm_mask
            if qm_mask is not None
            else [(a, ax) for a in range(sys0.n_atoms) for ax in range(3)]
        )
        for a, ax in targets_qm:
            assert abs(g_uhf.gradient[a, ax] - fd_u_qm[a, ax]) <= 1e-7, f"{label} UHF QM"
            assert abs(g_ump2.gradient[a, ax] - fd_m_qm[a, ax]) <= 1e-7, f"{label} UMP2 QM"
        if field is not None:
            assert g_uhf.mm_gradient is not None and fd_u_mm is not None
            assert g_ump2.mm_gradient is not None and fd_m_mm is not None
            assert mm_mask is not None
            for m, ax in mm_mask:
                assert abs(g_uhf.mm_gradient[m, ax] - fd_u_mm[m, ax]) <= 1e-7, f"{label} UHF MM"
                assert abs(g_ump2.mm_gradient[m, ax] - fd_m_mm[m, ax]) <= 1e-7, f"{label} UMP2 MM"

    # H2+ 1e has zero correlation, H2 triplet has nonzero E_aa and zero E_os.
    g_h2p = ri_ump2_gradient(h2_plus, "def2-svp")
    assert g_h2p.correlation_energy == 0.0
    np.testing.assert_array_equal(g_h2p.gradient, g_h2p.uhf_gradient)

    g_h2t = ri_ump2_gradient(h2_trip, "def2-svp")
    assert g_h2t.same_spin_energy < -1e-4
    assert g_h2t.opposite_spin_energy == 0.0

    # Dropped-aux (lindep=2e-4) and dropped-AO (lindep_ao=0.05) on open-shell OH.
    g_u_aux = ri_uhf_gradient(oh, "sto-3g", aux_basis="def2-svp-ri", lindep=2e-4)
    fd_u_aux, _ = _central_fd_qm_and_mm(
        oh, "sto-3g", method="uhf", aux_basis="def2-svp-ri", lindep=2e-4, qm_mask=[(0, 2), (1, 2)]
    )
    assert abs(g_u_aux.gradient[0, 2] - fd_u_aux[0, 2]) <= 1e-8
    assert abs(g_u_aux.gradient[1, 2] - fd_u_aux[1, 2]) <= 1e-8

    g_m_aux = ri_ump2_gradient(
        oh,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        ump2_config=RIUMP2Config(frozen_core=True),
        lindep=2e-4,
    )
    fd_m_aux, _ = _central_fd_qm_and_mm(
        oh,
        "sto-3g",
        method="riump2",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        ump2_config=RIUMP2Config(frozen_core=True),
        lindep=2e-4,
        qm_mask=[(0, 2), (1, 2)],
    )
    assert abs(g_m_aux.gradient[0, 2] - fd_m_aux[0, 2]) <= 1e-8
    assert abs(g_m_aux.gradient[1, 2] - fd_m_aux[1, 2]) <= 1e-8

    cfg_ao_ld = replace(_TIGHT_UHF_CFG, lindep_ao=0.08)
    ri_oh = build_ri_integrals(
        oh, "def2-svp", aux_basis="def2-svp-jkfit", aux_basis_mp2="def2-svp-ri"
    )
    uhf_ld = run_uhf(ri_oh, spin=1, config=cfg_ao_ld)
    assert uhf_ld.converged and uhf_ld.n_mo < ri_oh.n_ao
    g_u_ld = ri_uhf_gradient(
        oh, "def2-svp", aux_basis="def2-svp-jkfit", uhf_config=cfg_ao_ld
    )
    g_m_ld = ri_ump2_gradient(
        oh,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_config=cfg_ao_ld,
        ump2_config=RIUMP2Config(frozen_core=True),
    )
    fd_u_ld, _ = _central_fd_qm_and_mm(
        oh,
        "def2-svp",
        method="uhf",
        aux_basis="def2-svp-jkfit",
        uhf_config=cfg_ao_ld,
        step=1e-5,
        qm_mask=[(1, 2)],
    )
    fd_m_ld, _ = _central_fd_qm_and_mm(
        oh,
        "def2-svp",
        method="riump2",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_config=cfg_ao_ld,
        ump2_config=RIUMP2Config(frozen_core=True),
        step=1e-5,
        qm_mask=[(1, 2)],
    )
    assert abs(g_u_ld.gradient[1, 2] - fd_u_ld[1, 2]) <= 1e-8
    assert abs(g_m_ld.gradient[1, 2] - fd_m_ld[1, 2]) <= 1e-8

    # Semicanonical invariance under arbitrary intra-block active/virtual rotations.
    uhf_can = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    rng = np.random.default_rng(77)
    n_frz = 1
    ca = uhf_can.mo_coefficients_alpha.copy()
    cb = uhf_can.mo_coefficients_beta.copy()
    u_oa, _ = scipy.linalg.qr(rng.standard_normal((uhf_can.n_alpha - n_frz,) * 2))
    u_va, _ = scipy.linalg.qr(rng.standard_normal((uhf_can.n_mo - uhf_can.n_alpha,) * 2))
    u_ob, _ = scipy.linalg.qr(rng.standard_normal((uhf_can.n_beta - n_frz,) * 2))
    u_vb, _ = scipy.linalg.qr(rng.standard_normal((uhf_can.n_mo - uhf_can.n_beta,) * 2))
    ca[:, n_frz : uhf_can.n_alpha] = ca[:, n_frz : uhf_can.n_alpha] @ u_oa
    ca[:, uhf_can.n_alpha :] = ca[:, uhf_can.n_alpha :] @ u_va
    cb[:, n_frz : uhf_can.n_beta] = cb[:, n_frz : uhf_can.n_beta] @ u_ob
    cb[:, uhf_can.n_beta :] = cb[:, uhf_can.n_beta :] @ u_vb
    uhf_rot = replace(uhf_can, mo_coefficients_alpha=ca, mo_coefficients_beta=cb)
    g_can = ri_ump2_gradient(
        oh,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_result=uhf_can,
        integrals=ri_oh,
        ump2_config=RIUMP2Config(frozen_core=True),
    )
    g_rot = ri_ump2_gradient(
        oh,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_result=uhf_rot,
        integrals=ri_oh,
        ump2_config=RIUMP2Config(frozen_core=True),
    )
    np.testing.assert_allclose(g_rot.gradient, g_can.gradient, rtol=0.0, atol=1e-12)

    # SO(3) rotational equivariance on triplet CH2 with MM point charges.
    rot = _random_so3(909)
    shift = np.array([1.7, -2.3, 0.9], dtype=np.float64)
    ch2_rot = MolecularSystem.from_positions(
        ch2.symbols, ch2.positions_bohr @ rot.T + shift, spin=2, unit="bohr"
    )
    pc_rot = PointChargeField(pc.coords_bohr @ rot.T + shift, pc.charges)
    g0 = ri_ump2_gradient(
        ch2,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_config=_TIGHT_UHF_CFG,
        point_charges=pc,
    )
    g1 = ri_ump2_gradient(
        ch2_rot,
        "sto-3g",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
        uhf_config=_TIGHT_UHF_CFG,
        point_charges=pc_rot,
    )
    assert g0.mm_gradient is not None and g1.mm_gradient is not None
    np.testing.assert_allclose(g1.gradient, g0.gradient @ rot.T, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(g1.mm_gradient, g0.mm_gradient @ rot.T, rtol=0.0, atol=1e-12)


def test_qc_force_term_open_shell_lbfgs_and_qmmm() -> None:
    """Verify QCForceTerm open-shell methods, triplet L-BFGS opt, and QM/MM forces."""

    # Method alias normalization.
    for raw_method, canonical in (
        ("rhf", "rhf"),
        ("ri-rhf", "rhf"),
        ("rimp2", "rimp2"),
        ("ri-mp2", "rimp2"),
        ("uhf", "uhf"),
        ("ri-uhf", "uhf"),
        ("riump2", "riump2"),
        ("ri-ump2", "riump2"),
    ):
        spin_val = 2 if canonical in ("uhf", "riump2") else 0
        ft = QCForceTerm(["C", "H", "H"], "sto-3g", method=raw_method, spin=spin_val)  # type: ignore[arg-type]
        assert ft.method == canonical

    # Triplet CH2 L-BFGS geometry optimization with RI-UHF and RI-UMP2.
    ch2_init_bohr = np.array(
        [[0.0, 0.0, 0.0], [0.0, 1.95, 1.10], [0.0, -1.95, 1.10]],
        dtype=np.float64,
    )
    for method in ("ri-uhf", "ri-ump2"):
        term = QCForceTerm(
            ["C", "H", "H"],
            "sto-3g",
            method=method,  # type: ignore[arg-type]
            spin=2,
            unit="bohr",
            energy_unit="hartree",
        )
        opt = minimize_energy(
            ch2_init_bohr,
            term,
            method="l-bfgs",
            max_steps=30,
            force_tolerance=1e-4,
        )
        assert opt.converged, f"L-BFGS failed for triplet CH2 ({method})"
        assert float(np.asarray(opt.max_force_history[-1])) < 1e-4
        assert float(np.asarray(opt.energy)) < float(np.asarray(opt.energy_history[0]))
        pos_eq = np.asarray(opt.positions, dtype=np.float64)
        v1 = pos_eq[1] - pos_eq[0]
        v2 = pos_eq[2] - pos_eq[0]
        r_ch = float(np.linalg.norm(v1))
        angle_deg = math.degrees(
            math.acos(
                np.clip(float(np.dot(v1, v2)) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)
            )
        )
        assert 1.95 < r_ch < 2.25
        assert 120.0 < angle_deg < 145.0

    # QM/MM QCForceTerm: embedded point_charges, energy_forces_with_mm, and unit scaling.
    pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)
    oh_bohr = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.85]], dtype=np.float64)
    oh_ang = oh_bohr * BOHR_TO_ANGSTROM

    term_ha = QCForceTerm(
        ["O", "H"],
        "sto-3g",
        method="ri-ump2",
        spin=1,
        point_charges=pc,
        unit="bohr",
        energy_unit="hartree",
    )
    term_kj = QCForceTerm(
        ["O", "H"],
        "sto-3g",
        method="ri-ump2",
        spin=1,
        point_charges=pc,
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    e_ha, fq_ha, fm_ha = term_ha.energy_forces_with_mm(mx.array(oh_bohr, dtype=mx.float64))
    e_ha2, fq_ha2 = term_ha.energy_forces(mx.array(oh_bohr, dtype=mx.float64))
    assert fm_ha is not None
    assert math.isclose(float(np.asarray(e_ha)), float(np.asarray(e_ha2)), rel_tol=1e-14)
    np.testing.assert_allclose(np.asarray(fq_ha), np.asarray(fq_ha2), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        np.sum(np.asarray(fq_ha), axis=0) + np.sum(np.asarray(fm_ha), axis=0),
        0.0,
        rtol=0.0,
        atol=1e-12,
    )

    e_kj, fq_kj, fm_kj = term_kj.energy_forces_with_mm(mx.array(oh_ang, dtype=mx.float64))
    assert fm_kj is not None
    ha_to_kj = 27.211386245988 * 96.48533212331001
    assert math.isclose(
        float(np.asarray(e_kj)), float(np.asarray(e_ha)) * ha_to_kj, rel_tol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(fq_kj), np.asarray(fq_ha) * (ha_to_kj / BOHR_TO_ANGSTROM), rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(fm_kj), np.asarray(fm_ha) * (ha_to_kj / BOHR_TO_ANGSTROM), rtol=1e-12
    )

    # Override point_charges in energy_forces_with_mm and gas-phase None check.
    term_gas = QCForceTerm(
        ["O", "H"], "sto-3g", method="ri-uhf", spin=1, unit="bohr", energy_unit="hartree"
    )
    _, _, fm_none = term_gas.energy_forces_with_mm(mx.array(oh_bohr, dtype=mx.float64))
    assert fm_none is None
    _, _, fm_override = term_gas.energy_forces_with_mm(
        mx.array(oh_bohr, dtype=mx.float64), point_charges=pc
    )
    assert fm_override is not None and np.asarray(fm_override).shape == (3, 3)

    # Result immutability, equality, and validation guards.
    oh_sys = _make_system(_OH_BOHR, spin=1)
    gu1 = run_uhf_gradient(oh_sys, "sto-3g", point_charges=pc)
    gu2 = run_uhf_gradient(oh_sys, "sto-3g", point_charges=pc)
    assert isinstance(gu1, UHFGradientResult) and gu1 == gu2
    assert gu1.mm_gradient is not None
    with pytest.raises(ValueError, match="read-only"):
        gu1.mm_gradient[0, 0] = 0.0

    gm1 = run_riump2_gradient(oh_sys, "sto-3g", point_charges=pc)
    gm2 = run_riump2_gradient(oh_sys, "sto-3g", point_charges=pc)
    assert isinstance(gm1, RIUMP2GradientResult) and gm1 == gm2
    assert gm1.mm_forces is not None
    with pytest.raises(ValueError, match="read-only"):
        gm1.mm_forces[0, 0] = 0.0

    with pytest.raises(ValueError, match="closed-shell"):
        QCForceTerm(["O", "H"], "sto-3g", method="ri-rhf", spin=1)
    with pytest.raises(ValueError, match="closed-shell"):
        QCForceTerm(["O", "H"], "sto-3g", method="ri-mp2", spin=1)
    with pytest.raises(ValueError, match="aux_basis_mp2"):
        QCForceTerm(["O", "H"], "sto-3g", method="ri-uhf", spin=1, aux_basis_mp2="def2-svp-ri")
    with pytest.raises(ValueError, match="rhf_config"):
        QCForceTerm(["O", "H"], "sto-3g", method="uhf", spin=1, rhf_config=RHFConfig())
    with pytest.raises(ValueError, match="uhf_config"):
        QCForceTerm(["H", "H"], "sto-3g", method="rhf", uhf_config=UHFConfig())
    with pytest.raises(ValueError, match="mp2_config"):
        QCForceTerm(["O", "H"], "sto-3g", method="ri-ump2", spin=1, mp2_config=RIMP2Config())
    with pytest.raises(ValueError, match="ump2_config"):
        QCForceTerm(["H", "H"], "sto-3g", method="ri-mp2", ump2_config=RIUMP2Config())
    with pytest.raises(ValueError, match="mp2_config"):
        QCForceTerm(["H", "H"], "sto-3g", method="rhf", mp2_config=RIMP2Config())
    with pytest.raises(ValueError, match="ump2_config"):
        QCForceTerm(["O", "H"], "sto-3g", method="uhf", spin=1, ump2_config=RIUMP2Config())
    with pytest.raises(ValueError, match="grad_config"):
        QCForceTerm(["H", "H"], "sto-3g", method="rhf", grad_config=RIUMP2GradientConfig())
    with pytest.raises(ValueError, match="cphf_tol"):
        RIUMP2GradientConfig(cphf_tol=-1.0)
    with pytest.raises(ValueError, match="cphf_max_iter"):
        RIUMP2GradientConfig(cphf_max_iter=0)
    with pytest.raises(ValueError, match="cell must be None"):
        term_ha.energy_forces_with_mm(
            mx.array(oh_bohr, dtype=mx.float64), cell=Cell.orthorhombic((10.0, 10.0, 10.0))
        )

    # P1 regression: run_riump2 accepts explicit b_tensor + system + point_charges (frozen core).
    ri_oh = build_ri_integrals(oh_sys, "sto-3g", point_charges=pc)
    uhf_oh = run_uhf(ri_oh, config=UHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10))
    mp2_via_ri = run_riump2(
        uhf_oh,
        ri_oh,
        system=oh_sys,
        config=RIUMP2Config(frozen_core=True),
    )
    mp2_via_b = run_riump2(
        uhf_oh,
        b_tensor=ri_oh.b_tensor,
        system=oh_sys,
        point_charges=pc,
        config=RIUMP2Config(frozen_core=True),
    )
    assert math.isclose(mp2_via_b.total_energy, mp2_via_ri.total_energy, rel_tol=0.0, abs_tol=1e-13)
    with pytest.raises(ValueError, match="does not match integrals.point_charges"):
        run_riump2(
            uhf_oh,
            ri_oh,
            system=oh_sys,
            point_charges=PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES * 0.5),
            config=RIUMP2Config(frozen_core=True),
        )

    # Unpaired mm_gradient / mm_forces rejected on result dataclasses.
    z2 = np.zeros((2, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="mm_gradient and mm_forces"):
        RHFGradientResult(z2, z2, z2, z2, z2, -1.0, mm_gradient=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="mm_gradient and mm_forces"):
        RIMP2GradientResult(
            z2, z2, z2, z2, -1.0, -1.0, 0.0, 0, True, 0, 0.0, mm_forces=np.zeros((1, 3))
        )


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "spin", "basis_name", "aux_name", "with_mm"),
    [
        (_H2O_BOHR, 0, "def2-svp", "def2-svp-jkfit", True),
        (_OH_BOHR, 1, "def2-svp", "def2-svp-jkfit", False),
        (_OH_BOHR, 1, "def2-svp", "def2-svp-jkfit", True),
        (_CH2_TRIPLET_BOHR, 2, "def2-svp", "def2-svp-jkfit", False),
        (_CH2_TRIPLET_BOHR, 2, "def2-svp", "def2-svp-jkfit", True),
        (_H2CO_T1_BOHR, 2, "def2-svp", "def2-svp-jkfit", False),
        (_H2CO_T1_BOHR, 2, "def2-svp", "def2-svp-jkfit", True),
    ],
    ids=[
        "H2O-RHF-MM",
        "OH-UHF-gas",
        "OH-UHF-MM",
        "CH2-T1-UHF-gas",
        "CH2-T1-UHF-MM",
        "H2CO-T1-UHF-gas",
        "H2CO-T1-UHF-MM",
    ],
)
def test_pyscf_reference_scf_qmmm_and_uhf_gradient_parity(
    atoms,
    spin: int,
    basis_name: str,
    aux_name: str,
    with_mm: bool,
) -> None:
    """Compare analytic DF-RHF and DF-UHF QM+MM gradients directly against PySCF."""

    gto_mod, _, qmmm_mod, scf_mod = _load_pyscf_modules()
    mol = gto_mod.M(
        atom=atoms,
        basis=basis_name,
        spin=spin,
        unit="Bohr",
        verbose=0,
    )
    base_mf = (
        scf_mod.RHF(mol).density_fit(auxbasis=aux_name)
        if spin == 0
        else scf_mod.UHF(mol).density_fit(auxbasis=aux_name)
    )
    mf = (
        qmmm_mod.mm_charge(base_mf, _MM_COORDS_BOHR, _MM_CHARGES, unit="Bohr")
        if with_mm
        else base_mf
    )
    mf.direct_scf = False
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.diis_space = 16
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged
    g_py = mf.nuc_grad_method()
    g_qm_py = g_py.kernel()
    if with_mm:
        dm = mf.make_rdm1()
        dm_tot = dm if spin == 0 else dm[0] + dm[1]
        g_mm_py = g_py.grad_nuc_mm() + g_py.grad_hcore_mm(dm_tot)
    else:
        g_mm_py = None

    system = _make_system(atoms, spin=spin)
    pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES) if with_mm else None
    if spin == 0:
        res = run_rhf_gradient(system, basis_name, aux_basis=aux_name, point_charges=pc)
    else:
        res = run_uhf_gradient(system, basis_name, aux_basis=aux_name, point_charges=pc)

    assert abs(res.total_energy - float(mf.e_tot)) <= 1e-10
    np.testing.assert_allclose(res.gradient, g_qm_py, rtol=0.0, atol=1e-9)
    if with_mm:
        assert res.mm_gradient is not None and g_mm_py is not None
        np.testing.assert_allclose(res.mm_gradient, g_mm_py, rtol=0.0, atol=1e-9)


@pytest.mark.reference
@pytest.mark.parametrize(
    ("atoms", "spin", "frozen_core", "with_mm", "qm_mask", "mm_mask"),
    [
        (_H2O_BOHR, 0, True, True, [(0, 2), (1, 1)], [(0, 0), (2, 2)]),
        (_OH_BOHR, 1, True, False, [(0, 2), (1, 2)], None),
        (_OH_BOHR, 1, True, True, [(0, 0), (1, 2)], [(0, 1), (1, 2)]),
        (_CH2_TRIPLET_BOHR, 2, True, True, [(0, 1), (1, 0), (2, 2)], [(0, 2), (2, 0)]),
        (_H2CO_T1_BOHR, 2, True, False, [(0, 2), (1, 2), (2, 0)], None),
    ],
    ids=[
        "H2O-MP2-FC-MM",
        "OH-UMP2-FC-gas",
        "OH-UMP2-FC-MM",
        "CH2-T1-UMP2-FC-MM",
        "H2CO-T1-UMP2-FC-gas",
    ],
)
def test_pyscf_reference_mp2_and_ump2_qmmm_gradient_parity(
    atoms,
    spin: int,
    frozen_core: bool,
    with_mm: bool,
    qm_mask: list[tuple[int, int]],
    mm_mask: list[tuple[int, int]] | None,
) -> None:
    """Compare analytic RI-MP2 and RI-UMP2 QM+MM gradients against PySCF DF-MP2/UMP2 FD."""

    gto_mod, mp_mod, qmmm_mod, scf_mod = _load_pyscf_modules()
    basis_name = "def2-svp"
    aux_scf = "def2-svp-jkfit"
    aux_mp2 = "def2-svp-ri"
    step = 1e-4

    def _pyscf_mp2_energy(coords_qm: np.ndarray, coords_mm: np.ndarray | None) -> float:
        mol = gto_mod.M(
            atom=[(atoms[i][0], tuple(coords_qm[i])) for i in range(len(atoms))],
            basis=basis_name,
            spin=spin,
            unit="Bohr",
            verbose=0,
        )
        base_mf = (
            scf_mod.RHF(mol).density_fit(auxbasis=aux_scf)
            if spin == 0
            else scf_mod.UHF(mol).density_fit(auxbasis=aux_scf)
        )
        mf = (
            qmmm_mod.mm_charge(base_mf, coords_mm, _MM_CHARGES, unit="Bohr")
            if coords_mm is not None
            else base_mf
        )
        mf.direct_scf = False
        mf.conv_tol = 1e-14 if spin == 0 else 1e-13
        mf.conv_tol_grad = 1e-12 if spin == 0 else 1e-10
        mf.diis_space = 16
        mf.max_cycle = 300
        mf.kernel()
        assert mf.converged
        m2 = (
            mp_mod.MP2(mf).density_fit(auxbasis=aux_mp2)
            if spin == 0
            else mp_mod.UMP2(mf).density_fit(auxbasis=aux_mp2)
        )
        if frozen_core:
            m2 = m2.set_frozen()
        m2.kernel()
        return float(mf.e_tot + m2.e_corr)

    system = _make_system(atoms, spin=spin)
    pc = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES) if with_mm else None
    e_py0 = _pyscf_mp2_energy(system.positions_bohr, _MM_COORDS_BOHR if with_mm else None)

    if spin == 0:
        res = run_rimp2_gradient(
            system,
            basis_name,
            aux_basis=aux_scf,
            aux_basis_mp2=aux_mp2,
            mp2_config=RIMP2Config(frozen_core=frozen_core),
            point_charges=pc,
        )
    else:
        res = run_riump2_gradient(
            system,
            basis_name,
            aux_basis=aux_scf,
            aux_basis_mp2=aux_mp2,
            ump2_config=RIUMP2Config(frozen_core=frozen_core),
            point_charges=pc,
        )
    assert res.cphf_converged
    assert abs(res.total_energy - e_py0) <= 1e-10

    coords0 = system.positions_bohr.copy()
    for atom_idx, axis in qm_mask:
        cp = coords0.copy()
        cm = coords0.copy()
        cp[atom_idx, axis] += step
        cm[atom_idx, axis] -= step
        ep = _pyscf_mp2_energy(cp, _MM_COORDS_BOHR if with_mm else None)
        em = _pyscf_mp2_energy(cm, _MM_COORDS_BOHR if with_mm else None)
        fd_val = (ep - em) / (2.0 * step)
        assert abs(res.gradient[atom_idx, axis] - fd_val) <= 1e-8

    if with_mm:
        assert res.mm_gradient is not None and mm_mask is not None
        for mm_idx, axis in mm_mask:
            mp = _MM_COORDS_BOHR.copy()
            mm = _MM_COORDS_BOHR.copy()
            mp[mm_idx, axis] += step
            mm[mm_idx, axis] -= step
            ep = _pyscf_mp2_energy(coords0, mp)
            em = _pyscf_mp2_energy(coords0, mm)
            fd_val = (ep - em) / (2.0 * step)
            assert abs(res.mm_gradient[mm_idx, axis] - fd_val) <= 1e-8
