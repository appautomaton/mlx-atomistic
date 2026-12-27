"""Unit, PySCF reference, and Ozaki-II Metal 4 tests for mlx_atomistic.qc."""

from __future__ import annotations

import importlib
import math
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc._mp2_metal as _mp2_metal
import mlx_atomistic.qc.mp2 as mp2_module
from mlx_atomistic._ozaki import metal as ozaki_metal
from mlx_atomistic._ozaki.packing import Panel, squared_norm_bound
from mlx_atomistic._ozaki.policy import MODULI, SLAB_K, Hardware, choose_prefix
from mlx_atomistic.core import Atoms
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RHFResult,
    RIIntegrals,
    RIMP2Config,
    RKSConfig,
    build_molecular_grid,
    build_ri_b_tensor,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_rimp2,
    run_rks,
)
from mlx_atomistic.qc._backend import (
    bounded_qc_allocator,
    ensure_ozaki_available,
    max_width_for_ozaki,
    qc_gemm,
    round_rows_for_ozaki,
)
from mlx_atomistic.qc._diis import PulayDIIS
from mlx_atomistic.qc._mp2_metal import run_rimp2_mlx_fp32, run_rimp2_ozaki_metal
from mlx_atomistic.qc.molecule import _CHEMCORE_ORBITALS, BOHR_TO_ANGSTROM

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "qc" / "h2o_sto3g_ri.npz"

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

_REF_MOLECULES = {
    "H2": [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.74))],
    "H2O": [("O", (0.0, 0.0, 0.0)), ("H", (0.0, -0.757, 0.587)), ("H", (0.0, 0.757, 0.587))],
    "NH3": [
        ("N", (0.0, 0.0, 0.0)),
        ("H", (0.0, -0.9377, -0.3816)),
        ("H", (0.8121, 0.4689, -0.3816)),
        ("H", (-0.8121, 0.4689, -0.3816)),
    ],
    "CH4": [
        ("C", (0.0, 0.0, 0.0)),
        ("H", (0.6291, 0.6291, 0.6291)),
        ("H", (-0.6291, -0.6291, 0.6291)),
        ("H", (-0.6291, 0.6291, -0.6291)),
        ("H", (0.6291, -0.6291, -0.6291)),
    ],
    "C2H5OH": [
        ("C", (-1.1867, -0.2472, 0.0000)),
        ("C", (0.2856, 0.1460, 0.0000)),
        ("O", (1.0315, -1.0642, 0.0000)),
        ("H", (-1.7010, 0.1332, 0.8880)),
        ("H", (-1.7010, 0.1332, -0.8880)),
        ("H", (-1.2797, -1.3372, 0.0000)),
        ("H", (0.5030, 0.7453, 0.8891)),
        ("H", (0.5030, 0.7453, -0.8891)),
        ("H", (1.9647, -0.8075, 0.0000)),
    ],
}


def _load_h2o_fixture() -> tuple[MolecularSystem, RIIntegrals, dict[str, float]]:
    assert FIXTURE_PATH.is_file()
    assert FIXTURE_PATH.stat().st_size < 25_000
    with np.load(FIXTURE_PATH, allow_pickle=False) as data:
        assert str(data["source_engine"]) == "pyscf"
        assert str(data["source_version"]) == "2.15.1"
        system = MolecularSystem.from_positions(
            [int(z) for z in data["atomic_numbers"]],
            data["positions_bohr"],
            unit="bohr",
        )
        integrals = RIIntegrals(
            overlap=data["overlap"],
            kinetic=data["kinetic"],
            nuclear=data["nuclear"],
            b_tensor=data["b_tensor"],
            nuclear_repulsion_energy=float(data["ref_e_nuc"]),
            n_electrons=system.n_electrons,
        )
        refs = {
            "e_nuc": float(data["ref_e_nuc"]),
            "e_rhf": float(data["ref_e_rhf"]),
            "e_mp2_corr": float(data["ref_e_mp2_corr"]),
            "e_mp2_os": float(data["ref_e_mp2_os"]),
            "e_mp2_ss": float(data["ref_e_mp2_ss"]),
            "e_mp2_fc_corr": float(data["ref_e_mp2_fc_corr"]),
            "e_mp2_fc_os": float(data["ref_e_mp2_fc_os"]),
            "e_mp2_fc_ss": float(data["ref_e_mp2_fc_ss"]),
            "n_frozen_fc": float(data["ref_n_frozen_fc"]),
        }
    return system, integrals, refs


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.df"),
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.mp"),
        importlib.import_module("pyscf.scf"),
        importlib.import_module("pyscf.data.elements"),
    )


def _run_pyscf_and_build_inputs(
    atoms_angstrom: list[tuple[str, tuple[float, float, float]]],
    *,
    basis: str = "def2-svp",
    aux_jk: str = "def2-svp-jkfit",
    aux_ri: str = "def2-svp-ri",
):
    df_mod, gto_mod, mp_mod, scf_mod, _ = _load_pyscf_modules()
    mol = gto_mod.M(atom=atoms_angstrom, basis=basis, unit="Angstrom", verbose=0)
    mf = scf_mod.RHF(mol).density_fit(auxbasis=aux_jk)
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 100
    mf.kernel()
    assert mf.converged

    mp_ae = mp_mod.MP2(mf).density_fit(auxbasis=aux_ri)
    mp_ae.kernel()
    mp_fc = mp_mod.MP2(mf).density_fit(auxbasis=aux_ri).set_frozen()
    mp_fc.kernel()

    auxmol_jk = df_mod.addons.make_auxmol(mol, auxbasis=aux_jk)
    auxmol_ri = df_mod.addons.make_auxmol(mol, auxbasis=aux_ri)
    j2c_jk = auxmol_jk.intor("int2c2e")
    eri3c_jk = df_mod.incore.aux_e2(mol, auxmol_jk, intor="int3c2e", aosym="s1").transpose(2, 0, 1)
    j2c_ri = auxmol_ri.intor("int2c2e")
    eri3c_ri = df_mod.incore.aux_e2(mol, auxmol_ri, intor="int3c2e", aosym="s1").transpose(2, 0, 1)

    coords_bohr = mol.atom_coords(unit="Bohr")
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    system = MolecularSystem.from_positions(symbols, coords_bohr, unit="bohr")
    integrals = RIIntegrals.from_metric(
        mol.intor("int1e_ovlp"),
        mol.intor("int1e_kin"),
        mol.intor("int1e_nuc"),
        j2c_jk,
        eri3c_jk,
        nuclear_repulsion_energy=float(mol.energy_nuc()),
        n_electrons=int(mol.nelectron),
        metric_2c_mp2=j2c_ri,
        eri_3c_mp2=eri3c_ri,
    )
    return system, integrals, mf, mp_ae, mp_fc


def test_molecular_system_units_and_validation():
    coords_bohr = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], dtype=np.float64)
    sys_bohr = MolecularSystem.from_positions(["h", 1], coords_bohr, unit="bohr")
    np.testing.assert_array_equal(sys_bohr.positions_bohr, coords_bohr)
    assert sys_bohr.symbols == ("H", "H")
    assert sys_bohr.atomic_numbers == (1, 1)
    assert sys_bohr.n_atoms == 2
    assert sys_bohr.n_electrons == 2
    assert math.isclose(sys_bohr.nuclear_repulsion_energy, 1.0 / 1.4, rel_tol=0.0, abs_tol=1e-15)
    assert not sys_bohr.positions_bohr.flags.writeable
    with pytest.raises(ValueError):
        sys_bohr.positions_bohr[0, 0] = 1.0

    coords_ang = coords_bohr * BOHR_TO_ANGSTROM
    sys_ang = MolecularSystem.from_positions(["H", "H"], coords_ang, unit="angstrom")
    np.testing.assert_allclose(sys_ang.positions_bohr, coords_bohr, rtol=0.0, atol=1e-15)

    atoms = Atoms.from_sequences(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, -0.75, 0.5], [0.0, 0.75, 0.5]],
    )
    sys_atoms = MolecularSystem.from_atoms(atoms)
    assert sys_atoms.n_atoms == 3
    assert sys_atoms.n_electrons == 10
    assert sys_atoms.positions_bohr.dtype == np.float64

    with pytest.raises(ValueError, match="Coincident"):
        MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="matching lengths"):
        MolecularSystem(symbols=("H",), atomic_numbers=(1, 1), positions_bohr=[[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="unsupported element"):
        MolecularSystem.from_positions(["Zz"], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="atomic_number"):
        MolecularSystem.from_positions([0], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="atomic_number"):
        MolecularSystem.from_positions([True], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="n_electrons"):
        MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], charge=1)
    with pytest.raises(ValueError, match="parity"):
        MolecularSystem.from_positions(["H", "H"], coords_bohr, spin=1)
    with pytest.raises(ValueError, match="nonnegative"):
        MolecularSystem.from_positions(["H", "H"], coords_bohr, spin=-1)
    with pytest.raises(ValueError, match="charge"):
        MolecularSystem.from_positions(["H", "H"], coords_bohr, charge=False)
    with pytest.raises(ValueError, match="finite"):
        MolecularSystem.from_positions(["H"], [[np.nan, 0.0, 0.0]])
    with pytest.raises(ValueError, match="unit"):
        MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], unit="nm")
    with pytest.raises(ValueError, match="unit"):
        MolecularSystem.from_positions(["H"], [[0.0, 0.0, 0.0]], unit=123)  # type: ignore[arg-type]

    # Reject bare strings/bytes, string/object arrays, and bool/complex from_atoms.
    with pytest.raises(ValueError, match="bare string"):
        MolecularSystem.from_positions("OH", coords_bohr)
    with pytest.raises(ValueError, match="bare string"):
        MolecularSystem.from_positions(b"OH", coords_bohr)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bare string"):
        MolecularSystem(symbols="OH", atomic_numbers=(8, 1), positions_bohr=coords_bohr)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="numeric"):
        MolecularSystem.from_positions(["H"], [["0.0", "0.0", "0.0"]])  # type: ignore[list-item]
    bool_stub = SimpleNamespace(symbols=["H"], positions=np.array([[True, False, False]]))
    with pytest.raises(ValueError, match="numeric"):
        MolecularSystem.from_atoms(bool_stub)  # type: ignore[arg-type]
    cplx_stub = SimpleNamespace(symbols=["H"], positions=np.array([[1.0 + 2.0j, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="real-valued"):
        MolecularSystem.from_atoms(cplx_stub)  # type: ignore[arg-type]

    # Equality and overflow-safe nuclear repulsion.
    sys_bohr_2 = MolecularSystem.from_positions(["H", "H"], coords_bohr, unit="bohr")
    sys_bohr_3 = MolecularSystem.from_positions(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]],
        unit="bohr",
    )
    assert sys_bohr == sys_bohr_2
    assert sys_bohr != sys_bohr_3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="finite"):
            MolecularSystem.from_positions(
                ["H", "H"],
                [[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0]],
                unit="bohr",
            )
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    # Check chemcore Z=103 (Lr) and Z=104 (Rf) boundary in CPU CI.
    assert len(_CHEMCORE_ORBITALS) == 119
    assert _CHEMCORE_ORBITALS[103] == 34
    assert _CHEMCORE_ORBITALS[104] == 50


def test_build_ri_b_tensor_cholesky_fallback_and_validation():
    rng = np.random.default_rng(123)
    n_aux, n_ao = 6, 3
    a_mat = rng.standard_normal((n_aux, n_aux))
    metric = a_mat @ a_mat.T + 0.5 * np.eye(n_aux)
    raw = rng.standard_normal((n_aux, n_ao, n_ao))
    eri3c = 0.5 * (raw + raw.transpose(0, 2, 1))

    b_chol = build_ri_b_tensor(metric, eri3c)
    assert b_chol.shape == (n_aux, n_ao, n_ao)
    assert b_chol.flags.c_contiguous

    # Reconstruct (mu nu | lam sig) via B and compare to eri3c^T J^-1 eri3c.
    eri_2d = eri3c.reshape(n_aux, n_ao * n_ao)
    ref_4c = eri_2d.T @ scipy.linalg.solve(metric, eri_2d)
    got_4c = b_chol.reshape(n_aux, n_ao * n_ao).T @ b_chol.reshape(n_aux, n_ao * n_ao)
    np.testing.assert_allclose(got_4c, ref_4c, rtol=0.0, atol=1e-12)

    # Exact rank deficiency triggers eigh fallback and drops the null mode.
    q_mat, _ = scipy.linalg.qr(rng.standard_normal((n_aux, n_aux)))
    evals_sing = np.array([0.0, 0.2, 0.8, 1.5, 2.0, 3.0])
    metric_sing = q_mat @ np.diag(evals_sing) @ q_mat.T
    b_sing = build_ri_b_tensor(metric_sing, eri3c, lindep=1e-12)
    assert b_sing.shape == (n_aux - 1, n_ao, n_ao)
    ref_sing = (
        eri_2d.T
        @ (q_mat[:, 1:] @ np.diag(1.0 / evals_sing[1:]) @ q_mat[:, 1:].T)
        @ eri_2d
    )
    got_sing = b_sing.reshape(n_aux - 1, n_ao * n_ao).T @ b_sing.reshape(n_aux - 1, n_ao * n_ao)
    np.testing.assert_allclose(got_sing, ref_sing, rtol=0.0, atol=1e-12)

    # Near-singular positive metric triggers eigh conditioning guard.
    evals_near = np.array([1e-15, 0.2, 0.8, 1.5, 2.0, 3.0])
    metric_near = q_mat @ np.diag(evals_near) @ q_mat.T
    b_near = build_ri_b_tensor(metric_near, eri3c, lindep=1e-12)
    assert b_near.shape == (n_aux - 1, n_ao, n_ao)

    with pytest.raises(ValueError, match="lindep"):
        build_ri_b_tensor(1e-15 * np.eye(3), eri3c[:3], lindep=1e-12)
    with pytest.raises(ValueError, match="symmetric"):
        asym = metric.copy()
        asym[0, 1] += 1e-3
        build_ri_b_tensor(asym, eri3c)
    with pytest.raises(ValueError, match="both be provided"):
        RIIntegrals.from_metric(
            np.eye(n_ao),
            np.eye(n_ao),
            -np.eye(n_ao),
            metric,
            eri3c,
            nuclear_repulsion_energy=0.0,
            n_electrons=2,
            metric_2c_mp2=metric,
        )

    # Inverted-Cholesky counterexample: diag(L) > 1e-6 while lambda_min(J) ~ 2.22e-16 << 1e-12.
    l_ill = np.array([[1.0, 0.0], [100.0, 2e-6]], dtype=np.float64)
    j_ill = l_ill @ l_ill.T
    eri_ill = np.zeros((2, 2, 2), dtype=np.float64)
    eri_ill[0] = np.eye(2)
    eri_ill[1] = 100.0 * np.eye(2)
    b_ill = build_ri_b_tensor(j_ill, eri_ill, lindep=1e-12)
    assert b_ill.shape == (1, 2, 2)
    assert np.all(np.isfinite(b_ill))

    # Extreme tiny metric with lindep=0.0 must reject non-finite B cleanly.
    with pytest.raises(ValueError, match="non-finite"):
        build_ri_b_tensor(1e-310 * np.eye(2), 1e200 * np.ones((2, 2, 2)), lindep=0.0)

    # Overflow-safe symmetrization on 1e308 symmetric metric and mismatch check in from_metric.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b_huge = build_ri_b_tensor(
            np.array([[1e308, 0.0], [0.0, 1e308]], dtype=np.float64),
            np.ones((2, 2, 2), dtype=np.float64),
        )
    assert np.all(np.isfinite(b_huge))
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    with pytest.raises(ValueError, match="matching overlap"):
        RIIntegrals.from_metric(
            np.eye(n_ao + 1),
            np.eye(n_ao + 1),
            -np.eye(n_ao + 1),
            metric,
            eri3c,
            nuclear_repulsion_energy=0.0,
            n_electrons=2,
        )


def test_overlap_psd_freeze_symmetrization_and_diis_hardening():
    b_small = np.ones((2, 2, 2), dtype=np.float64)
    for bad_s in (-np.eye(2), np.zeros((2, 2)), np.array([[1.0, 2.0], [2.0, 1.0]])):
        with pytest.raises(ValueError, match="positive semidefinite"):
            RIIntegrals(bad_s, np.eye(2), -np.eye(2), b_small, 0.0, 2)

    # Even if a stub bypasses RIIntegrals, run_rhf must still reject indefinite overlap.
    bad_stub = SimpleNamespace(
        overlap=np.array([[1.0, 2.0], [2.0, 1.0]]),
        kinetic=np.eye(2),
        nuclear=-np.eye(2),
        b_tensor=b_small,
        b_tensor_mp2=None,
        nuclear_repulsion_energy=0.0,
        n_electrons=2,
        n_ao=2,
        n_aux=2,
    )
    with pytest.raises(ValueError, match="positive semidefinite"):
        run_rhf(bad_stub)  # type: ignore[arg-type]

    # Defensive copy, symmetrization, and read-only enforcement on RIIntegrals.
    _, base, _ = _load_h2o_fixture()
    s_asym = base.overlap.copy()
    k_asym = base.kinetic.copy()
    v_asym = base.nuclear.copy()
    b_asym = base.b_tensor.copy()
    s_asym[0, 1] += 8e-11
    k_asym[0, 1] += 8e-11
    v_asym[0, 1] -= 8e-11
    b_asym[0, 0, 1] += 8e-11
    int_asym = RIIntegrals(
        overlap=s_asym,
        kinetic=k_asym,
        nuclear=v_asym,
        b_tensor=b_asym,
        nuclear_repulsion_energy=base.nuclear_repulsion_energy,
        n_electrons=base.n_electrons,
        b_tensor_mp2=b_asym,
    )
    for arr in (
        int_asym.overlap,
        int_asym.kinetic,
        int_asym.nuclear,
        int_asym.b_tensor,
        int_asym.b_tensor_mp2,
    ):
        assert arr is not None
        assert not arr.flags.writeable
    assert np.array_equal(int_asym.overlap, int_asym.overlap.T)
    assert np.array_equal(int_asym.b_tensor, int_asym.b_tensor.transpose(0, 2, 1))
    assert int_asym.b_tensor_mp2 is not None
    assert np.array_equal(int_asym.b_tensor_mp2, int_asym.b_tensor_mp2.transpose(0, 2, 1))

    # Mutating caller arrays after construction cannot alter RIIntegrals.
    s_asym[:] = 999.0
    b_asym[:] = 999.0
    rhf_asym = run_rhf(int_asym, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
    assert rhf_asym.converged
    rhf_base = run_rhf(base, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
    assert abs(rhf_asym.total_energy - rhf_base.total_energy) <= 1e-9

    # Direct slightly asymmetric b_tensor passed to run_rimp2 is symmetrized without mutating input.
    b_direct = base.b_tensor.copy()
    b_direct[0, 0, 1] += 8e-11
    b_direct_before = b_direct.copy()
    mp2_direct = run_rimp2(rhf_base, b_tensor=b_direct)
    mp2_direct_t = run_rimp2(rhf_base, b_tensor=b_direct.transpose(0, 2, 1))
    assert np.array_equal(b_direct, b_direct_before)
    assert math.isclose(
        mp2_direct.correlation_energy,
        mp2_direct_t.correlation_energy,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    # run_rimp2 rejects integrals.n_electrons mismatch.
    wrong_elec = replace(base, n_electrons=8)
    with pytest.raises(ValueError, match="n_electrons"):
        run_rimp2(rhf_base, wrong_elec)

    # Distinct b_tensor_mp2 selection in CPU CI.
    b_mp2_scaled = 0.5 * base.b_tensor
    int_split = replace(base, b_tensor_mp2=b_mp2_scaled)
    mp2_base = run_rimp2(rhf_base, base)
    mp2_split = run_rimp2(rhf_base, int_split)
    assert math.isclose(
        mp2_split.correlation_energy,
        mp2_base.correlation_energy / 16.0,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    # Minimal He (n_virt == 0) returns zero correlation energy.
    int_he = RIIntegrals(
        overlap=np.array([[1.0]]),
        kinetic=np.array([[1.4]]),
        nuclear=np.array([[-3.4]]),
        b_tensor=np.array([[[1.0]]]),
        nuclear_repulsion_energy=0.0,
        n_electrons=2,
    )
    rhf_he = run_rhf(int_he)
    assert rhf_he.converged
    mp2_he = run_rimp2(rhf_he, int_he)
    assert mp2_he.n_virt == 0
    assert mp2_he.correlation_energy == 0.0

    # Linearly dependent AO mode is dropped cleanly by lindep_ao.
    s_dep = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0 + 1e-12]])
    k_dep = np.array([[1.0, 0.0, 1.0], [0.0, 1.5, 0.0], [1.0, 0.0, 1.0]])
    v_dep = np.array([[-2.5, 0.0, -2.5], [0.0, -1.2, 0.0], [-2.5, 0.0, -2.5]])
    b_dep = np.zeros((2, 3, 3), dtype=np.float64)
    b_dep[0, :, :] = np.array([[0.5, 0.1, 0.5], [0.1, 0.4, 0.1], [0.5, 0.1, 0.5]])
    b_dep[1, :, :] = np.array([[0.2, -0.1, 0.2], [-0.1, 0.3, -0.1], [0.2, -0.1, 0.2]])
    int_dep = RIIntegrals(s_dep, k_dep, v_dep, b_dep, 0.0, 2)
    rhf_dep = run_rhf(int_dep, config=RHFConfig(lindep_ao=1e-10))
    assert rhf_dep.converged
    assert rhf_dep.n_mo == 2

    # Non-converged max_iterations=1 skips redundant final DIIS cleanly.
    rhf_one = run_rhf(base, config=RHFConfig(max_iterations=1))
    assert rhf_one.iterations == 1
    assert not rhf_one.converged

    # PulayDIIS hardening: non-finite guard, symmetrization, duplicates, collinear blowup.
    diis = PulayDIIS(max_space=np.int64(6))
    f0 = np.array([[1.0, 0.2], [0.0, 2.0]])
    e0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    out0 = diis.update(f0, e0)
    assert out0.dtype == np.float64
    assert np.array_equal(out0, out0.T)

    # Non-finite input raises without poisoning history.
    with pytest.raises(ValueError, match="finite"):
        diis.update(np.array([[np.nan, 0.0], [0.0, 1.0]]), e0)
    with pytest.raises(ValueError, match="finite"):
        diis.update(f0, np.array([[np.inf, 0.0], [0.0, 0.0]]))

    # Interior duplicate error vector extrapolates cleanly across distinct vectors.
    f1 = np.array([[2.0, 0.0], [0.0, 3.0]])
    e1 = np.array([[0.0, 1.0], [0.0, 0.0]])
    f2 = np.array([[4.0, 0.0], [0.0, 5.0]])
    e2 = np.array([[0.0, 0.0], [0.0, 1.0]])
    diis.update(f1, e1)
    diis.update(f1, e1)
    out_dup = diis.update(f2, e2)
    assert np.all(np.isfinite(out_dup))
    assert np.array_equal(out_dup, out_dup.T)
    assert np.max(np.abs(out_dup)) < 10.0

    # Nearly collinear vectors that cause huge cancelling coefficients fall back safely.
    diis_col = PulayDIIS(max_space=4)
    diis_col.update(np.eye(2), np.array([1.0, 0.0]))
    out_col = diis_col.update(2.0 * np.eye(2), np.array([1.0 - 1e-8, 0.0]))
    assert np.all(np.isfinite(out_col))
    assert np.max(np.abs(out_col)) <= 5.0

    # max_space=1 always returns symmetrized float64 copy.
    diis_1 = PulayDIIS(max_space=1)
    out_1 = diis_1.update(np.array([[1.0, 0.4], [0.0, 2.0]], dtype=np.float32), e0)
    assert out_1.dtype == np.float64
    assert np.array_equal(out_1, out_1.T)


def test_analytical_minimal_basis_h2():
    # Symmetric orthonormal dimer model with exact analytical RHF and MP2 energies.
    s_val = 0.65
    h_diag = -1.1
    h_off = -0.9
    j_gg = 0.72
    j_uu = 0.68
    j_gu = 0.62
    k_gu = 0.14
    e_nuc = 0.714

    overlap = np.array([[1.0, s_val], [s_val, 1.0]], dtype=np.float64)
    kinetic = np.array([[0.75, 0.25], [0.25, 0.75]], dtype=np.float64)
    h_core = np.array([[h_diag, h_off], [h_off, h_diag]], dtype=np.float64)
    nuclear = h_core - kinetic

    # Construct orthogonal MO vectors u_g, u_u satisfying C^T S C = I.
    c_g = np.array([1.0, 1.0]) / math.sqrt(2.0 * (1.0 + s_val))
    c_u = np.array([1.0, -1.0]) / math.sqrt(2.0 * (1.0 - s_val))
    c_mo = np.column_stack([c_g, c_u])
    s_c = overlap @ c_mo

    # Choose 3 auxiliary slices matching exact MO ERIs: (gg|gg), (uu|uu), (gg|uu), (gu|gu).
    # Slice 0 yields (gg|gg)=a^2, (uu|uu)=b^2, (gg|uu)=ab (requires ab <= sqrt(j_gg*j_uu)).
    a = math.sqrt(j_gg)
    b = j_gu / a
    c = math.sqrt(j_uu - b * b)
    m0 = np.diag([a, b])
    m1 = np.diag([0.0, c])
    m2 = np.array([[0.0, math.sqrt(k_gu)], [math.sqrt(k_gu), 0.0]])
    b_tensor = np.stack([s_c @ mat @ s_c.T for mat in (m0, m1, m2)], axis=0)

    integrals = RIIntegrals(
        overlap=overlap,
        kinetic=kinetic,
        nuclear=nuclear,
        b_tensor=b_tensor,
        nuclear_repulsion_energy=e_nuc,
        n_electrons=2,
    )
    rhf = run_rhf(integrals, config=RHFConfig(energy_tol=1e-14, density_tol=1e-13, grad_tol=1e-13))
    assert rhf.converged

    h_gg = float(c_g @ h_core @ c_g)
    h_uu = float(c_u @ h_core @ c_u)
    expected_e_rhf = 2.0 * h_gg + j_gg + e_nuc
    expected_eps_g = h_gg + j_gg
    expected_eps_u = h_uu + 2.0 * j_gu - k_gu
    expected_e_os = (k_gu**2) / (2.0 * (expected_eps_g - expected_eps_u))

    assert math.isclose(rhf.total_energy, expected_e_rhf, rel_tol=0.0, abs_tol=1e-14)
    np.testing.assert_allclose(
        rhf.orbital_energies,
        [expected_eps_g, expected_eps_u],
        rtol=0.0,
        atol=1e-14,
    )

    mp2 = run_rimp2(rhf, integrals)
    assert math.isclose(mp2.opposite_spin_energy, expected_e_os, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(mp2.same_spin_energy, 0.0, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(mp2.correlation_energy, expected_e_os, rel_tol=0.0, abs_tol=1e-14)
    assert math.isclose(
        mp2.total_energy,
        expected_e_rhf + expected_e_os,
        rel_tol=0.0,
        abs_tol=1e-14,
    )


def test_h2o_fixture_parity_invariants_and_validation():
    system, integrals, refs = _load_h2o_fixture()
    assert math.isclose(system.nuclear_repulsion_energy, refs["e_nuc"], rel_tol=0.0, abs_tol=1e-12)

    cfg = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(integrals, config=cfg)
    assert rhf.converged
    assert abs(rhf.total_energy - refs["e_rhf"]) <= 1e-10

    # Physical invariants: electron count, idempotency, independent Fock stationarity.
    overlap = integrals.overlap
    proj = 0.5 * rhf.density_matrix
    assert rhf.max_diis_error <= cfg.grad_tol
    assert math.isclose(
        float(np.trace(rhf.density_matrix @ overlap)),
        float(integrals.n_electrons),
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    np.testing.assert_allclose(proj @ overlap @ proj, proj, rtol=0.0, atol=1e-12)
    h_core = integrals.kinetic + integrals.nuclear
    b_t = integrals.b_tensor
    j_indep = np.einsum("pij,ij,pkl->kl", b_t, rhf.density_matrix, b_t)
    k_indep = 0.5 * np.einsum("pik,kl,plj->ij", b_t, rhf.density_matrix, b_t)
    f_indep = h_core + j_indep - k_indep
    np.testing.assert_allclose(f_indep, rhf.fock_matrix, rtol=0.0, atol=1e-9)
    comm = (
        f_indep @ rhf.density_matrix @ overlap
        - overlap @ rhf.density_matrix @ f_indep
    )
    np.testing.assert_allclose(comm, 0.0, rtol=0.0, atol=1e-9)

    mp2_ae = run_rimp2(rhf, integrals)
    assert abs(mp2_ae.correlation_energy - refs["e_mp2_corr"]) <= 1e-10
    assert abs(mp2_ae.opposite_spin_energy - refs["e_mp2_os"]) <= 1e-10
    assert abs(mp2_ae.same_spin_energy - refs["e_mp2_ss"]) <= 1e-10
    assert math.isclose(
        mp2_ae.opposite_spin_energy + mp2_ae.same_spin_energy,
        mp2_ae.correlation_energy,
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # Frozen-core parity via both frozen_core=True and explicit n_frozen=1.
    mp2_fc = run_rimp2(rhf, integrals, system=system, config=RIMP2Config(frozen_core=True))
    mp2_nf = run_rimp2(rhf, integrals, config=RIMP2Config(n_frozen=1))
    assert mp2_fc.n_frozen == int(refs["n_frozen_fc"]) == 1
    assert abs(mp2_fc.correlation_energy - refs["e_mp2_fc_corr"]) <= 1e-10
    assert abs(mp2_fc.opposite_spin_energy - refs["e_mp2_fc_os"]) <= 1e-10
    assert abs(mp2_fc.same_spin_energy - refs["e_mp2_fc_ss"]) <= 1e-10
    assert math.isclose(mp2_fc.correlation_energy, mp2_nf.correlation_energy, abs_tol=1e-15)

    # Block-size invariance.
    for block_size in (1, 2, 3, 5, None):
        mp2_b = run_rimp2(rhf, integrals, config=RIMP2Config(block_size=block_size))
        assert math.isclose(mp2_b.correlation_energy, mp2_ae.correlation_energy, abs_tol=1e-14)
        assert math.isclose(mp2_b.same_spin_energy, mp2_ae.same_spin_energy, abs_tol=1e-14)

    # Orthogonal AO basis rotation invariance.
    rng = np.random.default_rng(7)
    u_ao, _ = scipy.linalg.qr(rng.standard_normal((integrals.n_ao, integrals.n_ao)))
    b_rot = np.einsum("ai,pij,bj->pab", u_ao, integrals.b_tensor, u_ao)
    int_rot = RIIntegrals(
        overlap=u_ao @ integrals.overlap @ u_ao.T,
        kinetic=u_ao @ integrals.kinetic @ u_ao.T,
        nuclear=u_ao @ integrals.nuclear @ u_ao.T,
        b_tensor=b_rot,
        nuclear_repulsion_energy=integrals.nuclear_repulsion_energy,
        n_electrons=integrals.n_electrons,
    )
    rhf_rot = run_rhf(int_rot, config=cfg)
    mp2_rot = run_rimp2(rhf_rot, int_rot)
    assert abs(rhf_rot.total_energy - rhf.total_energy) <= 1e-10
    assert abs(mp2_rot.correlation_energy - mp2_ae.correlation_energy) <= 1e-10

    # Auxiliary orthogonal gauge invariance Q @ B and MO sign-flip invariance.
    q_aux, _ = scipy.linalg.qr(rng.standard_normal((integrals.n_aux, integrals.n_aux)))
    b_gauge = np.einsum("pq,qij->pij", q_aux, integrals.b_tensor)
    signs = np.where(rng.random(rhf.n_mo) < 0.5, -1.0, 1.0)
    rhf_flip = replace(rhf, mo_coefficients=rhf.mo_coefficients * signs[None, :])
    mp2_gauge = run_rimp2(rhf_flip, b_tensor=b_gauge)
    assert abs(mp2_gauge.correlation_energy - mp2_ae.correlation_energy) <= 1e-13

    # Custom initial_density restarts: converged idempotent and perturbed non-idempotent.
    rhf_restart = run_rhf(integrals, config=cfg, initial_density=rhf.density_matrix)
    assert rhf_restart.converged
    assert rhf_restart.iterations == 1
    assert abs(rhf_restart.total_energy - rhf.total_energy) <= 1e-12
    perturbed_d = 0.8 * rhf.density_matrix + 0.05 * np.eye(integrals.n_ao)
    rhf_sad = run_rhf(integrals, config=cfg, initial_density=perturbed_d)
    assert rhf_sad.converged
    assert abs(rhf_sad.total_energy - rhf.total_energy) <= 1e-10

    # Validation checks.
    odd_int = replace(integrals, n_electrons=9)
    with pytest.raises(ValueError, match="even"):
        run_rhf(odd_int)
    with pytest.raises(ValueError, match="cannot be combined"):
        RIMP2Config(frozen_core=True, n_frozen=1)
    with pytest.raises(ValueError, match="system"):
        run_rimp2(rhf, integrals, config=RIMP2Config(frozen_core=True))
    bad_eps = rhf.orbital_energies.copy()
    bad_eps[rhf.n_occ] = bad_eps[rhf.n_occ - 1]
    with pytest.raises(ValueError, match="denominator"):
        run_rimp2(replace(rhf, orbital_energies=bad_eps), integrals)
    mp2_all_frozen = run_rimp2(rhf, integrals, config=RIMP2Config(n_frozen=rhf.n_occ))
    assert mp2_all_frozen.correlation_energy == 0.0
    assert mp2_all_frozen.n_occ_active == 0


def test_mp2_refuses_every_reference_that_is_not_a_converged_rhf_state(monkeypatch):
    """Water once gave a finite MP2 energy from an unconverged RHF and from a PBE state."""

    water = MolecularSystem.from_positions(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.0], [0.0, 0.758, 0.586], [0.0, -0.758, 0.586]],
        unit="angstrom",
    )
    basis = load_basis(water, "sto-3g")
    integrals = build_ri_integrals(water, basis)
    rhf = run_rhf(integrals)
    explicit = run_rimp2(rhf, b_tensor=integrals.b_tensor)
    assert run_rimp2(rhf, integrals).total_energy == pytest.approx(-74.998670869, abs=1e-7)
    assert explicit.total_energy == pytest.approx(-74.998670869, abs=1e-7)
    one_step = run_rhf(integrals, config=RHFConfig(max_iterations=1))
    grid = build_molecular_grid(water, level="coarse", n_radial=20, angular_degree=11)
    pbe = run_rks(integrals, basis, grid, functional="pbe", config=RKSConfig(backend="cpu"))
    assert pbe.converged and not one_step.converged

    def reached(*args, **kwargs):
        pytest.fail("the reference must be checked before any other work")

    for name in ("ensure_ozaki_available", "ensure_metal_fp32_available", "_resolve_b_tensor"):
        monkeypatch.setattr(mp2_module, name, reached)
    routes = [
        {"integrals": integrals},
        {"b_tensor": integrals.b_tensor},
        {"integrals": integrals, "config": RIMP2Config(n_frozen=rhf.n_occ)},
        {"integrals": integrals, "config": RIMP2Config(backend="ozaki")},
        {"integrals": integrals, "config": RIMP2Config(backend="mlx_fp32")},
        {"integrals": integrals, "profile": {}},
    ]
    for reference, message in (
        (one_step, "requires a converged RHFResult"),
        (pbe, "must be an RHFResult instance, got RKSResult"),
        (replace(rhf, total_energy=float("nan")), "total_energy must be finite"),
    ):
        for route in routes:
            with pytest.raises(ValueError, match=message):
                mp2_module._run_rimp2_impl(reference, **route)


def test_ozaki_row_rounding_and_hardware_guard(monkeypatch):
    rng = np.random.default_rng(99)
    for max_width in (10, 52, 53, 56, 63):
        mat = rng.standard_normal((8, 64)) * (10.0 ** rng.uniform(-14, 0, size=(8, 64)))
        mat[0, :] = 0.0
        mat[1, :] = np.array([1.0, 1e-10, -1e-16] + [0.0] * 61)
        mat[2, :] = np.array([np.nextafter(2.0, 0.0), 1e-10] + [0.0] * 62)
        mat[3, :] = np.array([1e-310, 1e-320] + [0.0] * 62)
        rounded = round_rows_for_ozaki(mat, max_width=np.int64(max_width))
        assert Panel.inspect(rounded).width <= max_width
        assert np.all(np.isfinite(rounded))
        assert not np.any(rounded[0])

    # max_width=53 uses w=52 so dominant-binade values remain exact to all 53 bits.
    dom = np.array([[np.nextafter(2.0, 0.0), 1.0 + 2.0**-52, 1.5]], dtype=np.float64)
    dom_rounded = round_rows_for_ozaki(dom, max_width=53)
    np.testing.assert_array_equal(dom_rounded, dom)
    assert Panel.inspect(dom_rounded).width <= 53

    # DBL_MAX carry-up with w < 52 stays finite and emits zero RuntimeWarnings.
    dbl_max = np.finfo(np.float64).max
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r_huge = round_rows_for_ozaki(np.array([[dbl_max, dbl_max * 0.5]]), max_width=20)
    assert np.all(np.isfinite(r_huge))
    assert Panel.inspect(r_huge).width <= 20
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)

    # Prove unrounded [1.0, 1e-10] exceeds Ozaki CRT capacity.
    unrounded = np.array([[1.0, 1e-10] + [0.0] * 254], dtype=np.float64)
    panel = Panel.inspect(unrounded)
    assert choose_prefix(panel.width, panel.width, 256) is None
    bound = squared_norm_bound(
        unrounded,
        np.array(panel.exponents, dtype=np.int32),
        np.array([panel.width], dtype=np.int32),
    )
    assert 4 * bound * bound >= math.prod(MODULI) ** 2

    # qc_gemm CPU path with op_a="T", op_b="N", and pre_rounded=True.
    a_t = rng.standard_normal((12, 8))
    b_n = rng.standard_normal((12, 5))
    prod_tn, info_tn = qc_gemm(a_t, b_n, op_a="T", op_b="N", backend="cpu", pre_rounded=True)
    assert info_tn.route == "blas"
    np.testing.assert_allclose(prod_tn, a_t.T @ b_n, rtol=0.0, atol=1e-13)

    # Hardware-unavailable guard raises RuntimeError before small-product fallback.
    fake_host = Hardware("darwin", True, True, 27, 9, 32 << 30)
    monkeypatch.setattr(ozaki_metal, "hardware", lambda: fake_host)
    with pytest.raises(RuntimeError, match="Apple10"):
        qc_gemm(np.eye(2), np.eye(2), backend="ozaki")

    _, integrals, _ = _load_h2o_fixture()
    with pytest.raises(RuntimeError, match="Apple10"):
        run_rhf(integrals, config=RHFConfig(backend="ozaki"))

    rhf = run_rhf(integrals)
    with pytest.raises(RuntimeError, match="Apple10"):
        run_rimp2(rhf, integrals, config=RIMP2Config(backend="ozaki"))

    # mlx_fp32 backend raises RuntimeError immediately when Metal is unavailable.
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Metal GPU"):
        run_rimp2(rhf, integrals, config=RIMP2Config(backend="mlx_fp32"))

    # numpy.integer accepted cleanly in configs.
    cfg_np = RHFConfig(
        max_iterations=np.int64(20),
        diis_space=np.int64(4),
        ozaki_min_dim=np.int64(128),
    )
    assert cfg_np.max_iterations == 20 and cfg_np.diis_space == 4
    mp2_cfg_np = RIMP2Config(n_frozen=np.int64(1), block_size=np.int64(2))
    assert mp2_cfg_np.n_frozen == 1 and mp2_cfg_np.block_size == 2

    assert max_width_for_ozaki(2432, target_prefix=18) == 63
    assert max_width_for_ozaki(2432, target_prefix=16) == 56
    assert max_width_for_ozaki(131_072, target_prefix=16) == 53


@pytest.mark.reference
@pytest.mark.parametrize("name", ["H2", "H2O", "NH3", "CH4", "C2H5OH"])
def test_pyscf_reference_parity_molecules(name):
    system, integrals, mf, mp_ae, mp_fc = _run_pyscf_and_build_inputs(_REF_MOLECULES[name])
    cfg = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(integrals, config=cfg)
    assert rhf.converged
    assert abs(rhf.total_energy - float(mf.e_tot)) <= 1e-10

    mp2 = run_rimp2(rhf, integrals)
    assert abs(mp2.opposite_spin_energy - float(mp_ae.e_corr_os)) <= 1e-10
    assert abs(mp2.same_spin_energy - float(mp_ae.e_corr_ss)) <= 1e-10
    assert abs(mp2.correlation_energy - float(mp_ae.e_corr)) <= 1e-10
    assert abs(mp2.total_energy - float(mp_ae.e_tot)) <= 1e-10

    if name == "H2O":
        rhf_default = run_rhf(integrals)
        assert rhf_default.converged
        assert abs(rhf_default.total_energy - float(mf.e_tot)) <= 1e-10

    if name in {"H2O", "C2H5OH"}:
        mp2_fc = run_rimp2(rhf, integrals, system=system, config=RIMP2Config(frozen_core=True))
        assert mp2_fc.n_frozen == int(mp_fc.frozen)
        assert abs(mp2_fc.opposite_spin_energy - float(mp_fc.e_corr_os)) <= 1e-10
        assert abs(mp2_fc.same_spin_energy - float(mp_fc.e_corr_ss)) <= 1e-10
        assert abs(mp2_fc.correlation_energy - float(mp_fc.e_corr)) <= 1e-10


@pytest.mark.reference
def test_chemcore_table_matches_pyscf():
    _, _, _, _, elements_mod = _load_pyscf_modules()
    assert list(_CHEMCORE_ORBITALS[1:119]) == list(elements_mod.chemcore_atm[1:119])


@pytest.mark.slow
@pytest.mark.reference
def test_pyscf_reference_parity_alanine_dipeptide():
    system, integrals, mf, mp_ae, mp_fc = _run_pyscf_and_build_inputs(_ALA2_ANGSTROM)
    cfg = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10)
    rhf = run_rhf(integrals, config=cfg)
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
def test_ozaki_private_panels_preserve_caller_ownership(ozaki_gpu, monkeypatch):
    monkeypatch.setattr(ozaki_metal, "_MIN_SHARED_INPUT_BYTES", 0)
    scan = ozaki_metal._scan
    borrowed = []

    def capture(values, column):
        scanned = scan(values, column)
        # A private allocation may still require a copy on this Metal device.
        borrowed.append(np.shares_memory(values, np.asarray(scanned[0])))
        return scanned

    monkeypatch.setattr(ozaki_metal, "_scan", capture)
    a = np.arange(64 * 64, dtype=np.float64).reshape(64, 64)
    original = a.copy()
    options = dict(op_b="T", backend="ozaki", allow_cpu_fallback_for_small=False)
    rounded, private = qc_gemm(a, a, **options)
    supplied, caller = qc_gemm(a, a, pre_rounded=True, **options)
    assert private.route == caller.route == "gpu"
    assert len(borrowed) == 2 and not borrowed[1]
    assert caller.copy_bytes - private.copy_bytes == (a.nbytes if borrowed[0] else 0)
    np.testing.assert_array_equal(rounded, supplied, strict=True)

    block = _mp2_metal._pack_ozaki_block(a, padded_m=64, depth=64, planes=16)
    assert len(borrowed) == 3
    assert block.upload_bytes == 12 * len(a) + (0 if borrowed[2] else a.nbytes)
    assert a.flags.writeable
    np.testing.assert_array_equal(a, original)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("target_prefix", [16, 18])
def test_ozaki_h2o_frozen_energies(ozaki_gpu, target_prefix):
    """Feed Ozaki RHF orbitals into MP2 and check both against the frozen PySCF run."""
    _, integrals, refs = _load_h2o_fixture()
    # Force the Ozaki route on this tiny molecule. An empty dispatch log must fail.
    options = dict(
        backend="ozaki", ozaki_target_prefix=target_prefix, ozaki_min_dim=0, ozaki_min_ops=0
    )
    config = RHFConfig(energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, **options)
    rhf = run_rhf(integrals, config=config)
    assert rhf.gemm_info and all(info.route == "gpu" for info in rhf.gemm_info)
    assert rhf.converged and rhf.max_diis_error <= config.grad_tol
    assert abs(rhf.total_energy - refs["e_rhf"]) <= 1e-10

    mp2 = run_rimp2(rhf, integrals, config=RIMP2Config(**options))
    assert mp2.gemm_info and all(info.route == "gpu" for info in mp2.gemm_info)
    assert abs(mp2.correlation_energy - refs["e_mp2_corr"]) <= 1e-10
    assert abs(mp2.opposite_spin_energy - refs["e_mp2_os"]) <= 1e-10
    assert abs(mp2.same_spin_energy - refs["e_mp2_ss"]) <= 1e-10


@pytest.mark.gpu
@pytest.mark.parametrize("target_prefix", [18, 16])
def test_ozaki_gpu_parity_h2o_with_screened_tails(ozaki_gpu, target_prefix):
    _, integrals, _ = _load_h2o_fixture()
    # Inject tiny 1e-16 tails mimicking integral screening to stress CRT rounding.
    rng = np.random.default_rng(2026)
    tails = 1e-16 * rng.standard_normal(integrals.b_tensor.shape)
    tails = 0.5 * (tails + tails.transpose(0, 2, 1))
    integrals_tail = replace(integrals, b_tensor=integrals.b_tensor + tails)

    caller_cache = ozaki_gpu.set_cache_limit(333_000_000)
    try:
        rhf_cpu = run_rhf(integrals_tail, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
        rhf_oz = run_rhf(
            integrals_tail,
            config=RHFConfig(
                energy_tol=1e-12,
                grad_tol=1e-10,
                backend="ozaki",
                ozaki_target_prefix=target_prefix,
                ozaki_min_dim=0,
                ozaki_min_ops=0,
            ),
        )
        assert rhf_oz.converged
        assert all(info.route == "gpu" for info in rhf_oz.gemm_info)
        assert abs(rhf_oz.total_energy - rhf_cpu.total_energy) <= 1e-10

        mp2_cpu = run_rimp2(rhf_cpu, integrals_tail)
        for block_size in (1, 2, 3, None):
            mp2_oz = run_rimp2(
                rhf_cpu,
                integrals_tail,
                config=RIMP2Config(
                    block_size=block_size,
                    backend="ozaki",
                    ozaki_target_prefix=target_prefix,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert all(info.route == "gpu" for info in mp2_oz.gemm_info)
            assert abs(mp2_oz.opposite_spin_energy - mp2_cpu.opposite_spin_energy) <= 1e-12
            assert abs(mp2_oz.same_spin_energy - mp2_cpu.same_spin_energy) <= 1e-12
            assert abs(mp2_oz.correlation_energy - mp2_cpu.correlation_energy) <= 1e-12

        # Confirm allocator restored caller cache limit on normal exit.
        restored = ozaki_gpu.set_cache_limit(333_000_000)
        assert restored == 333_000_000
    finally:
        ozaki_gpu.set_cache_limit(caller_cache)


@pytest.mark.gpu
def test_ozaki_and_mlx_fp32_gpu_edge_shapes_multistripe_and_multislab(ozaki_gpu, monkeypatch):
    rng = np.random.default_rng(77)

    # Edge cases: n_virt=1, n_occ_active=1, odd n_aux (7, 65), tail blocks, n_virt > 16.
    for n_occ, n_virt, n_aux, bs in (
        (1, 1, 7, 1),
        (3, 1, 32, 2),
        (1, 19, 65, 1),
        (9, 45, 256, 4),
    ):
        n_ao = n_occ + n_virt
        c_mo = np.eye(n_ao, dtype=np.float64)
        eps = np.concatenate([np.linspace(-2.2, -0.5, n_occ), np.linspace(0.35, 3.2, n_virt)])
        b_raw = 0.04 * rng.standard_normal((n_aux, n_ao, n_ao))
        b_raw = 0.5 * b_raw + 0.5 * b_raw.transpose(0, 2, 1)
        rhf_syn = RHFResult(
            converged=True,
            iterations=1,
            total_energy=-50.0,
            electronic_energy=-50.0,
            nuclear_repulsion_energy=0.0,
            orbital_energies=eps,
            mo_coefficients=c_mo,
            density_matrix=np.zeros((n_ao, n_ao), dtype=np.float64),
            overlap_matrix=np.eye(n_ao, dtype=np.float64),
            fock_matrix=np.zeros((n_ao, n_ao), dtype=np.float64),
            n_occ=n_occ,
            n_mo=n_ao,
            backend_used="cpu",
            gemm_info=(),
            max_diis_error=0.0,
        )
        r_cpu = run_rimp2(rhf_syn, b_tensor=b_raw, config=RIMP2Config(block_size=bs))
        for prefix in (18, 16):
            r_oz = run_rimp2(
                rhf_syn,
                b_tensor=b_raw,
                config=RIMP2Config(
                    backend="ozaki",
                    block_size=bs,
                    ozaki_target_prefix=prefix,
                    ozaki_min_dim=0,
                    ozaki_min_ops=0,
                ),
            )
            assert all(info.route == "gpu" for info in r_oz.gemm_info)
            assert abs(r_oz.opposite_spin_energy - r_cpu.opposite_spin_energy) <= 1e-10
            assert abs(r_oz.same_spin_energy - r_cpu.same_spin_energy) <= 1e-10
            assert abs(r_oz.correlation_energy - r_cpu.correlation_energy) <= 1e-10

        r_fp32 = run_rimp2(
            rhf_syn,
            b_tensor=b_raw,
            config=RIMP2Config(backend="mlx_fp32", block_size=bs),
        )
        assert all(info.route == "gpu_fp32" for info in r_fp32.gemm_info)
        assert abs(r_fp32.opposite_spin_energy - r_cpu.opposite_spin_energy) <= 1e-5
        assert abs(r_fp32.same_spin_energy - r_cpu.same_spin_energy) <= 1e-5
        assert abs(r_fp32.correlation_energy - r_cpu.correlation_energy) <= 1e-5

    # Verify the not-use_mpp fallback routes through exact matmul_fp32 without TF32 drift.
    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(_mp2_metal, "_supports_mpp_fp32", lambda: False)
        r_fp32_fb = run_rimp2(
            rhf_syn,
            b_tensor=b_raw,
            config=RIMP2Config(backend="mlx_fp32", block_size=bs),
        )
    assert all(info.route == "gpu_fp32" for info in r_fp32_fb.gemm_info)
    assert abs(r_fp32_fb.opposite_spin_energy - r_cpu.opposite_spin_energy) <= 1e-5
    assert abs(r_fp32_fb.same_spin_energy - r_cpu.same_spin_energy) <= 1e-5
    assert abs(r_fp32_fb.correlation_energy - r_cpu.correlation_energy) <= 1e-5

    # Genuine multi-stripe execution for both Route A and Route B.
    b_iap = np.ascontiguousarray(b_raw[:, :n_occ, n_occ:].transpose(1, 2, 0))
    b_iap_r = b_iap.copy()
    mw = max_width_for_ozaki(n_aux, target_prefix=16)
    b_iap_r.reshape(-1, n_aux)[:] = round_rows_for_ozaki(
        b_iap_r.reshape(-1, n_aux),
        max_width=mw,
    )
    host = ensure_ozaki_available()
    with bounded_qc_allocator():
        eo_ms, es_ms, infos_ms = run_rimp2_ozaki_metal(
            b_iap_r,
            eps[:n_occ],
            eps[n_occ:],
            block_size=2,
            target_prefix=16,
            workspace=512 << 20,
            min_dim=0,
            min_ops=0,
            host=host,
            _pack_cap_bytes=1,
        )
        eo_fp_ms, es_fp_ms, infos_fp_ms = run_rimp2_mlx_fp32(
            b_iap,
            eps[:n_occ],
            eps[n_occ:],
            block_size=2,
            working_set_bytes=1 << 30,
            _cap_bytes=1,
        )
    assert len(infos_ms) == len(infos_fp_ms) == 15
    assert abs(eo_ms - r_cpu.opposite_spin_energy) <= 1e-12
    assert abs(es_ms - r_cpu.same_spin_energy) <= 1e-12
    assert abs(eo_fp_ms - r_cpu.opposite_spin_energy) <= 1e-5
    assert abs(es_fp_ms - r_cpu.same_spin_energy) <= 1e-5

    # This long Gaussian product exceeds the prefix-16 rounding error bound.
    k_multi = SLAB_K + 16
    a_ms = rng.standard_normal((4, k_multi))
    b_ms = rng.standard_normal((4, k_multi))
    guarded, guard = qc_gemm(
        a_ms, b_ms, op_b="T", backend="ozaki", target_prefix=16, min_dim=0, min_ops=0
    )
    assert guard.route == "blas" and "dynamic range" in guard.reason
    np.testing.assert_allclose(guarded, a_ms @ b_ms.T, rtol=0.0, atol=1e-10)

    # Keep the same shape and nonzero tail on a binary grid that needs no rounding.
    a_ms = np.ldexp(np.rint(np.ldexp(a_ms, 20)), -20)
    b_ms = np.ldexp(np.rint(np.ldexp(b_ms, 20)), -20)
    assert np.any(a_ms[:, SLAB_K:] @ b_ms[:, SLAB_K:].T)
    prod_ms, info_ms = qc_gemm(
        a_ms,
        b_ms,
        op_b="T",
        backend="ozaki",
        target_prefix=16,
        min_dim=0,
        min_ops=0,
    )
    assert info_ms.route == "gpu"
    assert info_ms.slabs == 2
    np.testing.assert_allclose(prod_ms, a_ms @ b_ms.T, rtol=0.0, atol=1e-10)

    # Verify mlx_fp32 works cleanly from CPU default stream and restores cache limit.
    _, integrals_h2o, _ = _load_h2o_fixture()
    rhf_h2o = run_rhf(integrals_h2o, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
    mp2_h2o_cpu = run_rimp2(rhf_h2o, integrals_h2o)
    saved = ozaki_gpu.set_cache_limit(345_000_000)
    try:
        with ozaki_gpu.stream(ozaki_gpu.cpu):
            assert ozaki_gpu.default_device() == ozaki_gpu.cpu
            mp2_h2o_fp32 = run_rimp2(
                rhf_h2o,
                integrals_h2o,
                config=RIMP2Config(backend="mlx_fp32", block_size=2),
            )
            assert all(info.route == "gpu_fp32" for info in mp2_h2o_fp32.gemm_info)
            assert abs(mp2_h2o_fp32.correlation_energy - mp2_h2o_cpu.correlation_energy) <= 1e-5
            assert ozaki_gpu.default_device() == ozaki_gpu.cpu
        assert ozaki_gpu.set_cache_limit(345_000_000) == 345_000_000
    finally:
        ozaki_gpu.set_cache_limit(saved)


@pytest.mark.gpu
def test_ozaki_gpu_medium_parity_shared_transpose_and_allocator_restore(ozaki_gpu):
    rng = np.random.default_rng(515)
    n_ao, n_aux, n_occ = 64, 256, 13
    s_raw = rng.standard_normal((n_ao, n_ao))
    overlap = np.eye(n_ao) + 0.01 * (s_raw @ s_raw.T) / n_ao
    h_raw = rng.standard_normal((n_ao, n_ao))
    h_core = np.diag(np.linspace(-18.0, 12.0, n_ao)) + 0.03 * (h_raw + h_raw.T)
    kinetic = 0.5 * np.eye(n_ao)
    nuclear = h_core - kinetic
    b_raw = 0.015 * rng.standard_normal((n_aux, n_ao, n_ao))
    b_raw = 0.5 * (b_raw + b_raw.transpose(0, 2, 1))
    b_raw += 1e-16 * (rng.standard_normal((n_aux, n_ao, n_ao)))
    b_raw = 0.5 * (b_raw + b_raw.transpose(0, 2, 1))

    integrals = RIIntegrals(
        overlap=overlap,
        kinetic=kinetic,
        nuclear=nuclear,
        b_tensor=b_raw,
        nuclear_repulsion_energy=12.5,
        n_electrons=2 * n_occ,
    )
    rhf_cpu = run_rhf(integrals, config=RHFConfig(energy_tol=1e-12, grad_tol=1e-10))
    assert rhf_cpu.converged
    rhf_oz = run_rhf(
        integrals,
        config=RHFConfig(
            energy_tol=1e-12,
            grad_tol=1e-10,
            backend="ozaki",
            ozaki_target_prefix=18,
            ozaki_min_dim=0,
            ozaki_min_ops=0,
        ),
    )
    assert rhf_oz.converged
    assert abs(rhf_oz.total_energy - rhf_cpu.total_energy) <= 1e-10

    mp2_cpu = run_rimp2(rhf_cpu, integrals)
    mp2_oz = run_rimp2(
        rhf_cpu,
        integrals,
        config=RIMP2Config(
            backend="ozaki",
            ozaki_target_prefix=18,
            ozaki_min_dim=0,
            ozaki_min_ops=0,
        ),
    )
    assert abs(mp2_oz.correlation_energy - mp2_cpu.correlation_energy) <= 1e-10

    mp2_fp32 = run_rimp2(rhf_cpu, integrals, config=RIMP2Config(backend="mlx_fp32"))
    assert all(info.route == "gpu_fp32" for info in mp2_fp32.gemm_info)
    assert abs(mp2_fp32.correlation_energy - mp2_cpu.correlation_energy) <= 1e-5

    # Verify shared_transpose cuts upload copy bytes vs distinct operand copy.
    mat = rng.standard_normal((256, 256))
    _, info_shared = qc_gemm(mat, mat, op_b="T", backend="ozaki", min_dim=0, min_ops=0)
    _, info_distinct = qc_gemm(mat, mat.copy(), op_b="T", backend="ozaki", min_dim=0, min_ops=0)
    assert info_shared.route == info_distinct.route == "gpu"
    assert info_shared.copy_bytes < info_distinct.copy_bytes

    # Verify backend="ozaki" works seamlessly while caller default stream is CPU.
    with ozaki_gpu.stream(ozaki_gpu.cpu):
        assert ozaki_gpu.default_device() == ozaki_gpu.cpu
        prod_cpu_stream, info_cpu_stream = qc_gemm(
            mat,
            mat,
            op_b="T",
            backend="ozaki",
            min_dim=0,
            min_ops=0,
        )
        assert info_cpu_stream.route == "gpu"
        np.testing.assert_allclose(prod_cpu_stream, mat @ mat.T, rtol=0.0, atol=1e-11)
        rhf_cpu_stream = run_rhf(
            integrals,
            config=RHFConfig(
                energy_tol=1e-12,
                grad_tol=1e-10,
                backend="ozaki",
                ozaki_target_prefix=18,
                ozaki_min_dim=0,
                ozaki_min_ops=0,
            ),
        )
        assert rhf_cpu_stream.converged
        assert abs(rhf_cpu_stream.total_energy - rhf_cpu.total_energy) <= 1e-10
        assert ozaki_gpu.default_device() == ozaki_gpu.cpu

    # Verify bounded_qc_allocator restores cache limit even after exception.
    saved = ozaki_gpu.set_cache_limit(444_000_000)
    try:
        with pytest.raises(RuntimeError, match="boom"), bounded_qc_allocator():
            raise RuntimeError("boom")
        assert ozaki_gpu.set_cache_limit(444_000_000) == 444_000_000
        active_plus_cache = ozaki_gpu.get_active_memory() + ozaki_gpu.get_cache_memory()
        assert active_plus_cache < 2_500_000_000
    finally:
        ozaki_gpu.set_cache_limit(saved)
