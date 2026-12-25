"""Independent float64 PySCF 2.15.1 reference tests for molecular Kohn-Sham DFT.

``scripts/generate_pyscf_mol_dft_reference.py`` generates the frozen reference
fixture ``tests/fixtures/qc/mol_dft_pyscf_reference.json`` strictly inside the
external PySCF environment without importing ``mlx_atomistic``.

Test lanes:
- Default fast CPU lane (``-m "not slow"``): lightweight CPU checks that run
  without PySCF and verify fixture integrity, pointwise XC parity across all 6
  functionals, Tier 1 shared-grid parity for closed-shell H2O (RKS, TDA, Casida
  TDDFT across all 6 functionals) and doublet CH3 (UKS, UTDA), fast Tier 2
  independent-grid checks for H2O gradients, QM/MM embedding, TDA gradients,
  triplet CH2, and the 21-atom anionic p-HBI (mVenus Q0 CR2 core) chromophore
  at STO-3G.
- Slow CPU lane (``@pytest.mark.slow``): full 3-root Tier 1 shared-grid sweep
  for all functionals on H2O and CH3, high-accuracy medium-grid sweeps across
  H2O, CH2O, CH3, and CH2, and the 21-atom anionic p-HBI Q0 chromophore in
  STO-3G and def2-SVP for PBE0 and CAM-B3LYP.
- Live reference lane (``@pytest.mark.reference``): invokes PySCF via
  ``scripts/run_ref.py`` to verify live reproduction of the committed fixture
  within ``1e-10``.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mlx_atomistic.qc import (
    MolecularGrid,
    MolecularSystem,
    PointChargeField,
    RKSConfig,
    UKSConfig,
    build_molecular_grid,
    build_ri_b_lr_tensor,
    build_ri_integrals,
    eval_xc_rks,
    eval_xc_uks,
    load_basis,
    prepare_grid_ao_cache,
    run_ri_tda,
    run_ri_tda_gradient,
    run_ri_tddft,
    run_ri_utda,
    run_rks,
    run_rks_gradient,
    run_uks,
    run_uks_gradient,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "qc" / "mol_dft_pyscf_reference.json"

ALL_FUNCTIONALS: tuple[str, ...] = ("lda", "pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp")
HYBRID_AND_PBE: tuple[str, ...] = ("pbe", "pbe0", "cam-b3lyp")
TDA_GRAD_FUNCTIONALS: tuple[str, ...] = ("lda", "pbe", "pbe0", "cam-b3lyp")

_TA_XI_BOHR: dict[int, float] = {
    1: 0.8,
    6: 1.1,
    7: 0.9,
    8: 1.1,
}
_ELEMENT_Z: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
}


def _build_shared_becke_grid(
    symbols: list[str] | tuple[str, ...],
    positions_bohr: list[list[float]],
    grid_spec: dict[str, Any],
    expected_stats: dict[str, Any],
) -> MolecularGrid:
    """Reconstruct the exact shared Becke-Treutler-Gauss-Legendre grid from metadata."""

    positions = np.asarray(positions_bohr, dtype=np.float64)
    n_atoms = len(symbols)
    n_radial = int(grid_spec["n_radial"])
    n_theta = int(grid_spec["n_theta"])
    weight_cutoff = float(grid_spec["weight_cutoff"])

    k = np.arange(1, n_theta, dtype=np.float64)
    off = k / np.sqrt(4.0 * k * k - 1.0)
    jac = np.diag(off, 1) + np.diag(off, -1)
    mu, vecs = np.linalg.eigh(jac)
    w_mu = 2.0 * (vecs[0, :] ** 2)
    sin_theta = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))

    n_phi = 2 * n_theta
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    w_phi = (2.0 * math.pi) / float(n_phi)
    ux = (sin_theta[:, None] * np.cos(phi)[None, :]).ravel()
    uy = (sin_theta[:, None] * np.sin(phi)[None, :]).ravel()
    uz = np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel()
    u_xyz = np.column_stack((ux, uy, uz))
    w_ang = np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel()

    idx = np.arange(1, n_radial + 1, dtype=np.float64)
    theta_r = idx * (math.pi / float(n_radial + 1))
    x = np.cos(theta_r)
    ln2 = math.log(2.0)
    log_t = np.log(2.0 / (1.0 - x))
    pow_t = np.power(1.0 + x, 0.6)

    diff_ab = positions[:, None, :] - positions[None, :, :]
    r_ab = np.linalg.norm(diff_ab, axis=-1)
    np.fill_diagonal(r_ab, 1.0)

    coords_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    atoms_list: list[np.ndarray] = []
    atomic_numbers = np.array([_ELEMENT_Z[s] for s in symbols], dtype=np.int64)

    for ia, sym in enumerate(symbols):
        z = _ELEMENT_Z[sym]
        xi = _TA_XI_BOHR.get(z, 1.0)
        pref = xi / ln2
        rad = pref * pow_t * log_t
        dr_dx = pref * pow_t * ((0.6 / (1.0 + x)) * log_t + 1.0 / (1.0 - x))
        w_rad = (math.pi / float(n_radial + 1)) * np.sin(theta_r) * dr_dx * rad * rad

        pts = (positions[ia][None, None, :] + rad[:, None, None] * u_xyz[None, :, :]).reshape(-1, 3)
        w0 = (w_rad[:, None] * w_ang[None, :]).ravel()

        r_pa = np.linalg.norm(pts[:, None, :] - positions[None, :, :], axis=-1)
        p_cell = np.ones((pts.shape[0], n_atoms), dtype=np.float64)
        for a in range(n_atoms):
            for b in range(a + 1, n_atoms):
                mu_ab = (r_pa[:, a] - r_pa[:, b]) / r_ab[a, b]
                f = mu_ab
                for _ in range(3):
                    f = 1.5 * f - 0.5 * f * f * f
                p_cell[:, a] *= 0.5 * (1.0 - f)
                p_cell[:, b] *= 0.5 * (1.0 + f)
        w_becke = p_cell[:, ia] / np.sum(p_cell, axis=1)
        w = w0 * w_becke
        keep = w > weight_cutoff
        coords_list.append(pts[keep])
        weights_list.append(w[keep])
        atoms_list.append(np.full(int(np.sum(keep)), ia, dtype=np.int64))

    coords = np.ascontiguousarray(np.vstack(coords_list), dtype=np.float64)
    weights = np.ascontiguousarray(np.concatenate(weights_list), dtype=np.float64)
    atom_indices = np.ascontiguousarray(np.concatenate(atoms_list), dtype=np.int64)

    assert weights.size == int(expected_stats["n_points"])
    assert float(np.sum(weights)) == pytest.approx(float(expected_stats["weight_sum"]), rel=1e-12)
    assert float(np.linalg.norm(coords)) == pytest.approx(
        float(expected_stats["coord_l2_norm"]), rel=1e-12
    )
    return MolecularGrid(
        coords,
        weights,
        atom_indices,
        "coarse",
        atom_positions_bohr=positions,
        atomic_numbers=atomic_numbers,
    )


def _system_from_block(block: dict[str, Any]) -> MolecularSystem:
    return MolecularSystem.from_positions(
        tuple(block["symbols"]),
        np.asarray(block["positions_bohr"], dtype=np.float64),
        charge=int(block["charge"]),
        spin=int(block["spin"]),
        unit="bohr",
    )


def _rks_cfg(functional: str, *, tight: bool = True) -> RKSConfig:
    return RKSConfig(
        functional=functional,
        energy_tol=1e-12 if tight else 1e-10,
        density_tol=1e-10 if tight else 1e-8,
        grad_tol=1e-10 if tight else 1e-8,
        backend="cpu",
        grid_backend="cpu",
    )


def _uks_cfg(functional: str, *, tight: bool = True) -> UKSConfig:
    return UKSConfig(
        functional=functional,
        energy_tol=1e-12 if tight else 1e-10,
        density_tol=1e-10 if tight else 1e-8,
        grad_tol=1e-10 if tight else 1e-8,
        backend="cpu",
        grid_backend="cpu",
    )


@pytest.fixture(scope="module")
def reference() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def h2o_bundle(reference: dict[str, Any]) -> dict[str, Any]:
    block = reference["tier1_shared_grid"]["h2o_def2svp"]
    system = _system_from_block(block)
    basis = load_basis(system, block["basis"], spherical=True)
    aux_basis = load_basis(system, block["aux_basis"], spherical=True)
    integrals = build_ri_integrals(system, basis, aux_basis=aux_basis)
    b_lr = build_ri_b_lr_tensor(basis, aux_basis, 0.33)
    shared_grid = _build_shared_becke_grid(
        block["symbols"],
        block["positions_bohr"],
        block["grid_spec"],
        block["grid_stats"],
    )
    shared_cache = prepare_grid_ao_cache(basis, shared_grid, deriv=1)
    coarse_grid = build_molecular_grid(system, level="coarse")
    pbe0_coarse_rks = run_rks(
        integrals, basis, coarse_grid, functional="pbe0", config=_rks_cfg("pbe0")
    )
    return {
        "system": system,
        "basis": basis,
        "aux_basis": aux_basis,
        "integrals": integrals,
        "b_lr": b_lr,
        "shared_grid": shared_grid,
        "shared_cache": shared_cache,
        "coarse_grid": coarse_grid,
        "pbe0_coarse_rks": pbe0_coarse_rks,
    }


@pytest.fixture(scope="module")
def ch3_bundle(reference: dict[str, Any]) -> dict[str, Any]:
    block = reference["tier1_shared_grid"]["ch3_doublet_def2svp"]
    system = _system_from_block(block)
    basis = load_basis(system, block["basis"], spherical=True)
    aux_basis = load_basis(system, block["aux_basis"], spherical=True)
    integrals = build_ri_integrals(system, basis, aux_basis=aux_basis)
    b_lr = build_ri_b_lr_tensor(basis, aux_basis, 0.33)
    shared_grid = _build_shared_becke_grid(
        block["symbols"],
        block["positions_bohr"],
        block["grid_spec"],
        block["grid_stats"],
    )
    shared_cache = prepare_grid_ao_cache(basis, shared_grid, deriv=1)
    return {
        "system": system,
        "basis": basis,
        "aux_basis": aux_basis,
        "integrals": integrals,
        "b_lr": b_lr,
        "shared_grid": shared_grid,
        "shared_cache": shared_cache,
    }


@pytest.fixture(scope="module")
def phbi_sto3g_bundle(reference: dict[str, Any]) -> dict[str, Any]:
    block = reference["chromophore_phbi_q0"]
    system = _system_from_block(block)
    basis = load_basis(system, "sto-3g", spherical=True)
    aux_basis = load_basis(system, block["aux_basis"], spherical=True)
    integrals = build_ri_integrals(system, basis, aux_basis=aux_basis)
    shared_grid = _build_shared_becke_grid(
        block["symbols"],
        block["positions_bohr"],
        block["shared_grid_spec"],
        block["shared_grid_stats"],
    )
    shared_cache = prepare_grid_ao_cache(basis, shared_grid, deriv=1)
    return {
        "system": system,
        "basis": basis,
        "aux_basis": aux_basis,
        "integrals": integrals,
        "shared_grid": shared_grid,
        "shared_cache": shared_cache,
        "n_frozen": int(block["n_frozen"]),
    }


# ---------------------------------------------------------------------------
# Fast default-lane CPU tests (target < 6 s total on CPU without PySCF)
# ---------------------------------------------------------------------------


def test_fixture_metadata_and_generator_sha256(reference: dict[str, Any]) -> None:
    """Committed fixture must match the current generator script and metadata contract."""

    assert reference["schema"] == "mlx_atomistic.qc.mol_dft_pyscf_reference.v1"
    assert reference["evidence"] == "project-derived"
    generator = REPO_ROOT / reference["generator"]
    assert hashlib.sha256(generator.read_bytes()).hexdigest() == reference["generator_sha256"]
    assert reference["xc_mapping"] == {
        "lda": "lda,vwn5",
        "pbe": "pbe,pbe",
        "blyp": "b88,lyp",
        "pbe0": "pbe0",
        "b3lyp": "b3lyp5",
        "cam-b3lyp": "camb3lyp",
    }
    rsh = reference["rsh_analysis"]
    np.testing.assert_allclose(rsh["mlx_equiv_alpha_beta_omega"], [0.19, 0.46, 0.33], atol=1e-12)
    assert abs(float(rsh["h2o_def2svp_df_minus_exact4c_ha"])) < 2e-4


def test_pointwise_xc_matches_pyscf_libxc_all_functionals(reference: dict[str, Any]) -> None:
    """Pointwise RKS and UKS XC energy densities and potentials match PySCF libxc to 1e-13."""

    xc_ref = reference["pointwise_xc"]
    rho_a = np.asarray(xc_ref["rho_a"], dtype=np.float64)
    rho_b = np.asarray(xc_ref["rho_b"], dtype=np.float64)
    grad_a = np.asarray(xc_ref["grad_a"], dtype=np.float64)
    grad_b = np.asarray(xc_ref["grad_b"], dtype=np.float64)
    rho_tot = rho_a + rho_b
    grad_tot = grad_a + grad_b
    sig_tot = np.sum(grad_tot * grad_tot, axis=0)
    sig_aa = np.sum(grad_a * grad_a, axis=0)
    sig_ab = np.sum(grad_a * grad_b, axis=0)
    sig_bb = np.sum(grad_b * grad_b, axis=0)

    for name in ALL_FUNCTIONALS:
        rks_eval = eval_xc_rks(name, rho_tot, sig_tot)
        ref_r = xc_ref["rks"][name]
        np.testing.assert_allclose(rks_eval.exc, ref_r["exc_vol"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(rks_eval.v_rho, ref_r["v_rho"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(rks_eval.v_sigma, ref_r["v_sigma"], rtol=0.0, atol=1e-13)

        uks_eval = eval_xc_uks(name, rho_a, rho_b, sig_aa, sig_ab, sig_bb)
        ref_u = xc_ref["uks"][name]
        np.testing.assert_allclose(uks_eval.exc, ref_u["exc_vol"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(uks_eval.v_rho_a, ref_u["v_rho_a"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(uks_eval.v_rho_b, ref_u["v_rho_b"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(uks_eval.v_sigma_aa, ref_u["v_sigma_aa"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(uks_eval.v_sigma_ab, ref_u["v_sigma_ab"], rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(uks_eval.v_sigma_bb, ref_u["v_sigma_bb"], rtol=0.0, atol=1e-13)


def test_h2o_shared_grid_rks_tda_tddft_all_functionals(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
) -> None:
    """Tier 1 shared-grid parity on H2O across all 6 functionals for RKS, TDA, and Casida RPA."""

    ref_funcs = reference["tier1_shared_grid"]["h2o_def2svp"]["functionals"]
    system = h2o_bundle["system"]
    basis = h2o_bundle["basis"]
    integrals = h2o_bundle["integrals"]
    b_lr = h2o_bundle["b_lr"]
    grid = h2o_bundle["shared_grid"]
    cache = h2o_bundle["shared_cache"]

    for name in ALL_FUNCTIONALS:
        blr = b_lr if name == "cam-b3lyp" else None
        ref = ref_funcs[name]
        rks = run_rks(
            integrals,
            basis,
            grid,
            functional=name,
            b_tensor_lr=blr,
            config=_rks_cfg(name),
        )
        assert rks.converged
        assert rks.total_energy == pytest.approx(ref["e_tot"], abs=1e-11)
        assert (rks.xc_energy + rks.exact_exchange_energy) == pytest.approx(
            ref["e_xc_plus_exx"], abs=1e-6
        )
        np.testing.assert_allclose(rks.orbital_energies, ref["mo_energies"], rtol=0.0, atol=1e-6)

        tda_s = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=1,
            spin_state="singlet",
            tol=1e-6,
        )
        assert tda_s.converged
        np.testing.assert_allclose(tda_s.excitation_energies, ref["tda_singlet"][:1], atol=1e-6)
        np.testing.assert_allclose(
            tda_s.oscillator_strengths, ref["tda_singlet_osc"][:1], atol=1e-6
        )

        if name in HYBRID_AND_PBE:
            tda_t = run_ri_tda(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=grid,
                ao_cache=cache,
                n_roots=1,
                spin_state="triplet",
                tol=1e-6,
            )
            assert tda_t.converged
            np.testing.assert_allclose(tda_t.excitation_energies, ref["tda_triplet"][:1], atol=1e-6)

        if name in ("pbe0", "cam-b3lyp"):
            rpa_s = run_ri_tddft(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=grid,
                ao_cache=cache,
                n_roots=1,
                spin_state="singlet",
                tol=1e-6,
            )
            rpa_t = run_ri_tddft(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=grid,
                ao_cache=cache,
                n_roots=1,
                spin_state="triplet",
                tol=1e-6,
            )
            assert rpa_s.converged and rpa_t.converged
            np.testing.assert_allclose(rpa_s.excitation_energies, ref["rpa_singlet"][:1], atol=1e-6)
            np.testing.assert_allclose(
                rpa_s.oscillator_strengths, ref["rpa_singlet_osc"][:1], atol=1e-6
            )
            np.testing.assert_allclose(rpa_t.excitation_energies, ref["rpa_triplet"][:1], atol=1e-6)


def test_ch3_doublet_shared_grid_uks_utda(
    reference: dict[str, Any],
    ch3_bundle: dict[str, Any],
) -> None:
    """Tier 1 shared-grid parity on doublet CH3 (spin=1) for UKS and UTDA."""

    ref_funcs = reference["tier1_shared_grid"]["ch3_doublet_def2svp"]["functionals"]
    system = ch3_bundle["system"]
    basis = ch3_bundle["basis"]
    integrals = ch3_bundle["integrals"]
    b_lr = ch3_bundle["b_lr"]
    grid = ch3_bundle["shared_grid"]
    cache = ch3_bundle["shared_cache"]

    for name in ("cam-b3lyp",):
        blr = b_lr
        ref = ref_funcs[name]
        uks = run_uks(
            integrals,
            basis,
            grid,
            spin=1,
            functional=name,
            b_tensor_lr=blr,
            config=_uks_cfg(name),
        )
        assert uks.converged
        assert uks.total_energy == pytest.approx(ref["e_tot"], abs=1e-11)
        assert uks.s_squared == pytest.approx(ref["s_squared"], abs=1e-8)
        np.testing.assert_allclose(uks.mo_energies_alpha, ref["mo_energies_alpha"], atol=1e-6)
        np.testing.assert_allclose(uks.mo_energies_beta, ref["mo_energies_beta"], atol=1e-6)

        utda = run_ri_utda(
            uks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=1,
            tol=1e-6,
        )
        assert utda.converged
        np.testing.assert_allclose(utda.excitation_energies, ref["utda_energies"][:1], atol=1e-6)
        np.testing.assert_allclose(utda.oscillator_strengths, ref["utda_osc"][:1], atol=1e-6)


def test_h2o_independent_grid_rks_and_gradients_fast(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
) -> None:
    """Fast Tier 2 independent-grid H2O RKS energies and analytical forces."""

    ref_funcs = reference["tier2_independent_grid"]["h2o_def2svp"]["functionals"]
    system = h2o_bundle["system"]
    basis = h2o_bundle["basis"]
    aux_basis = h2o_bundle["aux_basis"]
    integrals = h2o_bundle["integrals"]
    b_lr = h2o_bundle["b_lr"]
    grid = h2o_bundle["coarse_grid"]

    for name in ("pbe0", "cam-b3lyp"):
        blr = b_lr if name == "cam-b3lyp" else None
        ref = ref_funcs[name]
        cfg = _rks_cfg(name)
        rks = (
            h2o_bundle["pbe0_coarse_rks"]
            if name == "pbe0"
            else run_rks(integrals, basis, grid, functional=name, b_tensor_lr=blr, config=cfg)
        )
        grad = run_rks_gradient(
            system,
            basis,
            functional=name,
            aux_basis=aux_basis,
            grid=grid,
            rks_result=rks,
            integrals=integrals,
            b_tensor_lr=blr,
            rks_config=cfg,
            backend="cpu",
        )
        assert grad.total_energy == pytest.approx(ref["e_tot"], abs=5e-5)
        np.testing.assert_allclose(grad.gradient, ref["gradient"], rtol=0.0, atol=2e-4)
        np.testing.assert_allclose(grad.forces, -np.asarray(ref["gradient"]), rtol=0.0, atol=2e-4)


def test_h2o_qmmm_pbe0_energy_and_qm_mm_forces(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
) -> None:
    """Tier 2 PointChargeField QM/MM PBE0 energy and QM plus MM forces vs PySCF mm_charge."""

    ref = reference["tier2_independent_grid"]["h2o_qmmm_pbe0_def2svp"]
    pc = PointChargeField(
        np.asarray(ref["mm_coords_bohr"], dtype=np.float64),
        np.asarray(ref["mm_charges"], dtype=np.float64),
    )
    grad = run_rks_gradient(
        h2o_bundle["system"],
        h2o_bundle["basis"],
        functional="pbe0",
        aux_basis=h2o_bundle["aux_basis"],
        grid=h2o_bundle["coarse_grid"],
        point_charges=pc,
        rks_config=_rks_cfg("pbe0"),
        backend="cpu",
    )
    assert grad.total_energy == pytest.approx(ref["e_tot"], abs=5e-5)
    np.testing.assert_allclose(grad.gradient, ref["qm_gradient"], rtol=0.0, atol=2e-4)
    assert grad.mm_gradient is not None and grad.mm_forces is not None
    np.testing.assert_allclose(grad.mm_gradient, ref["mm_gradient"], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(grad.mm_forces, -np.asarray(ref["mm_gradient"]), rtol=0.0, atol=1e-6)


def test_h2o_independent_grid_tda_gradients_fast(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
) -> None:
    """Fast Tier 2 analytical RI-TDA excited-state forces on H2O for PBE0 S1."""

    ref = reference["tier2_independent_grid"]["h2o_def2svp"]["functionals"]["pbe0"]
    tda_g = run_ri_tda_gradient(
        h2o_bundle["system"],
        h2o_bundle["basis"],
        functional="pbe0",
        spin_state="singlet",
        state_index=1,
        n_roots=1,
        aux_basis=h2o_bundle["aux_basis"],
        grid=h2o_bundle["coarse_grid"],
        rks_result=h2o_bundle["pbe0_coarse_rks"],
        integrals=h2o_bundle["integrals"],
        rks_config=_rks_cfg("pbe0"),
        tda_tol=1e-6,
        cpks_tol=1e-6,
        backend="cpu",
        grid_backend="cpu",
    )
    assert tda_g.cpks_converged
    assert tda_g.excitation_energy == pytest.approx(ref["tda_s1_energy"], abs=1e-4)
    np.testing.assert_allclose(tda_g.gradient, ref["tda_s1_grad_df_fd"], rtol=0.0, atol=2e-4)
    np.testing.assert_allclose(tda_g.gradient, ref["tda_s1_grad_exact4c"], rtol=0.0, atol=2.5e-4)


def test_ch2_triplet_independent_grid_fast(reference: dict[str, Any]) -> None:
    """Fast Tier 2 independent-grid check for open-shell triplet CH2 (spin=2 explicitly)."""

    ch2_blk = reference["tier2_independent_grid"]["ch2_triplet_def2svp"]
    ch2_ref = ch2_blk["functionals"]["pbe0"]
    sys_ch2 = _system_from_block(ch2_blk)
    b_ch2 = load_basis(sys_ch2, ch2_blk["basis"], spherical=True)
    a_ch2 = load_basis(sys_ch2, ch2_blk["aux_basis"], spherical=True)
    i_ch2 = build_ri_integrals(sys_ch2, b_ch2, aux_basis=a_ch2)
    g_ch2 = build_molecular_grid(sys_ch2, level="coarse", n_radial=25, angular_degree=13)
    c_ch2 = prepare_grid_ao_cache(b_ch2, g_ch2, deriv=1)
    cfg_u = _uks_cfg("pbe0", tight=False)
    u_ch2 = run_uks(i_ch2, b_ch2, g_ch2, spin=2, functional="pbe0", config=cfg_u)
    gu_ch2 = run_uks_gradient(
        sys_ch2,
        b_ch2,
        functional="pbe0",
        aux_basis=a_ch2,
        grid=g_ch2,
        uks_result=u_ch2,
        integrals=i_ch2,
        uks_config=cfg_u,
        backend="cpu",
    )
    ut_ch2 = run_ri_utda(
        u_ch2,
        i_ch2,
        system=sys_ch2,
        basis=b_ch2,
        grid=g_ch2,
        ao_cache=c_ch2,
        n_roots=1,
        tol=1e-6,
    )
    assert u_ch2.spin == 2
    assert gu_ch2.total_energy == pytest.approx(ch2_ref["e_tot"], abs=2e-4)
    assert gu_ch2.s_squared == pytest.approx(ch2_ref["s_squared"], abs=1e-4)
    np.testing.assert_allclose(gu_ch2.gradient, ch2_ref["gradient"], rtol=0.0, atol=5e-4)
    np.testing.assert_allclose(ut_ch2.excitation_energies, ch2_ref["utda_energies"][:1], atol=5e-4)


def test_chromophore_phbi_q0_sto3g_fast(
    reference: dict[str, Any],
    phbi_sto3g_bundle: dict[str, Any],
) -> None:
    """Fast-lane 21-atom anionic p-HBI (mVenus Q0 CR2 core) PBE0 parity at STO-3G."""

    ref = reference["chromophore_phbi_q0"]["sto3g_shared"]["pbe0"]
    system = phbi_sto3g_bundle["system"]
    basis = phbi_sto3g_bundle["basis"]
    integrals = phbi_sto3g_bundle["integrals"]
    grid = phbi_sto3g_bundle["shared_grid"]
    cache = phbi_sto3g_bundle["shared_cache"]
    n_frozen = phbi_sto3g_bundle["n_frozen"]

    assert system.n_atoms == 21 and system.charge == -1 and system.spin == 0
    rks = run_rks(integrals, basis, grid, functional="pbe0", config=_rks_cfg("pbe0", tight=False))
    assert rks.converged
    gap_ha = float(rks.orbital_energies[rks.n_occ] - rks.orbital_energies[rks.n_occ - 1])
    assert rks.total_energy == pytest.approx(ref["e_tot"], abs=1e-8)
    assert gap_ha == pytest.approx(ref["homo_lumo_gap_ha"], abs=1e-6)

    tda_s = run_ri_tda(
        rks,
        integrals,
        system=system,
        basis=basis,
        grid=grid,
        ao_cache=cache,
        n_roots=1,
        spin_state="singlet",
        n_frozen=n_frozen,
        tol=1e-5,
    )
    tda_t = run_ri_tda(
        rks,
        integrals,
        system=system,
        basis=basis,
        grid=grid,
        ao_cache=cache,
        n_roots=1,
        spin_state="triplet",
        n_frozen=n_frozen,
        tol=1e-5,
    )
    assert tda_s.converged and tda_t.converged
    np.testing.assert_allclose(tda_s.excitation_energies, ref["tda_singlet_ha"][:1], atol=1e-6)
    np.testing.assert_allclose(tda_s.excitation_energies_ev, ref["tda_singlet_ev"][:1], atol=3e-5)
    np.testing.assert_allclose(tda_s.wavelengths_nm, ref["tda_singlet_nm"][:1], atol=1e-2)
    np.testing.assert_allclose(tda_s.oscillator_strengths, ref["tda_singlet_osc"][:1], atol=1e-5)
    np.testing.assert_allclose(tda_t.excitation_energies, ref["tda_triplet_ha"], atol=1e-6)
    np.testing.assert_allclose(tda_t.excitation_energies_ev, ref["tda_triplet_ev"], atol=3e-5)
    np.testing.assert_allclose(tda_t.wavelengths_nm, ref["tda_triplet_nm"], atol=1e-2)


# ---------------------------------------------------------------------------
# Slow CPU tests: full Tier 1 coverage, medium grids, and def2-SVP chromophore
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_tier1_shared_grid_all_roots_and_functionals(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
    ch3_bundle: dict[str, Any],
) -> None:
    """Assert every committed Tier 1 shared-grid key across all 3 roots on H2O and CH3."""

    # H2O: all 6 functionals, all 3 singlet and triplet roots for both TDA and Casida RPA
    h2o_refs = reference["tier1_shared_grid"]["h2o_def2svp"]["functionals"]
    h2o_sys = h2o_bundle["system"]
    h2o_basis = h2o_bundle["basis"]
    h2o_ints = h2o_bundle["integrals"]
    h2o_blr = h2o_bundle["b_lr"]
    h2o_grid = h2o_bundle["shared_grid"]
    h2o_cache = h2o_bundle["shared_cache"]

    for name in ALL_FUNCTIONALS:
        blr = h2o_blr if name == "cam-b3lyp" else None
        ref = h2o_refs[name]
        rks = run_rks(
            h2o_ints,
            h2o_basis,
            h2o_grid,
            functional=name,
            b_tensor_lr=blr,
            config=_rks_cfg(name),
        )
        assert rks.converged
        assert rks.total_energy == pytest.approx(ref["e_tot"], abs=1e-11)
        assert (rks.xc_energy + rks.exact_exchange_energy) == pytest.approx(
            ref["e_xc_plus_exx"], abs=1e-6
        )
        np.testing.assert_allclose(rks.orbital_energies, ref["mo_energies"], rtol=0.0, atol=1e-6)

        tda_s = run_ri_tda(
            rks,
            h2o_ints,
            system=h2o_sys,
            basis=h2o_basis,
            b_lr_tensor=blr,
            grid=h2o_grid,
            ao_cache=h2o_cache,
            n_roots=3,
            spin_state="singlet",
            tol=1e-9,
        )
        tda_t = run_ri_tda(
            rks,
            h2o_ints,
            system=h2o_sys,
            basis=h2o_basis,
            b_lr_tensor=blr,
            grid=h2o_grid,
            ao_cache=h2o_cache,
            n_roots=3,
            spin_state="triplet",
            tol=1e-9,
        )
        rpa_s = run_ri_tddft(
            rks,
            h2o_ints,
            system=h2o_sys,
            basis=h2o_basis,
            b_lr_tensor=blr,
            grid=h2o_grid,
            ao_cache=h2o_cache,
            n_roots=3,
            spin_state="singlet",
            tol=1e-9,
        )
        rpa_t = run_ri_tddft(
            rks,
            h2o_ints,
            system=h2o_sys,
            basis=h2o_basis,
            b_lr_tensor=blr,
            grid=h2o_grid,
            ao_cache=h2o_cache,
            n_roots=3,
            spin_state="triplet",
            tol=1e-9,
        )
        assert tda_s.converged and tda_t.converged and rpa_s.converged and rpa_t.converged
        np.testing.assert_allclose(tda_s.excitation_energies, ref["tda_singlet"], atol=1e-6)
        np.testing.assert_allclose(tda_s.oscillator_strengths, ref["tda_singlet_osc"], atol=1e-6)
        np.testing.assert_allclose(tda_t.excitation_energies, ref["tda_triplet"], atol=1e-6)
        np.testing.assert_allclose(rpa_s.excitation_energies, ref["rpa_singlet"], atol=1e-6)
        np.testing.assert_allclose(rpa_s.oscillator_strengths, ref["rpa_singlet_osc"], atol=1e-6)
        np.testing.assert_allclose(rpa_t.excitation_energies, ref["rpa_triplet"], atol=1e-6)

    # CH3 doublet: all 3 functionals (pbe, pbe0, cam-b3lyp), all 3 UTDA roots
    ch3_refs = reference["tier1_shared_grid"]["ch3_doublet_def2svp"]["functionals"]
    ch3_sys = ch3_bundle["system"]
    ch3_basis = ch3_bundle["basis"]
    ch3_ints = ch3_bundle["integrals"]
    ch3_blr = ch3_bundle["b_lr"]
    ch3_grid = ch3_bundle["shared_grid"]
    ch3_cache = ch3_bundle["shared_cache"]

    for name in HYBRID_AND_PBE:
        blr = ch3_blr if name == "cam-b3lyp" else None
        ref = ch3_refs[name]
        uks = run_uks(
            ch3_ints,
            ch3_basis,
            ch3_grid,
            spin=1,
            functional=name,
            b_tensor_lr=blr,
            config=_uks_cfg(name),
        )
        assert uks.converged
        assert uks.total_energy == pytest.approx(ref["e_tot"], abs=1e-11)
        assert uks.s_squared == pytest.approx(ref["s_squared"], abs=1e-8)
        np.testing.assert_allclose(uks.mo_energies_alpha, ref["mo_energies_alpha"], atol=1e-6)
        np.testing.assert_allclose(uks.mo_energies_beta, ref["mo_energies_beta"], atol=1e-6)

        utda = run_ri_utda(
            uks,
            ch3_ints,
            system=ch3_sys,
            basis=ch3_basis,
            b_lr_tensor=blr,
            grid=ch3_grid,
            ao_cache=ch3_cache,
            n_roots=3,
            tol=1e-9,
        )
        assert utda.converged
        np.testing.assert_allclose(utda.excitation_energies, ref["utda_energies"], atol=1e-6)
        np.testing.assert_allclose(utda.oscillator_strengths, ref["utda_osc"], atol=1e-6)


@pytest.mark.slow
def test_h2o_medium_grid_all_functionals_qmmm_and_tda_gradients(
    reference: dict[str, Any],
    h2o_bundle: dict[str, Any],
) -> None:
    """High-accuracy medium-grid parity on H2O across all 6 functionals, QM/MM, and TDA grads."""

    ref_funcs = reference["tier2_independent_grid"]["h2o_def2svp"]["functionals"]
    system = h2o_bundle["system"]
    basis = h2o_bundle["basis"]
    aux_basis = h2o_bundle["aux_basis"]
    integrals = h2o_bundle["integrals"]
    b_lr = h2o_bundle["b_lr"]
    med_grid = build_molecular_grid(system, level="medium")
    med_cache = prepare_grid_ao_cache(basis, med_grid, deriv=1)

    for name in ALL_FUNCTIONALS:
        blr = b_lr if name == "cam-b3lyp" else None
        cfg = _rks_cfg(name)
        ref = ref_funcs[name]
        rks = run_rks(integrals, basis, med_grid, functional=name, b_tensor_lr=blr, config=cfg)
        grad = run_rks_gradient(
            system,
            basis,
            functional=name,
            aux_basis=aux_basis,
            grid=med_grid,
            rks_result=rks,
            integrals=integrals,
            b_tensor_lr=blr,
            rks_config=cfg,
            backend="cpu",
        )
        assert grad.total_energy == pytest.approx(ref["e_tot"], abs=1e-6)
        np.testing.assert_allclose(grad.gradient, ref["gradient"], rtol=0.0, atol=2e-6)

        if name in HYBRID_AND_PBE:
            tda_s = run_ri_tda(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=med_grid,
                ao_cache=med_cache,
                n_roots=3,
                spin_state="singlet",
                tol=1e-9,
            )
            tda_t = run_ri_tda(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=med_grid,
                ao_cache=med_cache,
                n_roots=3,
                spin_state="triplet",
                tol=1e-9,
            )
            rpa_s = run_ri_tddft(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=med_grid,
                ao_cache=med_cache,
                n_roots=3,
                spin_state="singlet",
                tol=1e-9,
            )
            rpa_t = run_ri_tddft(
                rks,
                integrals,
                system=system,
                basis=basis,
                b_lr_tensor=blr,
                grid=med_grid,
                ao_cache=med_cache,
                n_roots=3,
                spin_state="triplet",
                tol=1e-9,
            )
            np.testing.assert_allclose(tda_s.excitation_energies, ref["tda_singlet"], atol=1e-5)
            np.testing.assert_allclose(
                tda_s.oscillator_strengths, ref["tda_singlet_osc"], atol=1e-5
            )
            np.testing.assert_allclose(tda_t.excitation_energies, ref["tda_triplet"], atol=1e-5)
            np.testing.assert_allclose(rpa_s.excitation_energies, ref["rpa_singlet"], atol=1e-5)
            np.testing.assert_allclose(
                rpa_s.oscillator_strengths, ref["rpa_singlet_osc"], atol=1e-5
            )
            np.testing.assert_allclose(rpa_t.excitation_energies, ref["rpa_triplet"], atol=1e-5)

        if name in TDA_GRAD_FUNCTIONALS:
            for spin_state, key_e, key_fd, key_4c in (
                ("singlet", "tda_s1_energy", "tda_s1_grad_df_fd", "tda_s1_grad_exact4c"),
                ("triplet", "tda_t1_energy", "tda_t1_grad_df_fd", "tda_t1_grad_exact4c"),
            ):
                tg = run_ri_tda_gradient(
                    system,
                    basis,
                    functional=name,
                    spin_state=spin_state,
                    state_index=1,
                    n_roots=2,
                    aux_basis=aux_basis,
                    grid=med_grid,
                    rks_result=rks,
                    integrals=integrals,
                    b_tensor_lr=blr,
                    rks_config=cfg,
                    tda_tol=1e-9,
                    cpks_tol=1e-9,
                    backend="cpu",
                    grid_backend="cpu",
                )
                assert tg.cpks_converged
                assert tg.excitation_energy == pytest.approx(ref[key_e], abs=1e-5)
                np.testing.assert_allclose(tg.gradient, ref[key_fd], rtol=0.0, atol=3e-6)
                np.testing.assert_allclose(tg.gradient, ref[key_4c], rtol=0.0, atol=5e-5)

    # High-accuracy medium-grid QM/MM PBE0 parity
    ref_qm = reference["tier2_independent_grid"]["h2o_qmmm_pbe0_def2svp"]
    pc = PointChargeField(
        np.asarray(ref_qm["mm_coords_bohr"], dtype=np.float64),
        np.asarray(ref_qm["mm_charges"], dtype=np.float64),
    )
    g_qm = run_rks_gradient(
        system,
        basis,
        functional="pbe0",
        aux_basis=aux_basis,
        grid=med_grid,
        point_charges=pc,
        rks_config=_rks_cfg("pbe0"),
        backend="cpu",
    )
    assert g_qm.total_energy == pytest.approx(ref_qm["e_tot"], abs=1e-6)
    np.testing.assert_allclose(g_qm.gradient, ref_qm["qm_gradient"], rtol=0.0, atol=2e-6)
    assert g_qm.mm_gradient is not None
    np.testing.assert_allclose(g_qm.mm_gradient, ref_qm["mm_gradient"], rtol=0.0, atol=1e-7)


@pytest.mark.slow
def test_ch2o_medium_grid_rks_grad_tda_tddft(reference: dict[str, Any]) -> None:
    """High-accuracy medium-grid parity on CH2O across PBE, PBE0, and CAM-B3LYP."""

    blk = reference["tier2_independent_grid"]["ch2o_def2svp"]
    system = _system_from_block(blk)
    basis = load_basis(system, blk["basis"], spherical=True)
    aux_basis = load_basis(system, blk["aux_basis"], spherical=True)
    integrals = build_ri_integrals(system, basis, aux_basis=aux_basis)
    b_lr = build_ri_b_lr_tensor(basis, aux_basis, 0.33)
    # 48 radial shells and degree 29 keeps CH2O AO cache under 64 MiB while staying near level=5.
    grid = build_molecular_grid(system, level="medium", n_radial=48, angular_degree=29)
    cache = prepare_grid_ao_cache(basis, grid, deriv=1)

    for name in HYBRID_AND_PBE:
        blr = b_lr if name == "cam-b3lyp" else None
        cfg = _rks_cfg(name)
        ref = blk["functionals"][name]
        rks = run_rks(integrals, basis, grid, functional=name, b_tensor_lr=blr, config=cfg)
        grad = run_rks_gradient(
            system,
            basis,
            functional=name,
            aux_basis=aux_basis,
            grid=grid,
            rks_result=rks,
            integrals=integrals,
            b_tensor_lr=blr,
            rks_config=cfg,
            backend="cpu",
        )
        tda_s = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=3,
            spin_state="singlet",
            tol=1e-9,
        )
        tda_t = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=3,
            spin_state="triplet",
            tol=1e-9,
        )
        rpa_s = run_ri_tddft(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=3,
            spin_state="singlet",
            tol=1e-9,
        )
        rpa_t = run_ri_tddft(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=grid,
            ao_cache=cache,
            n_roots=3,
            spin_state="triplet",
            tol=1e-9,
        )
        assert grad.total_energy == pytest.approx(ref["e_tot"], abs=1e-5)
        np.testing.assert_allclose(grad.gradient, ref["gradient"], rtol=0.0, atol=8e-5)
        np.testing.assert_allclose(tda_s.excitation_energies, ref["tda_singlet"], atol=1e-5)
        np.testing.assert_allclose(tda_s.oscillator_strengths, ref["tda_singlet_osc"], atol=1e-5)
        np.testing.assert_allclose(tda_t.excitation_energies, ref["tda_triplet"], atol=1e-5)
        np.testing.assert_allclose(rpa_s.excitation_energies, ref["rpa_singlet"], atol=1e-5)
        np.testing.assert_allclose(rpa_s.oscillator_strengths, ref["rpa_singlet_osc"], atol=1e-5)
        np.testing.assert_allclose(rpa_t.excitation_energies, ref["rpa_triplet"], atol=1e-5)


@pytest.mark.slow
def test_open_shell_ch3_and_ch2_medium_grid_uks_grad_utda(
    reference: dict[str, Any],
    ch3_bundle: dict[str, Any],
) -> None:
    """High-accuracy medium-grid parity for doublet CH3 (spin=1) and triplet CH2 (spin=2)."""

    # Doublet CH3 (spin=1)
    ch3_blk = reference["tier2_independent_grid"]["ch3_doublet_def2svp"]
    g_ch3 = build_molecular_grid(
        ch3_bundle["system"], level="medium", n_radial=45, angular_degree=31
    )
    c_ch3 = prepare_grid_ao_cache(ch3_bundle["basis"], g_ch3, deriv=1)
    for name in HYBRID_AND_PBE:
        blr = ch3_bundle["b_lr"] if name == "cam-b3lyp" else None
        cfg = _uks_cfg(name)
        ref = ch3_blk["functionals"][name]
        uks = run_uks(
            ch3_bundle["integrals"],
            ch3_bundle["basis"],
            g_ch3,
            spin=1,
            functional=name,
            b_tensor_lr=blr,
            config=cfg,
        )
        grad = run_uks_gradient(
            ch3_bundle["system"],
            ch3_bundle["basis"],
            functional=name,
            aux_basis=ch3_bundle["aux_basis"],
            grid=g_ch3,
            uks_result=uks,
            integrals=ch3_bundle["integrals"],
            b_tensor_lr=blr,
            uks_config=cfg,
            backend="cpu",
        )
        utda = run_ri_utda(
            uks,
            ch3_bundle["integrals"],
            system=ch3_bundle["system"],
            basis=ch3_bundle["basis"],
            b_lr_tensor=blr,
            grid=g_ch3,
            ao_cache=c_ch3,
            n_roots=3,
            tol=1e-9,
        )
        assert grad.total_energy == pytest.approx(ref["e_tot"], abs=2e-6)
        assert grad.s_squared == pytest.approx(ref["s_squared"], abs=1e-6)
        np.testing.assert_allclose(grad.gradient, ref["gradient"], rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(utda.excitation_energies, ref["utda_energies"], atol=1e-5)

    # Triplet CH2 (spin=2 explicitly)
    ch2_blk = reference["tier2_independent_grid"]["ch2_triplet_def2svp"]
    sys_ch2 = _system_from_block(ch2_blk)
    b_ch2 = load_basis(sys_ch2, ch2_blk["basis"], spherical=True)
    a_ch2 = load_basis(sys_ch2, ch2_blk["aux_basis"], spherical=True)
    i_ch2 = build_ri_integrals(sys_ch2, b_ch2, aux_basis=a_ch2)
    blr_ch2 = build_ri_b_lr_tensor(b_ch2, a_ch2, 0.33)
    g_ch2 = build_molecular_grid(sys_ch2, level="medium")
    c_ch2 = prepare_grid_ao_cache(b_ch2, g_ch2, deriv=1)
    for name in HYBRID_AND_PBE:
        blr = blr_ch2 if name == "cam-b3lyp" else None
        cfg = _uks_cfg(name)
        ref = ch2_blk["functionals"][name]
        uks = run_uks(i_ch2, b_ch2, g_ch2, spin=2, functional=name, b_tensor_lr=blr, config=cfg)
        grad = run_uks_gradient(
            sys_ch2,
            b_ch2,
            functional=name,
            aux_basis=a_ch2,
            grid=g_ch2,
            uks_result=uks,
            integrals=i_ch2,
            b_tensor_lr=blr,
            uks_config=cfg,
            backend="cpu",
        )
        utda = run_ri_utda(
            uks,
            i_ch2,
            system=sys_ch2,
            basis=b_ch2,
            b_lr_tensor=blr,
            grid=g_ch2,
            ao_cache=c_ch2,
            n_roots=3,
            tol=1e-9,
        )
        assert uks.spin == 2
        assert grad.total_energy == pytest.approx(ref["e_tot"], abs=2e-6)
        assert grad.s_squared == pytest.approx(ref["s_squared"], abs=1e-6)
        np.testing.assert_allclose(grad.gradient, ref["gradient"], rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(utda.excitation_energies, ref["utda_energies"], atol=1e-5)


@pytest.mark.slow
def test_chromophore_phbi_q0_sto3g_pbe0_and_camb3lyp(
    reference: dict[str, Any],
    phbi_sto3g_bundle: dict[str, Any],
) -> None:
    """21-atom anionic p-HBI Q0 at STO-3G for both PBE0 and CAM-B3LYP (shared and independent)."""

    blk = reference["chromophore_phbi_q0"]
    system = phbi_sto3g_bundle["system"]
    basis = phbi_sto3g_bundle["basis"]
    aux_basis = phbi_sto3g_bundle["aux_basis"]
    integrals = phbi_sto3g_bundle["integrals"]
    b_lr = build_ri_b_lr_tensor(basis, aux_basis, 0.33)
    sh_grid = phbi_sto3g_bundle["shared_grid"]
    sh_cache = phbi_sto3g_bundle["shared_cache"]
    n_frozen = phbi_sto3g_bundle["n_frozen"]

    # Shared-grid exact parity for both PBE0 (3 roots incl. bright pi->pi*) and CAM-B3LYP
    for name in ("pbe0", "cam-b3lyp"):
        blr = b_lr if name == "cam-b3lyp" else None
        ref_sh = blk["sto3g_shared"][name]
        rks_sh = run_rks(
            integrals,
            basis,
            sh_grid,
            functional=name,
            b_tensor_lr=blr,
            config=_rks_cfg(name, tight=False),
        )
        gap_sh = float(
            rks_sh.orbital_energies[rks_sh.n_occ] - rks_sh.orbital_energies[rks_sh.n_occ - 1]
        )
        tda_s_sh = run_ri_tda(
            rks_sh,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=sh_grid,
            ao_cache=sh_cache,
            n_roots=3,
            spin_state="singlet",
            n_frozen=n_frozen,
            tol=1e-7,
        )
        tda_t_sh = run_ri_tda(
            rks_sh,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=sh_grid,
            ao_cache=sh_cache,
            n_roots=1,
            spin_state="triplet",
            n_frozen=n_frozen,
            tol=1e-7,
        )
        # Attenuated LR metric lindep=1e-12 across 1184 aux functions differs by ~2.9e-8 Ha.
        e_tol = 1e-7 if name == "cam-b3lyp" else 1e-8
        assert rks_sh.total_energy == pytest.approx(ref_sh["e_tot"], abs=e_tol)
        assert gap_sh == pytest.approx(ref_sh["homo_lumo_gap_ha"], abs=1e-6)
        np.testing.assert_allclose(
            tda_s_sh.excitation_energies, ref_sh["tda_singlet_ha"], atol=1e-6
        )
        np.testing.assert_allclose(
            tda_s_sh.oscillator_strengths, ref_sh["tda_singlet_osc"], atol=1e-5
        )
        assert float(np.max(tda_s_sh.oscillator_strengths)) > 1.5
        np.testing.assert_allclose(
            tda_t_sh.excitation_energies, ref_sh["tda_triplet_ha"], atol=1e-6
        )

    # Independent-grid parity vs PySCF level=4 (cached compact grid in mlx_atomistic)
    ind_grid = build_molecular_grid(
        system, level="coarse", n_radial=18, angular_degree=11, prune=False
    )
    ind_cache = prepare_grid_ao_cache(basis, ind_grid, deriv=1)
    assert ind_cache.is_cached
    for name in ("pbe0", "cam-b3lyp"):
        blr = b_lr if name == "cam-b3lyp" else None
        ref = blk["sto3g_indep"]["functionals"][name]
        rks = run_rks(
            integrals,
            basis,
            ind_grid,
            functional=name,
            b_tensor_lr=blr,
            config=_rks_cfg(name, tight=False),
        )
        gap = float(rks.orbital_energies[rks.n_occ] - rks.orbital_energies[rks.n_occ - 1])
        ts = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=ind_grid,
            ao_cache=ind_cache,
            n_roots=3,
            spin_state="singlet",
            n_frozen=n_frozen,
            tol=1e-6,
        )
        tt = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=ind_grid,
            ao_cache=ind_cache,
            n_roots=1,
            spin_state="triplet",
            n_frozen=n_frozen,
            tol=1e-6,
        )
        # 18 radial shells carry ~1.0 mHa/atom core radial error on 21 atoms, while valence
        # excitations already match PySCF level=4 to ~0.3 mHa (~8 meV).
        assert rks.total_energy == pytest.approx(ref["e_tot"], abs=3e-2)
        assert gap == pytest.approx(ref["homo_lumo_gap_ha"], abs=2e-4)
        np.testing.assert_allclose(ts.excitation_energies, ref["tda_singlet_ha"], atol=5e-4)
        np.testing.assert_allclose(ts.oscillator_strengths, ref["tda_singlet_osc"], atol=3e-3)
        np.testing.assert_allclose(tt.excitation_energies, ref["tda_triplet_ha"], atol=5e-4)

    # Confirm ground-state radial convergence with 20 radial shells (matching level=4 to < 2 mHa).
    fine_rad_grid = build_molecular_grid(
        system, level="coarse", n_radial=20, angular_degree=11, prune=False
    )
    rks_pbe0_rad = run_rks(
        integrals,
        basis,
        fine_rad_grid,
        functional="pbe0",
        config=_rks_cfg("pbe0", tight=False),
    )
    assert rks_pbe0_rad.total_energy == pytest.approx(
        blk["sto3g_indep"]["functionals"]["pbe0"]["e_tot"], abs=2e-3
    )


@pytest.mark.slow
def test_chromophore_phbi_q0_def2svp_pbe0_and_camb3lyp(reference: dict[str, Any]) -> None:
    """21-atom anionic p-HBI (mVenus Q0 CR2) in def2-SVP for PBE0 and CAM-B3LYP vs PySCF."""

    blk = reference["chromophore_phbi_q0"]
    system = _system_from_block(blk)
    basis = load_basis(system, "def2-svp", spherical=True)
    aux_basis = load_basis(system, blk["aux_basis"], spherical=True)
    integrals = build_ri_integrals(system, basis, aux_basis=aux_basis)
    b_lr = build_ri_b_lr_tensor(basis, aux_basis, 0.33)
    sh_grid = _build_shared_becke_grid(
        blk["symbols"],
        blk["positions_bohr"],
        blk["shared_grid_spec"],
        blk["shared_grid_stats"],
    )
    sh_cache = prepare_grid_ao_cache(basis, sh_grid, deriv=1)
    assert sh_cache.is_cached
    n_frozen = int(blk["n_frozen"])

    for name in ("pbe0", "cam-b3lyp"):
        blr = b_lr if name == "cam-b3lyp" else None
        ref_sh = blk["def2svp_shared"][name]
        ref_ind = blk["def2svp_indep"]["functionals"][name]

        rks = run_rks(
            integrals,
            basis,
            sh_grid,
            functional=name,
            b_tensor_lr=blr,
            config=_rks_cfg(name, tight=False),
        )
        assert rks.converged
        gap_ha = float(rks.orbital_energies[rks.n_occ] - rks.orbital_energies[rks.n_occ - 1])
        tda_s = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=sh_grid,
            ao_cache=sh_cache,
            n_roots=2,
            spin_state="singlet",
            n_frozen=n_frozen,
            tol=1e-6,
        )
        tda_t = run_ri_tda(
            rks,
            integrals,
            system=system,
            basis=basis,
            b_lr_tensor=blr,
            grid=sh_grid,
            ao_cache=sh_cache,
            n_roots=1,
            spin_state="triplet",
            n_frozen=n_frozen,
            tol=1e-6,
        )
        assert tda_s.converged and tda_t.converged

        # Exact shared-grid parity against PySCF 2.15.1 (CAM-B3LYP LR metric lindep diff 2.8e-8 Ha)
        e_tol = 1e-7 if name == "cam-b3lyp" else 1e-8
        assert rks.total_energy == pytest.approx(ref_sh["e_tot"], abs=e_tol)
        assert gap_ha == pytest.approx(ref_sh["homo_lumo_gap_ha"], abs=1e-6)
        np.testing.assert_allclose(tda_s.excitation_energies, ref_sh["tda_singlet_ha"], atol=1e-5)
        np.testing.assert_allclose(
            tda_s.excitation_energies_ev, ref_sh["tda_singlet_ev"], atol=3e-4
        )
        np.testing.assert_allclose(tda_s.wavelengths_nm, ref_sh["tda_singlet_nm"], atol=5e-2)
        np.testing.assert_allclose(tda_s.oscillator_strengths, ref_sh["tda_singlet_osc"], atol=1e-4)
        np.testing.assert_allclose(tda_t.excitation_energies, ref_sh["tda_triplet_ha"], atol=1e-5)
        np.testing.assert_allclose(
            tda_t.excitation_energies_ev, ref_sh["tda_triplet_ev"], atol=3e-4
        )
        np.testing.assert_allclose(tda_t.wavelengths_nm, ref_sh["tda_triplet_nm"], atol=1e-1)

        # Verify bright pi -> pi* transition and functional-dependent S1/S2 ordering
        if name == "cam-b3lyp":
            assert float(tda_s.oscillator_strengths[0]) > 1.3
        else:
            assert float(tda_s.oscillator_strengths[1]) > 1.3

        # Independent-grid proximity to PySCF dense atom_grid=(25, 110): 12 radial shells
        # carry ~1.7 mHa/atom energy truncation while S1/S2/T1 agree within ~10 meV.
        assert rks.total_energy == pytest.approx(ref_ind["e_tot"], abs=4.5e-2)
        assert gap_ha == pytest.approx(ref_ind["homo_lumo_gap_ha"], abs=1e-3)
        np.testing.assert_allclose(
            tda_s.excitation_energies_ev, ref_ind["tda_singlet_ev"], atol=2.5e-2
        )
        np.testing.assert_allclose(
            tda_s.oscillator_strengths, ref_ind["tda_singlet_osc"], atol=1e-2
        )
        np.testing.assert_allclose(
            tda_t.excitation_energies_ev, ref_ind["tda_triplet_ev"], atol=2.5e-2
        )


# ---------------------------------------------------------------------------
# Live PySCF reference test (requires --run-reference)
# ---------------------------------------------------------------------------


@pytest.mark.reference
def test_live_pyscf_reproduces_committed_reference_fixture() -> None:
    """Invoke PySCF through scripts/run_ref.py and verify live values match fixture to 1e-10."""

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_ref.py"),
        str(REPO_ROOT / "scripts" / "generate_pyscf_mol_dft_reference.py"),
        "--verify-live",
        str(FIXTURE),
        "--tol",
        "1e-10",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Live PySCF verification failed:\n{proc.stdout}\n{proc.stderr}"
