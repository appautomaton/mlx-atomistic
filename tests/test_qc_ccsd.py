"""Unit and PySCF 2.15.1 reference tests for closed-shell RI-CCSD and RI-CCSD(T)."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc._ccsd_triples as _ccsd_triples
import mlx_atomistic.qc.ccsd as _ccsd_mod
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RHFResult,
    RIIntegrals,
    RIMP2Config,
    build_ri_integrals,
    load_basis,
    run_rhf,
    run_rimp2,
)
from mlx_atomistic.qc.ccsd import (
    RICCSDConfig,
    RICCSDResult,
    compute_riccsd_triples,
    run_riccsd,
)
from mlx_atomistic.qc.rhf import _build_exchange_half

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "qc" / "h2o_sto3g_ri.npz"

_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)
_TIGHT_CCSD_CFG = RICCSDConfig(
    include_triples=True,
    energy_tol=1e-12,
    amplitude_tol=1e-10,
)

_H2_ATOMS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
_LIH_ATOMS = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 3.015))]
_H2O_ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43042809, 1.10715266)),
    ("H", (0.0, -1.43042809, 1.10715266)),
]
_NH3_ATOMS = [
    ("N", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.77, 0.72)),
    ("H", (1.533, -0.885, 0.72)),
    ("H", (-1.533, -0.885, 0.72)),
]
_CO_ATOMS = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.132))]
_H2S_ATOMS = [
    ("S", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.81, 1.75)),
    ("H", (0.0, -1.81, 1.75)),
]


def _make_system(atoms: list[tuple[str, tuple[float, float, float]]]) -> MolecularSystem:
    symbols = [a[0] for a in atoms]
    positions = np.array([a[1] for a in atoms], dtype=np.float64)
    return MolecularSystem.from_positions(symbols, positions, unit="bohr")


def _load_h2o_fixture() -> tuple[MolecularSystem, RIIntegrals]:
    assert FIXTURE_PATH.is_file()
    with np.load(FIXTURE_PATH, allow_pickle=False) as data:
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
    return system, integrals


def _exact_two_electron_singlet_fci(
    rhf: RHFResult,
    integrals: RIIntegrals,
) -> float:
    """Exact 2-electron singlet Full CI total energy in the RI Hamiltonian."""

    assert rhf.n_occ == 1
    c_mo = rhf.mo_coefficients
    n_mo = rhf.n_mo
    h_mo = c_mo.T @ (integrals.kinetic + integrals.nuclear) @ c_mo
    b_mo = np.einsum("puv,ui,vj->pij", integrals.b_tensor, c_mo, c_mo, optimize=True)
    eri = np.einsum("pij,pkl->ijkl", b_mo, b_mo, optimize=True)

    # Basis of spatial singlet 2-electron configurations: (p <= q), normalized.
    pairs = [(p, q) for p in range(n_mo) for q in range(p, n_mo)]
    n_det = len(pairs)
    h_ci = np.zeros((n_det, n_det), dtype=np.float64)
    for idx_i, (p, q) in enumerate(pairs):
        norm_i = 1.0 if p == q else np.sqrt(0.5)
        bra_terms = [(p, q, 1.0)] if p == q else [(p, q, 1.0), (q, p, 1.0)]
        for idx_j in range(idx_i, n_det):
            r, s = pairs[idx_j]
            norm_j = 1.0 if r == s else np.sqrt(0.5)
            ket_terms = [(r, s, 1.0)] if r == s else [(r, s, 1.0), (s, r, 1.0)]
            val = 0.0
            for a, b, wa in bra_terms:
                for c, d, wb in ket_terms:
                    h_elem = eri[a, c, b, d]
                    if b == d:
                        h_elem += h_mo[a, c]
                    if a == c:
                        h_elem += h_mo[b, d]
                    val += wa * wb * h_elem
            val *= norm_i * norm_j
            h_ci[idx_i, idx_j] = val
            h_ci[idx_j, idx_i] = val
    evals = scipy.linalg.eigvalsh(h_ci)
    return float(evals[0]) + integrals.nuclear_repulsion_energy


def _build_non_brillouin_rhf(
    rhf: RHFResult,
    integrals: RIIntegrals,
    *,
    n_frozen: int = 1,
    seed: int = 99,
    mix_scale: float = 0.03,
) -> tuple[RHFResult, float]:
    """Construct a valid semicanonical non-Brillouin determinant with f_ov != 0."""

    rng = np.random.default_rng(seed)
    n_mo = rhf.n_mo
    n_occ = rhf.n_occ
    k_mat = np.zeros((n_mo, n_mo), dtype=np.float64)
    mix = mix_scale * rng.standard_normal((n_occ - n_frozen, n_mo - n_occ))
    k_mat[n_frozen:n_occ, n_occ:] = mix
    k_mat[n_occ:, n_frozen:n_occ] = -mix.T
    c_nb = rhf.mo_coefficients @ scipy.linalg.expm(k_mat)
    c_occ_nb = c_nb[:, :n_occ]
    d_nb = 2.0 * (c_occ_nb @ c_occ_nb.T)

    h_core = integrals.kinetic + integrals.nuclear
    v_p = np.einsum("puv,uv->p", integrals.b_tensor, d_nb, optimize=True)
    j_mat = np.einsum("p,puv->uv", v_p, integrals.b_tensor, optimize=True)
    k_half, _ = _build_exchange_half(
        integrals.b_tensor,
        c_occ_nb,
        p_blk=64,
        config=RHFConfig(),
    )
    f_nb = h_core + j_mat - k_half
    f_nb = 0.5 * f_nb + 0.5 * f_nb.T

    # Semicanonicalize active occ and vir blocks while preserving nonzero f_ov.
    f_oo = c_nb[:, n_frozen:n_occ].T @ f_nb @ c_nb[:, n_frozen:n_occ]
    f_vv = c_nb[:, n_occ:].T @ f_nb @ c_nb[:, n_occ:]
    _, u_o = scipy.linalg.eigh(0.5 * f_oo + 0.5 * f_oo.T)
    _, u_v = scipy.linalg.eigh(0.5 * f_vv + 0.5 * f_vv.T)
    c_nb[:, n_frozen:n_occ] = c_nb[:, n_frozen:n_occ] @ u_o
    c_nb[:, n_occ:] = c_nb[:, n_occ:] @ u_v

    f_ov = c_nb[:, n_frozen:n_occ].T @ f_nb @ c_nb[:, n_occ:]
    max_fov = float(np.max(np.abs(f_ov)))
    e_elec = 0.5 * float(np.sum(d_nb * (h_core + f_nb)))
    e_tot = e_elec + integrals.nuclear_repulsion_energy
    eps_nb = np.diag(c_nb.T @ f_nb @ c_nb)
    rhf_nb = RHFResult(
        converged=True,
        iterations=1,
        total_energy=e_tot,
        electronic_energy=e_elec,
        nuclear_repulsion_energy=integrals.nuclear_repulsion_energy,
        orbital_energies=eps_nb,
        mo_coefficients=c_nb,
        density_matrix=d_nb,
        overlap_matrix=integrals.overlap,
        fock_matrix=f_nb,
        n_occ=n_occ,
        n_mo=n_mo,
        backend_used="cpu",
        gemm_info=(),
        max_diis_error=max_fov,
    )
    return rhf_nb, max_fov


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.scf"),
        importlib.import_module("pyscf.cc"),
    )


def test_h2_two_electron_exact_fci_limit_and_t2_symmetry() -> None:
    """RI-CCSD matches exact 2-electron Full CI, E_(T) vanishes, and t2 is symmetric."""

    for basis, r_bohr in (("sto-3g", 1.4), ("def2-svp", 1.4), ("def2-svp", 2.5)):
        sys = MolecularSystem.from_positions(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, r_bohr]])
        ri = build_ri_integrals(sys, basis, aux_basis="def2-svp-jkfit")
        rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
        res = run_riccsd(rhf, ri, config=_TIGHT_CCSD_CFG)
        e_fci = _exact_two_electron_singlet_fci(rhf, ri)

        assert res.converged
        assert abs(res.total_energy - e_fci) <= 1e-12
        assert res.triples_energy == 0.0
        assert compute_riccsd_triples(res, rhf, ri, system=sys) == 0.0
        np.testing.assert_allclose(res.t2, res.t2.transpose(1, 0, 3, 2), rtol=0.0, atol=1e-13)
        expected_t1_diag = float(np.linalg.norm(res.t1) / np.sqrt(2.0 * res.n_occ_active))
        assert abs(res.t1_diagnostic - expected_t1_diag) <= 1e-15


def test_lih_two_active_orbitals_nonzero_triples_vs_one_active_orbital_zero() -> None:
    """LiH with 2 active occupied orbitals has nonzero E_(T) while 1 active orbital gives 0.0."""

    lih = _make_system(_LIH_ATOMS)
    ri = build_ri_integrals(lih, "sto-3g", aux_basis="def2-svp-jkfit", aux_basis_mp2="def2-svp-ri")
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)

    # All-electron LiH: n_occ_active == 2 -> aab/abb triples give nonzero E_(T).
    res_ae = run_riccsd(rhf, ri, config=_TIGHT_CCSD_CFG)
    assert res_ae.converged
    assert res_ae.n_occ_active == 2
    assert res_ae.triples_energy is not None
    assert res_ae.triples_energy < -1e-6
    assert abs(compute_riccsd_triples(res_ae, rhf, ri, system=lih) - res_ae.triples_energy) == 0.0

    # PySCF chemcore freezes 0 orbitals on Li (Z=3), so frozen_core=True matches AE.
    res_chemcore = run_riccsd(
        rhf,
        ri,
        system=lih,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    assert res_chemcore.n_frozen == 0
    assert abs(res_chemcore.total_energy - res_ae.total_energy) <= 1e-15

    # Freezing Li 1s explicitly leaves n_occ_active == 1 (2 active electrons) -> exact E_(T) == 0.
    res_fc1 = run_riccsd(rhf, ri, config=replace(_TIGHT_CCSD_CFG, n_frozen=1))
    assert res_fc1.converged
    assert res_fc1.n_frozen == 1
    assert res_fc1.n_occ_active == 1
    assert res_fc1.triples_energy == 0.0
    assert compute_riccsd_triples(res_fc1, rhf, ri) == 0.0


def test_h2o_fixture_mp2_match_invariance_and_size_extensivity() -> None:
    """Verify fixture MP2 agreement, translation/SO(3) invariance, and size-extensivity."""

    sys_fix, ri_fix = _load_h2o_fixture()
    rhf_fix = run_rhf(ri_fix, config=_TIGHT_RHF_CFG)

    for fc in (False, True):
        mp2 = run_rimp2(rhf_fix, ri_fix, system=sys_fix, config=RIMP2Config(frozen_core=fc))
        ccsd = run_riccsd(
            rhf_fix,
            ri_fix,
            system=sys_fix if fc else None,
            config=replace(_TIGHT_CCSD_CFG, frozen_core=fc),
        )
        assert ccsd.converged
        assert abs(ccsd.mp2_energy - mp2.correlation_energy) <= 1e-13
        assert ccsd.triples_energy is not None
        assert abs(
            ccsd.total_energy - (ccsd.rhf_energy + ccsd.correlation_energy + ccsd.triples_energy)
        ) <= 1e-15
        e_t_sep = compute_riccsd_triples(ccsd, rhf_fix, ri_fix, system=sys_fix)
        assert abs(e_t_sep - ccsd.triples_energy) <= 1e-15
        np.testing.assert_allclose(ccsd.t2, ccsd.t2.transpose(1, 0, 3, 2), rtol=0.0, atol=1e-13)

    # Translational + SO(3) rotational invariance of RI-CCSD and RI-CCSD(T).
    h2o = _make_system(_H2O_ATOMS)
    ri_base = build_ri_integrals(h2o, "sto-3g", aux_basis="def2-svp-jkfit")
    res_base = run_riccsd(run_rhf(ri_base, config=_TIGHT_RHF_CFG), ri_base, config=_TIGHT_CCSD_CFG)

    rng = np.random.default_rng(2025)
    q_mat, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    shift = np.array([3.2, -1.7, 5.4], dtype=np.float64)
    h2o_rot = MolecularSystem.from_positions(
        h2o.symbols,
        h2o.positions_bohr @ q_mat.T + shift,
        unit="bohr",
    )
    ri_rot = build_ri_integrals(h2o_rot, "sto-3g", aux_basis="def2-svp-jkfit")
    res_rot = run_riccsd(run_rhf(ri_rot, config=_TIGHT_RHF_CFG), ri_rot, config=_TIGHT_CCSD_CFG)
    assert abs(res_rot.correlation_energy - res_base.correlation_energy) <= 1e-11
    assert res_base.triples_energy is not None and res_rot.triples_energy is not None
    assert abs(res_rot.triples_energy - res_base.triples_energy) <= 1e-11

    # Size-extensivity: exact block-diagonal non-interacting H2 + H2 (zero RI
    # cross-metric coupling) plus real-space separated dimers at 50 and 500 bohr.
    h2_mono = _make_system(_H2_ATOMS)
    ri_mono = build_ri_integrals(h2_mono, "sto-3g", aux_basis="def2-tzvp-ri")
    res_mono = run_riccsd(run_rhf(ri_mono, config=_TIGHT_RHF_CFG), ri_mono, config=_TIGHT_CCSD_CFG)

    na, n_aux = ri_mono.n_ao, ri_mono.n_aux
    z_ao = np.zeros((na, na), dtype=np.float64)
    b_blk = np.zeros((2 * n_aux, 2 * na, 2 * na), dtype=np.float64)
    b_blk[:n_aux, :na, :na] = ri_mono.b_tensor
    b_blk[n_aux:, na:, na:] = ri_mono.b_tensor
    ri_blk = RIIntegrals(
        overlap=np.block([[ri_mono.overlap, z_ao], [z_ao, ri_mono.overlap]]),
        kinetic=np.block([[ri_mono.kinetic, z_ao], [z_ao, ri_mono.kinetic]]),
        nuclear=np.block([[ri_mono.nuclear, z_ao], [z_ao, ri_mono.nuclear]]),
        b_tensor=b_blk,
        nuclear_repulsion_energy=2.0 * ri_mono.nuclear_repulsion_energy,
        n_electrons=4,
    )
    res_blk = run_riccsd(run_rhf(ri_blk, config=_TIGHT_RHF_CFG), ri_blk, config=_TIGHT_CCSD_CFG)
    assert res_blk.converged and res_blk.n_occ_active == 2
    assert abs(res_blk.correlation_energy - 2.0 * res_mono.correlation_energy) <= 1e-13
    assert res_blk.triples_energy is not None
    assert abs(res_blk.triples_energy) <= 1e-15

    for sep_bohr, ccsd_tol in ((50.0, 1e-9), (500.0, 1e-10)):
        dimer_atoms = [
            ("H", (0.0, 0.0, 0.0)),
            ("H", (0.0, 0.0, 1.4)),
            ("H", (sep_bohr, 0.0, 0.0)),
            ("H", (sep_bohr, 0.0, 1.4)),
        ]
        h2_dimer = _make_system(dimer_atoms)
        ri_dimer = build_ri_integrals(h2_dimer, "sto-3g", aux_basis="def2-tzvp-ri")
        res_dimer = run_riccsd(
            run_rhf(ri_dimer, config=_TIGHT_RHF_CFG),
            ri_dimer,
            config=_TIGHT_CCSD_CFG,
        )
        assert res_dimer.converged and res_dimer.n_occ_active == 2
        assert abs(res_dimer.correlation_energy - 2.0 * res_mono.correlation_energy) <= ccsd_tol
        assert res_dimer.triples_energy is not None
        assert abs(res_dimer.triples_energy) <= 1e-15


def test_split_aux_noncanonical_chunked_paths_and_damping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify split-aux, rotated MOs, non-Brillouin f_ov, chunked memory paths, and damping."""

    h2o = _make_system(_H2O_ATOMS)
    ri_split = build_ri_integrals(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf = run_rhf(ri_split, config=_TIGHT_RHF_CFG)

    # Split-aux must use b_tensor_mp2 rather than b_tensor.
    res_fc_split = run_riccsd(
        rhf,
        ri_split,
        system=h2o,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    res_fc_jk = run_riccsd(
        rhf,
        b_tensor=ri_split.b_tensor,
        system=h2o,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    assert res_fc_split.converged and res_fc_jk.converged
    assert abs(res_fc_split.correlation_energy - res_fc_jk.correlation_energy) > 1e-6
    mp2_fc = run_rimp2(rhf, ri_split, system=h2o, config=RIMP2Config(frozen_core=True))
    assert abs(res_fc_split.mp2_energy - mp2_fc.correlation_energy) <= 1e-13

    # Active occ-occ and vir-vir MO rotations must leave MP2, CCSD, and (T) invariant.
    rng = np.random.default_rng(42)
    n_o = rhf.n_occ - 1
    n_v = rhf.n_mo - rhf.n_occ
    u_o, _ = scipy.linalg.qr(rng.standard_normal((n_o, n_o)))
    u_v, _ = scipy.linalg.qr(rng.standard_normal((n_v, n_v)))
    c_rot = rhf.mo_coefficients.copy()
    c_rot[:, 1 : rhf.n_occ] = c_rot[:, 1 : rhf.n_occ] @ u_o
    c_rot[:, rhf.n_occ :] = c_rot[:, rhf.n_occ :] @ u_v
    rhf_rot = replace(rhf, mo_coefficients=c_rot)

    res_rot = run_riccsd(
        rhf_rot,
        ri_split,
        system=h2o,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    assert res_rot.converged
    assert abs(res_rot.mp2_energy - res_fc_split.mp2_energy) <= 1e-12
    assert abs(res_rot.correlation_energy - res_fc_split.correlation_energy) <= 1e-12
    assert res_rot.triples_energy is not None and res_fc_split.triples_energy is not None
    assert abs(res_rot.triples_energy - res_fc_split.triples_energy) <= 1e-12

    # Non-Brillouin determinant with large f_ov != 0 converges cleanly and includes f_ov in (T).
    rhf_nb, max_fov = _build_non_brillouin_rhf(rhf, ri_split, n_frozen=1)
    assert max_fov > 0.1
    res_nb = run_riccsd(
        rhf_nb,
        ri_split,
        system=h2o,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    assert res_nb.converged
    assert res_nb.triples_energy is not None
    assert np.isfinite(res_nb.total_energy)

    # Chunked VVVV ladder (b_blk=1) and LRU ovvv triples cache must match unchunked paths.
    monkeypatch.setattr(_ccsd_mod, "_CCSD_VVVV_SCRATCH_CAP_BYTES", 1)
    monkeypatch.setattr(_ccsd_triples, "_TRIPLES_OVVV_CAP_BYTES", 1)
    res_chunked = run_riccsd(
        rhf,
        ri_split,
        system=h2o,
        config=replace(_TIGHT_CCSD_CFG, frozen_core=True),
    )
    assert abs(res_chunked.correlation_energy - res_fc_split.correlation_energy) <= 1e-14
    assert res_chunked.triples_energy is not None
    assert abs(res_chunked.triples_energy - res_fc_split.triples_energy) <= 1e-14

    # DIIS disabled and damping enabled on small H2O/sto-3g converge to same energy.
    sys_fix, ri_fix = _load_h2o_fixture()
    rhf_fix = run_rhf(ri_fix, config=_TIGHT_RHF_CFG)
    res_diis = run_riccsd(
        rhf_fix,
        ri_fix,
        config=RICCSDConfig(energy_tol=1e-11, amplitude_tol=1e-9),
    )
    res_nodiis = run_riccsd(
        rhf_fix,
        ri_fix,
        config=RICCSDConfig(
            max_iterations=120,
            energy_tol=1e-11,
            amplitude_tol=1e-9,
            diis_space=0,
            damping=0.15,
        ),
    )
    assert res_diis.converged and res_nodiis.converged
    assert abs(res_nodiis.correlation_energy - res_diis.correlation_energy) <= 1e-10
    _ = sys_fix


def test_edge_cases_validation_and_immutability() -> None:
    """Verify zero-active/zero-virtual edge cases, strict contracts, and immutability."""

    # Zero active occupied orbitals (n_frozen == n_occ).
    h2 = _make_system(_H2_ATOMS)
    ri_h2 = build_ri_integrals(h2, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_h2 = run_rhf(ri_h2, config=_TIGHT_RHF_CFG)
    for inc_t in (False, True):
        res_empty = run_riccsd(
            rhf_h2,
            ri_h2,
            config=RICCSDConfig(n_frozen=rhf_h2.n_occ, include_triples=inc_t),
        )
        assert res_empty.converged
        assert res_empty.iterations == 0
        assert res_empty.correlation_energy == 0.0
        assert res_empty.mp2_energy == 0.0
        assert res_empty.triples_energy == (0.0 if inc_t else None)
        assert res_empty.total_energy == rhf_h2.total_energy
        assert res_empty.t1.shape == (0, 1)
        assert res_empty.t2.shape == (0, 0, 1, 1)
        assert not res_empty.t1.flags.writeable
        assert not res_empty.t2.flags.writeable
        assert compute_riccsd_triples(res_empty, rhf_h2, ri_h2) == 0.0

    # Zero virtual orbitals (He / sto-3g).
    he = MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]], unit="bohr")
    ri_he = build_ri_integrals(he, "sto-3g", aux_basis="def2-svp-jkfit")
    rhf_he = run_rhf(ri_he, config=_TIGHT_RHF_CFG)
    res_he = run_riccsd(rhf_he, ri_he, config=RICCSDConfig(include_triples=True))
    assert res_he.converged and res_he.iterations == 0
    assert res_he.n_virt == 0 and res_he.correlation_energy == 0.0 and res_he.triples_energy == 0.0
    assert compute_riccsd_triples(res_he, rhf_he, ri_he, system=he) == 0.0

    # Unconverged CCSD (max_iterations=1) reports converged=False cleanly.
    sys_fix, ri_fix = _load_h2o_fixture()
    rhf_fix = run_rhf(ri_fix, config=_TIGHT_RHF_CFG)
    res_unconv = run_riccsd(rhf_fix, ri_fix, config=RICCSDConfig(max_iterations=1))
    assert not res_unconv.converged
    assert res_unconv.iterations == 1
    assert res_unconv.max_residual > 1e-4

    # Read-only defensive copy and exact value equality on RICCSDResult.
    t1_buf = np.zeros((1, 1), dtype=np.float64)
    t2_buf = np.zeros((1, 1, 1, 1), dtype=np.float64)
    res_a = RICCSDResult(
        converged=True,
        iterations=1,
        rhf_energy=-1.0,
        correlation_energy=-0.02,
        triples_energy=None,
        total_energy=-1.02,
        mp2_energy=-0.01,
        t1=t1_buf,
        t2=t2_buf,
        t1_diagnostic=0.0,
        max_residual=0.0,
        n_frozen=0,
        n_occ_active=1,
        n_virt=1,
    )
    t1_buf[0, 0] = 99.0
    assert res_a.t1[0, 0] == 0.0
    assert not res_a.t1.flags.writeable
    assert not res_a.t2.flags.writeable
    with pytest.raises(ValueError):
        res_a.t1[0, 0] = 1.0
    assert res_a == replace(res_a)
    assert res_a != replace(res_a, total_energy=-1.03)

    # RICCSDConfig validation.
    with pytest.raises(ValueError, match="cannot be combined"):
        RICCSDConfig(n_frozen=1, frozen_core=True)
    for bad_kwargs in (
        {"n_frozen": True},
        {"n_frozen": -1},
        {"frozen_core": 1},
        {"include_triples": 1},
        {"max_iterations": 0},
        {"max_iterations": True},
        {"energy_tol": 0.0},
        {"energy_tol": float("nan")},
        {"energy_tol": 1e-8 + 0j},
        {"amplitude_tol": -1e-8},
        {"amplitude_tol": True},
        {"diis_space": -1},
        {"diis_start": -1},
        {"damping": -0.1},
        {"damping": 1.0},
        {"damping": float("inf")},
    ):
        with pytest.raises(ValueError):
            RICCSDConfig(**bad_kwargs)

    # RICCSDResult scalar/array validation.
    with pytest.raises(ValueError, match="real-valued"):
        replace(res_a, total_energy=-1.0 + 0.0j)
    with pytest.raises(ValueError, match="finite"):
        replace(res_a, correlation_energy=float("nan"))
    with pytest.raises(ValueError, match="t1 must be"):
        replace(res_a, t1=np.zeros((2, 1)))
    with pytest.raises(ValueError, match="real-valued"):
        replace(res_a, t2=np.zeros((1, 1, 1, 1), dtype=np.complex128))

    # Caller contract validation on run_riccsd and compute_riccsd_triples.
    with pytest.raises(ValueError, match="converged RHFResult"):
        run_riccsd(replace(rhf_fix, converged=False), ri_fix)
    with pytest.raises(ValueError, match="system must be provided"):
        run_riccsd(rhf_fix, ri_fix, config=RICCSDConfig(frozen_core=True))
    with pytest.raises(ValueError, match="either integrals or b_tensor"):
        run_riccsd(rhf_fix)
    with pytest.raises(ValueError, match="n_frozen"):
        run_riccsd(rhf_fix, ri_fix, config=RICCSDConfig(n_frozen=rhf_fix.n_occ + 1))
    with pytest.raises(ValueError, match="orthonormal"):
        run_riccsd(replace(rhf_fix, mo_coefficients=2.0 * rhf_fix.mo_coefficients), ri_fix)
    with pytest.raises(ValueError, match="overlap"):
        bad_ri = RIIntegrals(
            overlap=ri_fix.overlap + 1e-3 * np.eye(ri_fix.n_ao),
            kinetic=ri_fix.kinetic,
            nuclear=ri_fix.nuclear,
            b_tensor=ri_fix.b_tensor,
            nuclear_repulsion_energy=ri_fix.nuclear_repulsion_energy,
            n_electrons=ri_fix.n_electrons,
        )
        run_riccsd(rhf_fix, bad_ri)
    with pytest.raises(ValueError, match="strictly positive"):
        run_riccsd(replace(rhf_fix, fock_matrix=-rhf_fix.fock_matrix), ri_fix)

    # compute_riccsd_triples rejects mismatched partitions and asymmetric t2.
    res_fix = run_riccsd(rhf_fix, ri_fix, config=RICCSDConfig(energy_tol=1e-10, amplitude_tol=1e-8))
    bad_t2 = res_fix.t2.copy()
    bad_t2[0, 1, 0, 1] += 1e-2
    with pytest.raises(ValueError, match="pair symmetry"):
        compute_riccsd_triples(replace(res_fix, t2=bad_t2), rhf_fix, ri_fix, system=sys_fix)
    with pytest.raises(ValueError, match="orbital partition"):
        compute_riccsd_triples(res_a, rhf_fix, ri_fix)


@pytest.mark.reference
@pytest.mark.parametrize(
    ("case_id", "atoms", "basis", "aux_jk", "aux_ri", "n_frozen", "frozen_core", "spherical"),
    [
        ("H2-def2-svp-AE", _H2_ATOMS, "def2-svp", "def2-svp-jkfit", None, 0, False, True),
        ("LiH-sto-3g-AE", _LIH_ATOMS, "sto-3g", "def2-svp-jkfit", "def2-svp-ri", 0, False, True),
        ("LiH-sto-3g-frz1", _LIH_ATOMS, "sto-3g", "def2-svp-jkfit", "def2-svp-ri", 1, False, True),
        ("H2O-sto-3g-AE", _H2O_ATOMS, "sto-3g", "def2-svp-jkfit", None, 0, False, True),
        ("H2O-631gs-sph", _H2O_ATOMS, "6-31g*", "def2-svp-jkfit", "def2-svp-ri", 0, False, True),
        ("H2O-631gs-cart", _H2O_ATOMS, "6-31g*", "def2-svp-jkfit", "def2-svp-ri", 0, False, False),
        ("H2O-def2svp-AE-1aux", _H2O_ATOMS, "def2-svp", "def2-svp-ri", None, 0, False, True),
        (
            "H2O-def2svp-AE-split",
            _H2O_ATOMS,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            0,
            False,
            True,
        ),
        (
            "H2O-def2svp-FC-split",
            _H2O_ATOMS,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            0,
            True,
            True,
        ),
        (
            "NH3-def2svp-FC-split",
            _NH3_ATOMS,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            0,
            True,
            True,
        ),
        (
            "CO-def2svp-FC-split",
            _CO_ATOMS,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            0,
            True,
            True,
        ),
        (
            "H2S-def2svp-FC-split",
            _H2S_ATOMS,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            0,
            True,
            True,
        ),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_pyscf_reference_riccsd_and_triples_parity(
    case_id: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    basis: str,
    aux_jk: str,
    aux_ri: str | None,
    n_frozen: int,
    frozen_core: bool,
    spherical: bool,
) -> None:
    """Match PySCF 2.15.1 DF-CCSD and DF-CCSD(T) to <= 1e-10 Ha across 12 regimes."""

    gto, scf, cc = _load_pyscf_modules()
    sys = _make_system(atoms)
    aux_jk_basis = load_basis(sys, aux_jk, spherical=spherical)
    aux_ri_basis = None if aux_ri is None else load_basis(sys, aux_ri, spherical=spherical)
    ri = build_ri_integrals(
        sys,
        basis,
        aux_basis=aux_jk_basis,
        aux_basis_mp2=aux_ri_basis,
        spherical=spherical,
    )
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)
    cfg = RICCSDConfig(
        n_frozen=n_frozen,
        frozen_core=frozen_core,
        include_triples=True,
        energy_tol=1e-12,
        amplitude_tol=1e-10,
    )
    res = run_riccsd(rhf, ri, system=sys if frozen_core else None, config=cfg)
    e_t_sep = compute_riccsd_triples(res, rhf, ri, system=sys)

    mol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        cart=not spherical,
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=aux_jk)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 150
    mf.kernel()
    assert mf.converged

    mycc = cc.CCSD(mf, frozen=res.n_frozen).density_fit(auxbasis=aux_ri or aux_jk)
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-10
    mycc.max_cycle = 100
    e_ccsd_ref, _, _ = mycc.kernel()
    assert mycc.converged
    e_t_ref = float(mycc.ccsd_t())

    assert res.converged, f"{case_id} did not converge"
    assert res.triples_energy is not None
    assert abs(res.rhf_energy - float(mf.e_tot)) <= 1e-10
    assert abs(res.correlation_energy - float(e_ccsd_ref)) <= 1e-10
    assert abs(res.triples_energy - e_t_ref) <= 1e-10
    assert abs(e_t_sep - res.triples_energy) <= 1e-15


@pytest.mark.reference
def test_pyscf_reference_noncanonical_and_nonbrillouin_parity() -> None:
    """Match PySCF 2.15.1 on rotated non-canonical MOs and non-Brillouin f_ov != 0."""

    gto, scf, cc = _load_pyscf_modules()
    sys = _make_system(_H2O_ATOMS)
    ri = build_ri_integrals(
        sys,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf = run_rhf(ri, config=_TIGHT_RHF_CFG)

    # 1. Rotated non-canonical active occ/vir MOs match canonical PySCF DF-CCSD(T).
    rng = np.random.default_rng(17)
    n_o = rhf.n_occ - 1
    n_v = rhf.n_mo - rhf.n_occ
    u_o, _ = scipy.linalg.qr(rng.standard_normal((n_o, n_o)))
    u_v, _ = scipy.linalg.qr(rng.standard_normal((n_v, n_v)))
    c_rot = rhf.mo_coefficients.copy()
    c_rot[:, 1 : rhf.n_occ] = c_rot[:, 1 : rhf.n_occ] @ u_o
    c_rot[:, rhf.n_occ :] = c_rot[:, rhf.n_occ :] @ u_v
    rhf_rot = replace(rhf, mo_coefficients=c_rot)

    cfg = RICCSDConfig(
        frozen_core=True,
        include_triples=True,
        energy_tol=1e-12,
        amplitude_tol=1e-10,
    )
    res_rot = run_riccsd(rhf_rot, ri, system=sys, config=cfg)

    mol = gto.M(atom=_H2O_ATOMS, basis="def2-svp", unit="Bohr", verbose=0)
    mf = scf.RHF(mol).density_fit(auxbasis="def2-svp-jkfit")
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 150
    mf.kernel()
    mycc_can = cc.CCSD(mf, frozen=1).density_fit(auxbasis="def2-svp-ri")
    mycc_can.conv_tol = 1e-12
    mycc_can.conv_tol_normt = 1e-10
    mycc_can.max_cycle = 100
    e_ccsd_can, _, _ = mycc_can.kernel()
    assert mycc_can.converged
    e_t_can = float(mycc_can.ccsd_t())

    assert res_rot.converged and res_rot.triples_energy is not None
    assert abs(res_rot.correlation_energy - float(e_ccsd_can)) <= 1e-10
    assert abs(res_rot.triples_energy - e_t_can) <= 1e-10

    # 2. Non-Brillouin determinant (max |f_ov| > 0.1 Ha) matches PySCF DF-CCSD(T).
    rhf_nb, max_fov = _build_non_brillouin_rhf(rhf, ri, n_frozen=1)
    assert max_fov > 0.1
    res_nb = run_riccsd(rhf_nb, ri, system=sys, config=cfg)

    mf_nb = scf.RHF(mol).density_fit(auxbasis="def2-svp-jkfit")
    mf_nb.mo_coeff = rhf_nb.mo_coefficients
    mf_nb.mo_occ = np.array([2.0] * rhf_nb.n_occ + [0.0] * (rhf_nb.n_mo - rhf_nb.n_occ))
    mf_nb.mo_energy = rhf_nb.orbital_energies
    mycc_nb = cc.CCSD(mf_nb, frozen=1).density_fit(auxbasis="def2-svp-ri")
    mycc_nb.conv_tol = 1e-12
    mycc_nb.conv_tol_normt = 1e-10
    mycc_nb.max_cycle = 100
    e_ccsd_nb, _, _ = mycc_nb.kernel()
    assert mycc_nb.converged
    e_t_nb = float(mycc_nb.ccsd_t())

    assert res_nb.converged and res_nb.triples_energy is not None
    assert abs(res_nb.correlation_energy - float(e_ccsd_nb)) <= 1e-10
    assert abs(res_nb.triples_energy - e_t_nb) <= 1e-10
