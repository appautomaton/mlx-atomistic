"""Unit and PySCF 2.15.1 reference tests for open-shell RI-UHF and RI-UMP2."""

from __future__ import annotations

import importlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import mlx_atomistic.qc.ump2 as _ump2_mod
from mlx_atomistic.qc import (
    MolecularSystem,
    RHFConfig,
    RIIntegrals,
    RIMP2Config,
    RIUMP2Config,
    RIUMP2Result,
    UHFConfig,
    UHFResult,
    build_ri_integrals,
    run_rhf,
    run_rimp2,
    run_riump2,
    run_uhf,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "qc" / "h2o_sto3g_ri.npz"

_TIGHT_UHF_CFG = UHFConfig(
    max_iterations=200,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)
_TIGHT_RHF_CFG = RHFConfig(
    max_iterations=150,
    energy_tol=1e-13,
    density_tol=1e-11,
    grad_tol=1e-11,
)

_H_ATOM = [("H", (0.0, 0.0, 0.0))]
_H2_PLUS_ATOMS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.0))]
_H2_EQ_ATOMS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.4))]
_H2_STRETCH_ATOMS = [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 4.0))]
_O2_ATOMS = [("O", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 2.28))]
_OH_ATOMS = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.83))]
_CH3_ATOMS = [
    ("C", (0.0, 0.0, 0.0)),
    ("H", (0.0, 2.04, 0.0)),
    ("H", (1.7667, -1.02, 0.0)),
    ("H", (-1.7667, -1.02, 0.0)),
]
_H2O_ATOMS = [
    ("O", (0.0, 0.0, 0.0)),
    ("H", (0.0, 1.43042809, 1.10715266)),
    ("H", (0.0, -1.43042809, 1.10715266)),
]
_CU_ATOM = [("Cu", (0.0, 0.0, 0.0))]
_SC_ATOM = [("Sc", (0.0, 0.0, 0.0))]


def _make_system(
    atoms: list[tuple[str, tuple[float, float, float]]],
    *,
    charge: int = 0,
    spin: int = 0,
) -> MolecularSystem:
    symbols = [a[0] for a in atoms]
    positions = np.array([a[1] for a in atoms], dtype=np.float64)
    return MolecularSystem.from_positions(
        symbols,
        positions,
        charge=charge,
        spin=spin,
        unit="bohr",
    )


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


def _load_pyscf_modules():
    pytest.importorskip("pyscf")
    return (
        importlib.import_module("pyscf.gto"),
        importlib.import_module("pyscf.scf"),
        importlib.import_module("pyscf.mp"),
    )


def test_one_electron_and_fully_polarized_exact_regimes() -> None:
    """Verify exact 1-electron (H, H2+) and fully polarized (H2 triplet) UHF and UMP2."""

    # 1. H atom (n_alpha=1, n_beta=0) and H2+ cation (charge=1, spin=1).
    for atoms, charge, basis in (
        (_H_ATOM, 0, "sto-3g"),
        (_H_ATOM, 0, "def2-svp"),
        (_H2_PLUS_ATOMS, 1, "def2-svp"),
    ):
        sys = _make_system(atoms, charge=charge, spin=1)
        ri = build_ri_integrals(sys, basis, aux_basis="def2-svp-jkfit")
        uhf = run_uhf(ri, spin=1, config=_TIGHT_UHF_CFG)
        uhf_auto = run_uhf(sys, basis, aux_basis="def2-svp-jkfit", config=_TIGHT_UHF_CFG)
        assert uhf == uhf_auto
        assert uhf.converged and uhf.iterations == 1
        assert uhf.n_alpha == 1 and uhf.n_beta == 0 and uhf.spin == 1
        assert abs(uhf.s_squared - 0.75) <= 1e-15
        assert abs(uhf.spin_contamination) <= 1e-15
        assert abs(uhf.multiplicity - 2.0) <= 1e-15
        # Exact self-interaction cancellation: E_elec == Tr(P_alpha H_core).
        h_core = ri.kinetic + ri.nuclear
        e_1e = float(np.sum(uhf.density_matrix_alpha * h_core))
        assert abs(uhf.electronic_energy - e_1e) <= 1e-14
        np.testing.assert_array_equal(uhf.density_matrix_beta, np.zeros_like(uhf.overlap_matrix))

        ump2 = run_riump2(uhf, ri, system=sys)
        assert ump2.alpha_alpha_energy == 0.0
        assert ump2.beta_beta_energy == 0.0
        assert ump2.opposite_spin_energy == 0.0
        assert ump2.correlation_energy == 0.0
        assert ump2.total_energy == uhf.total_energy

    # 2. H2 triplet (n_alpha=2, n_beta=0): nonzero E_aa, exact zero E_bb and E_os.
    h2_trip = _make_system(_H2_EQ_ATOMS, spin=2)
    ri_trip = build_ri_integrals(h2_trip, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_trip = run_uhf(ri_trip, spin=2, config=_TIGHT_UHF_CFG)
    assert uhf_trip.converged
    assert uhf_trip.n_alpha == 2 and uhf_trip.n_beta == 0 and uhf_trip.spin == 2
    assert abs(uhf_trip.s_squared - 2.0) <= 1e-15
    assert abs(uhf_trip.spin_contamination) <= 1e-15
    assert abs(uhf_trip.multiplicity - 3.0) <= 1e-15

    ump2_trip = run_riump2(uhf_trip, ri_trip, system=h2_trip)
    assert ump2_trip.alpha_alpha_energy < -1e-4
    assert ump2_trip.beta_beta_energy == 0.0
    assert ump2_trip.opposite_spin_energy == 0.0
    assert ump2_trip.same_spin_energy == ump2_trip.alpha_alpha_energy
    assert ump2_trip.correlation_energy == ump2_trip.alpha_alpha_energy


def test_closed_shell_limit_and_stretched_h2_symmetry_breaking() -> None:
    """Closed-shell UHF/UMP2 matches RHF/RMP2 and mix_homo_lumo breaks H2 symmetry."""

    # 1. Committed H2O/sto-3g fixture: UHF == RHF and UMP2 == RMP2 (AE & FC).
    sys_fix, ri_fix = _load_h2o_fixture()
    rhf_fix = run_rhf(ri_fix, config=_TIGHT_RHF_CFG)
    uhf_fix = run_uhf(ri_fix, spin=0, config=_TIGHT_UHF_CFG)
    assert uhf_fix.converged
    assert abs(uhf_fix.total_energy - rhf_fix.total_energy) <= 1e-13
    assert abs(uhf_fix.s_squared) <= 1e-13
    assert abs(uhf_fix.spin_contamination) <= 1e-13
    assert abs(uhf_fix.multiplicity - 1.0) <= 1e-13
    np.testing.assert_allclose(
        uhf_fix.density_matrix_alpha,
        0.5 * rhf_fix.density_matrix,
        rtol=0.0,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        uhf_fix.density_matrix_alpha,
        uhf_fix.density_matrix_beta,
        rtol=0.0,
        atol=1e-13,
    )

    for fc in (False, True):
        rmp2 = run_rimp2(rhf_fix, ri_fix, system=sys_fix, config=RIMP2Config(frozen_core=fc))
        ump2 = run_riump2(uhf_fix, ri_fix, system=sys_fix, config=RIUMP2Config(frozen_core=fc))
        assert abs(ump2.correlation_energy - rmp2.correlation_energy) <= 1e-13
        assert abs(ump2.same_spin_energy - rmp2.same_spin_energy) <= 1e-13
        assert abs(ump2.opposite_spin_energy - rmp2.opposite_spin_energy) <= 1e-13
        assert abs(ump2.alpha_alpha_energy - ump2.beta_beta_energy) <= 1e-14

    # 2. Split-aux closed-shell H2O/def2-svp matches run_rimp2.
    h2o = _make_system(_H2O_ATOMS, spin=0)
    ri_split = build_ri_integrals(
        h2o,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    rhf_s = run_rhf(ri_split, config=_TIGHT_RHF_CFG)
    uhf_s = run_uhf(ri_split, spin=0, config=_TIGHT_UHF_CFG)
    rmp2_s = run_rimp2(rhf_s, ri_split, system=h2o, config=RIMP2Config(frozen_core=True))
    ump2_s = run_riump2(uhf_s, ri_split, system=h2o, config=RIUMP2Config(frozen_core=True))
    assert abs(ump2_s.correlation_energy - rmp2_s.correlation_energy) <= 1e-12

    # Identical closed-shell orbitals match run_rimp2 to machine precision (<= 1e-14 Ha).
    uhf_from_rhf = UHFResult(
        converged=True,
        iterations=rhf_s.iterations,
        total_energy=rhf_s.total_energy,
        electronic_energy=rhf_s.electronic_energy,
        nuclear_repulsion_energy=rhf_s.nuclear_repulsion_energy,
        mo_energies_alpha=rhf_s.orbital_energies,
        mo_energies_beta=rhf_s.orbital_energies,
        mo_coefficients_alpha=rhf_s.mo_coefficients,
        mo_coefficients_beta=rhf_s.mo_coefficients,
        density_matrix_alpha=0.5 * rhf_s.density_matrix,
        density_matrix_beta=0.5 * rhf_s.density_matrix,
        overlap_matrix=rhf_s.overlap_matrix,
        fock_matrix_alpha=rhf_s.fock_matrix,
        fock_matrix_beta=rhf_s.fock_matrix,
        n_alpha=rhf_s.n_occ,
        n_beta=rhf_s.n_occ,
        n_mo=rhf_s.n_mo,
        spin=0,
        s_squared=0.0,
        spin_contamination=0.0,
        multiplicity=1.0,
        max_diis_error=rhf_s.max_diis_error,
    )
    ump2_exact = run_riump2(
        uhf_from_rhf,
        ri_split,
        system=h2o,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(ump2_exact.correlation_energy - rmp2_s.correlation_energy) <= 1e-14
    assert abs(ump2_exact.same_spin_energy - rmp2_s.same_spin_energy) <= 1e-14
    assert abs(ump2_exact.opposite_spin_energy - rmp2_s.opposite_spin_energy) <= 1e-14

    # 3. Stretched H2 at 4.0 bohr: mix_homo_lumo breaks spin symmetry below RHF.
    h2_str = _make_system(_H2_STRETCH_ATOMS, spin=0)
    ri_str = build_ri_integrals(h2_str, "def2-svp", aux_basis="def2-svp-jkfit")
    rhf_str = run_rhf(ri_str, config=_TIGHT_RHF_CFG)
    uhf_sym = run_uhf(ri_str, spin=0, config=_TIGHT_UHF_CFG)
    uhf_bs = run_uhf(ri_str, spin=0, config=replace(_TIGHT_UHF_CFG, mix_homo_lumo=True))

    assert uhf_sym.converged and uhf_bs.converged
    assert abs(uhf_sym.total_energy - rhf_str.total_energy) <= 1e-12
    assert abs(uhf_sym.s_squared) <= 1e-14
    assert uhf_bs.total_energy < rhf_str.total_energy - 0.05
    assert uhf_bs.s_squared > 0.8
    assert abs(uhf_bs.spin_contamination - uhf_bs.s_squared) <= 1e-15
    assert abs(uhf_bs.multiplicity - np.sqrt(1.0 + 4.0 * uhf_bs.s_squared)) <= 1e-15

    ump2_bs = run_riump2(uhf_bs, ri_str, system=h2_str)
    assert ump2_bs.alpha_alpha_energy == 0.0
    assert ump2_bs.beta_beta_energy == 0.0
    assert ump2_bs.opposite_spin_energy < 0.0


def test_invariance_extensivity_lindep_noncanonical_chunked_and_convergence_aids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SO(3) invariance, extensivity, AO lindep, semicanonicalization, and chunking."""

    # 1. Translation + SO(3) rotational invariance on open-shell OH radical (FC split-aux).
    oh = _make_system(_OH_ATOMS, spin=1)
    ri_oh = build_ri_integrals(
        oh,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    ump2_oh = run_riump2(uhf_oh, ri_oh, system=oh, config=RIUMP2Config(frozen_core=True))

    rng = np.random.default_rng(2026)
    q_mat, _ = scipy.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_mat) < 0.0:
        q_mat[:, 0] *= -1.0
    shift = np.array([2.7, -4.1, 1.9], dtype=np.float64)
    oh_rot = MolecularSystem.from_positions(
        oh.symbols,
        oh.positions_bohr @ q_mat.T + shift,
        spin=1,
        unit="bohr",
    )
    ri_oh_rot = build_ri_integrals(
        oh_rot,
        "def2-svp",
        aux_basis="def2-svp-jkfit",
        aux_basis_mp2="def2-svp-ri",
    )
    uhf_oh_rot = run_uhf(ri_oh_rot, spin=1, config=_TIGHT_UHF_CFG)
    ump2_oh_rot = run_riump2(
        uhf_oh_rot,
        ri_oh_rot,
        system=oh_rot,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(uhf_oh_rot.total_energy - uhf_oh.total_energy) <= 1e-11
    assert abs(uhf_oh_rot.s_squared - uhf_oh.s_squared) <= 1e-11
    assert abs(ump2_oh_rot.correlation_energy - ump2_oh.correlation_energy) <= 1e-11
    assert abs(ump2_oh_rot.same_spin_energy - ump2_oh.same_spin_energy) <= 1e-11
    assert abs(ump2_oh_rot.opposite_spin_energy - ump2_oh.opposite_spin_energy) <= 1e-11

    # 2. Split-aux selects b_tensor_mp2 over b_tensor and explicit b_tensor override works.
    ump2_jk = run_riump2(
        uhf_oh,
        b_tensor=ri_oh.b_tensor,
        system=oh,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(ump2_oh.correlation_energy - ump2_jk.correlation_energy) > 1e-6

    # Slightly asymmetric explicit b_tensor exercises symmetrize_chunks=True.
    asym_noise = 1e-12 * rng.standard_normal(ri_oh.b_tensor_mp2.shape)
    b_asym = ri_oh.b_tensor_mp2 + (asym_noise - asym_noise.transpose(0, 2, 1))
    ump2_asym = run_riump2(
        uhf_oh,
        b_tensor=b_asym,
        system=oh,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(ump2_asym.correlation_energy - ump2_oh.correlation_energy) <= 1e-11

    # 3. Non-canonical rotated active alpha/beta MOs: semicanonicalization preserves UMP2.
    n_frz = 1
    n_oa = uhf_oh.n_alpha - n_frz
    n_ob = uhf_oh.n_beta - n_frz
    n_va = uhf_oh.n_mo - uhf_oh.n_alpha
    n_vb = uhf_oh.n_mo - uhf_oh.n_beta
    u_oa, _ = scipy.linalg.qr(rng.standard_normal((n_oa, n_oa)))
    u_va, _ = scipy.linalg.qr(rng.standard_normal((n_va, n_va)))
    u_ob, _ = scipy.linalg.qr(rng.standard_normal((n_ob, n_ob)))
    u_vb, _ = scipy.linalg.qr(rng.standard_normal((n_vb, n_vb)))
    ca_rot = uhf_oh.mo_coefficients_alpha.copy()
    cb_rot = uhf_oh.mo_coefficients_beta.copy()
    ca_rot[:, n_frz : uhf_oh.n_alpha] = ca_rot[:, n_frz : uhf_oh.n_alpha] @ u_oa
    ca_rot[:, uhf_oh.n_alpha :] = ca_rot[:, uhf_oh.n_alpha :] @ u_va
    cb_rot[:, n_frz : uhf_oh.n_beta] = cb_rot[:, n_frz : uhf_oh.n_beta] @ u_ob
    cb_rot[:, uhf_oh.n_beta :] = cb_rot[:, uhf_oh.n_beta :] @ u_vb
    uhf_rot_mo = replace(
        uhf_oh,
        mo_coefficients_alpha=ca_rot,
        mo_coefficients_beta=cb_rot,
    )
    ump2_rot_mo = run_riump2(
        uhf_rot_mo,
        ri_oh,
        system=oh,
        config=RIUMP2Config(frozen_core=True),
    )
    assert abs(ump2_rot_mo.alpha_alpha_energy - ump2_oh.alpha_alpha_energy) <= 1e-13
    assert abs(ump2_rot_mo.beta_beta_energy - ump2_oh.beta_beta_energy) <= 1e-13
    assert abs(ump2_rot_mo.opposite_spin_energy - ump2_oh.opposite_spin_energy) <= 1e-13

    # 4. Chunked transform and tile paths (block_size=1 + tiny memory caps) match unchunked.
    with monkeypatch.context() as mp:
        mp.setattr(_ump2_mod, "_UMP2_HALF_TRANSFORM_CAP_BYTES", 1)
        mp.setattr(_ump2_mod, "_UMP2_TILE_CAP_BYTES", 1)
        ump2_chunk = run_riump2(
            uhf_oh,
            ri_oh,
            system=oh,
            config=RIUMP2Config(frozen_core=True, block_size=1),
        )
    assert abs(ump2_chunk.alpha_alpha_energy - ump2_oh.alpha_alpha_energy) <= 1e-14
    assert abs(ump2_chunk.beta_beta_energy - ump2_oh.beta_beta_energy) <= 1e-14
    assert abs(ump2_chunk.opposite_spin_energy - ump2_oh.opposite_spin_energy) <= 1e-14

    # 5. Exact block-diagonal size-extensivity on two non-interacting doublets (triplet).
    def _block_diag_dimer(ri_mono: RIIntegrals) -> RIIntegrals:
        n_ao_m, n_aux_m = ri_mono.n_ao, ri_mono.n_aux
        zeros_ao = np.zeros((n_ao_m, n_ao_m), dtype=np.float64)
        b_pair = np.zeros((2 * n_aux_m, 2 * n_ao_m, 2 * n_ao_m), dtype=np.float64)
        b_pair[:n_aux_m, :n_ao_m, :n_ao_m] = ri_mono.b_tensor
        b_pair[n_aux_m:, n_ao_m:, n_ao_m:] = ri_mono.b_tensor
        return RIIntegrals(
            overlap=np.block([[ri_mono.overlap, zeros_ao], [zeros_ao, ri_mono.overlap]]),
            kinetic=np.block([[ri_mono.kinetic, zeros_ao], [zeros_ao, ri_mono.kinetic]]),
            nuclear=np.block([[ri_mono.nuclear, zeros_ao], [zeros_ao, ri_mono.nuclear]]),
            b_tensor=b_pair,
            nuclear_repulsion_energy=2.0 * ri_mono.nuclear_repulsion_energy,
            n_electrons=2 * ri_mono.n_electrons,
        )

    # 5a. Unseeded dimer on bent NH2 (^2 B1), which has a non-degenerate SOMO so
    # both monomer subspaces stay uniquely occupied under any LAPACK tie-breaking.
    half_angle = np.deg2rad(103.3 / 2.0)
    r_nh = 1.024
    nh2 = MolecularSystem.from_positions(
        ["N", "H", "H"],
        [
            [0.0, 0.0, 0.0],
            [0.0, r_nh * np.sin(half_angle), r_nh * np.cos(half_angle)],
            [0.0, -r_nh * np.sin(half_angle), r_nh * np.cos(half_angle)],
        ],
        unit="angstrom",
        spin=1,
    )
    ri_nh2 = build_ri_integrals(nh2, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_nh2 = run_uhf(ri_nh2, spin=1, config=_TIGHT_UHF_CFG)
    ump2_nh2 = run_riump2(uhf_nh2, ri_nh2, system=nh2, config=RIUMP2Config(frozen_core=True))
    ri_nh2_dim = _block_diag_dimer(ri_nh2)
    uhf_nh2_dim = run_uhf(ri_nh2_dim, spin=2, config=_TIGHT_UHF_CFG)
    ump2_nh2_dim = run_riump2(uhf_nh2_dim, ri_nh2_dim, config=RIUMP2Config(n_frozen=2))
    assert uhf_nh2.converged and uhf_nh2_dim.converged
    assert abs(uhf_nh2_dim.total_energy - 2.0 * uhf_nh2.total_energy) <= 1e-12
    assert abs(uhf_nh2_dim.spin_contamination - 2.0 * uhf_nh2.spin_contamination) <= 1e-12
    assert abs(ump2_nh2_dim.correlation_energy - 2.0 * ump2_nh2.correlation_energy) <= 1e-12

    # 5b. Degenerate OH (^2 Pi) dimer seeded with the block-diagonal monomer density
    # so the 4-fold pi frontier degeneracy resolves deterministically across BLAS builds.
    ri_oh_min = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_m = run_uhf(ri_oh_min, spin=1, config=_TIGHT_UHF_CFG)
    ump2_m = run_riump2(uhf_m, ri_oh_min, system=oh, config=RIUMP2Config(frozen_core=True))
    na, n_aux = ri_oh_min.n_ao, ri_oh_min.n_aux
    ri_dim = _block_diag_dimer(ri_oh_min)
    p_a_dim = scipy.linalg.block_diag(uhf_m.density_matrix_alpha, uhf_m.density_matrix_alpha)
    p_b_dim = scipy.linalg.block_diag(uhf_m.density_matrix_beta, uhf_m.density_matrix_beta)
    uhf_dim = run_uhf(
        ri_dim,
        spin=2,
        initial_density=(p_a_dim, p_b_dim),
        config=_TIGHT_UHF_CFG,
    )
    ump2_dim = run_riump2(uhf_dim, ri_dim, config=RIUMP2Config(n_frozen=2))
    assert uhf_dim.converged
    assert abs(uhf_dim.total_energy - 2.0 * uhf_m.total_energy) <= 1e-12
    assert abs(uhf_dim.spin_contamination - 2.0 * uhf_m.spin_contamination) <= 1e-12
    assert abs(ump2_dim.correlation_energy - 2.0 * ump2_m.correlation_energy) <= 1e-12

    # 6. AO linear dependence (n_mo < n_ao): pad OH/sto-3g with a duplicate AO row/col.
    s_ld = np.zeros((na + 1, na + 1), dtype=np.float64)
    t_ld = np.zeros((na + 1, na + 1), dtype=np.float64)
    v_ld = np.zeros((na + 1, na + 1), dtype=np.float64)
    b_ld = np.zeros((n_aux, na + 1, na + 1), dtype=np.float64)
    mat_pairs = (
        (s_ld, ri_oh_min.overlap),
        (t_ld, ri_oh_min.kinetic),
        (v_ld, ri_oh_min.nuclear),
    )
    for dst, src in mat_pairs:
        dst[:na, :na] = src
        dst[na, :na] = src[0, :]
        dst[:na, na] = src[:, 0]
        dst[na, na] = src[0, 0]
    b_ld[:, :na, :na] = ri_oh_min.b_tensor
    b_ld[:, na, :na] = ri_oh_min.b_tensor[:, 0, :]
    b_ld[:, :na, na] = ri_oh_min.b_tensor[:, :, 0]
    b_ld[:, na, na] = ri_oh_min.b_tensor[:, 0, 0]
    ri_ld = RIIntegrals(
        overlap=s_ld,
        kinetic=t_ld,
        nuclear=v_ld,
        b_tensor=b_ld,
        nuclear_repulsion_energy=ri_oh_min.nuclear_repulsion_energy,
        n_electrons=ri_oh_min.n_electrons,
    )
    uhf_ld = run_uhf(ri_ld, spin=1, config=replace(_TIGHT_UHF_CFG, lindep_ao=1e-8))
    ump2_ld = run_riump2(uhf_ld, ri_ld, system=oh, config=RIUMP2Config(frozen_core=True))
    assert uhf_ld.converged and uhf_ld.n_mo == na and ri_ld.n_ao == na + 1
    assert abs(uhf_ld.total_energy - uhf_m.total_energy) <= 1e-11
    assert abs(uhf_ld.s_squared - uhf_m.s_squared) <= 1e-11
    assert abs(ump2_ld.correlation_energy - ump2_m.correlation_energy) <= 1e-11

    # 7. Convergence aids: damping, level_shift, diis_space=0, and explicit initial_density.
    base_aid = UHFConfig(max_iterations=200, energy_tol=1e-11, density_tol=1e-9, grad_tol=1e-9)
    for cfg_aid in (
        replace(base_aid, damping=0.25),
        replace(base_aid, level_shift=0.3),
        replace(base_aid, diis_space=0, damping=0.2),
    ):
        uhf_aid = run_uhf(ri_oh_min, spin=1, config=cfg_aid)
        assert uhf_aid.converged
        assert abs(uhf_aid.total_energy - uhf_m.total_energy) <= 1e-10

    uhf_init = run_uhf(
        ri_oh_min,
        spin=1,
        initial_density=(uhf_m.density_matrix_alpha, uhf_m.density_matrix_beta),
        config=_TIGHT_UHF_CFG,
    )
    assert uhf_init.converged and uhf_init.iterations == 1
    assert abs(uhf_init.total_energy - uhf_m.total_energy) <= 1e-13


def test_edge_cases_validation_and_immutability() -> None:
    """Verify edge cases (zero active/virtual), strict validation, and immutability."""

    # Zero virtual orbitals (He / sto-3g): UMP2 == 0.0 cleanly.
    he = MolecularSystem.from_positions(["He"], [[0.0, 0.0, 0.0]], unit="bohr")
    ri_he = build_ri_integrals(he, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_he = run_uhf(ri_he, spin=0, config=_TIGHT_UHF_CFG)
    ump2_he = run_riump2(uhf_he, ri_he, system=he)
    assert uhf_he.converged
    assert ump2_he.n_virt_alpha == 0 and ump2_he.n_virt_beta == 0
    assert ump2_he.correlation_energy == 0.0 and ump2_he.total_energy == uhf_he.total_energy

    # Freeze all beta orbitals on OH/sto-3g (n_frozen == n_beta == 4 -> n_beta_active == 0).
    oh = _make_system(_OH_ATOMS, spin=1)
    ri_oh = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh = run_uhf(ri_oh, spin=1, config=_TIGHT_UHF_CFG)
    ump2_frz_all_b = run_riump2(uhf_oh, ri_oh, config=RIUMP2Config(n_frozen=uhf_oh.n_beta))
    assert ump2_frz_all_b.n_beta_active == 0 and ump2_frz_all_b.n_alpha_active == 1
    assert ump2_frz_all_b.correlation_energy == 0.0

    # Unconverged UHFResult (max_iterations=1) rejected by run_riump2 unless allow_unconverged=True.
    uhf_unconv = run_uhf(ri_oh, spin=1, config=UHFConfig(max_iterations=1))
    assert not uhf_unconv.converged
    with pytest.raises(ValueError, match="converged UHFResult"):
        run_riump2(uhf_unconv, ri_oh)
    ump2_diag = run_riump2(uhf_unconv, ri_oh, config=RIUMP2Config(allow_unconverged=True))
    assert np.isfinite(ump2_diag.correlation_energy)

    # Defensive read-only arrays and exact __eq__ on UHFResult.
    assert not uhf_oh.mo_energies_alpha.flags.writeable
    assert not uhf_oh.mo_energies_beta.flags.writeable
    assert not uhf_oh.mo_coefficients_alpha.flags.writeable
    assert not uhf_oh.mo_coefficients_beta.flags.writeable
    assert not uhf_oh.density_matrix_alpha.flags.writeable
    assert not uhf_oh.density_matrix_beta.flags.writeable
    assert not uhf_oh.fock_matrix_alpha.flags.writeable
    assert not uhf_oh.fock_matrix_beta.flags.writeable
    assert not uhf_oh.overlap_matrix.flags.writeable
    with pytest.raises(ValueError):
        uhf_oh.fock_matrix_alpha[0, 0] = 0.0
    assert uhf_oh == replace(uhf_oh)
    assert uhf_oh != replace(uhf_oh, total_energy=uhf_oh.total_energy + 1.0)

    # UHFConfig validation.
    for bad_kwargs in (
        {"max_iterations": 0},
        {"max_iterations": True},
        {"energy_tol": 0.0},
        {"energy_tol": float("nan")},
        {"energy_tol": 1e-8 + 0j},
        {"energy_tol": 10**400},
        {"density_tol": -1e-8},
        {"grad_tol": True},
        {"diis_space": -1},
        {"diis_start": -1},
        {"damping": -0.1},
        {"damping": 1.0},
        {"level_shift": -0.1},
        {"lindep_ao": -1e-10},
        {"mix_homo_lumo": 1},
    ):
        with pytest.raises(ValueError):
            UHFConfig(**bad_kwargs)

    # RIUMP2Config validation.
    with pytest.raises(ValueError, match="cannot be combined"):
        RIUMP2Config(n_frozen=1, frozen_core=True)
    for bad_kwargs in (
        {"n_frozen": True},
        {"n_frozen": -1},
        {"frozen_core": 1},
        {"block_size": 0},
        {"block_size": True},
        {"allow_unconverged": 1},
    ):
        with pytest.raises(ValueError):
            RIUMP2Config(**bad_kwargs)

    # RIUMP2Result scalar validation.
    with pytest.raises(ValueError, match="real-valued"):
        RIUMP2Result(
            alpha_alpha_energy=0.0 + 0j,
            beta_beta_energy=0.0,
            same_spin_energy=0.0,
            opposite_spin_energy=0.0,
            correlation_energy=0.0,
            total_energy=-1.0,
            n_frozen=0,
            n_alpha_active=1,
            n_beta_active=0,
            n_virt_alpha=0,
            n_virt_beta=0,
        )

    # run_uhf input contract validation.
    with pytest.raises(ValueError, match="parity"):
        run_uhf(ri_oh, spin=0)
    with pytest.raises(ValueError, match="exceed"):
        run_uhf(ri_oh, spin=ri_oh.n_electrons + 2)
    with pytest.raises(ValueError, match="cannot be passed"):
        run_uhf(ri_oh, "sto-3g")
    with pytest.raises(ValueError, match="basis must be provided"):
        run_uhf(oh)
    with pytest.raises(ValueError, match="conflicts with system.spin"):
        run_uhf(oh, "sto-3g", spin=3)
    with pytest.raises(ValueError, match="mix_homo_lumo=True cannot be combined"):
        run_uhf(
            ri_oh,
            spin=1,
            initial_density=(uhf_oh.density_matrix_alpha, uhf_oh.density_matrix_beta),
            config=UHFConfig(mix_homo_lumo=True),
        )
    with pytest.raises(ValueError, match="2-tuple"):
        run_uhf(ri_oh, spin=1, initial_density=uhf_oh.density_matrix_alpha)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="smaller than n_alpha"):
        run_uhf(ri_oh, spin=9)

    # run_riump2 contract validation.
    with pytest.raises(ValueError, match="system must be provided"):
        run_riump2(uhf_oh, ri_oh, config=RIUMP2Config(frozen_core=True))
    with pytest.raises(ValueError, match="either integrals or b_tensor"):
        run_riump2(uhf_oh)
    with pytest.raises(ValueError, match="n_frozen"):
        run_riump2(uhf_oh, ri_oh, config=RIUMP2Config(n_frozen=uhf_oh.n_beta + 1))
    with pytest.raises(ValueError, match="system.spin"):
        oh_q = _make_system(_OH_ATOMS, spin=3)
        run_riump2(uhf_oh, ri_oh, system=oh_q)
    with pytest.raises(ValueError, match="orthonormal"):
        run_riump2(replace(uhf_oh, mo_coefficients_alpha=2.0 * uhf_oh.mo_coefficients_alpha), ri_oh)
    with pytest.raises(ValueError, match="strictly positive"):
        run_riump2(replace(uhf_oh, fock_matrix_alpha=-uhf_oh.fock_matrix_alpha), ri_oh)
    with pytest.raises(ValueError, match="nuclear_repulsion_energy"):
        bad_nuc = RIIntegrals(
            overlap=ri_oh.overlap,
            kinetic=ri_oh.kinetic,
            nuclear=ri_oh.nuclear,
            b_tensor=ri_oh.b_tensor,
            nuclear_repulsion_energy=ri_oh.nuclear_repulsion_energy + 1e-2,
            n_electrons=ri_oh.n_electrons,
        )
        run_riump2(uhf_oh, bad_nuc)

    # P1-2: lindep and pair_screen_tol rejected with prebuilt RIIntegrals.
    with pytest.raises(ValueError, match="cannot be passed"):
        run_uhf(ri_oh, spin=1, lindep=1e-10)
    with pytest.raises(ValueError, match="cannot be passed"):
        run_uhf(ri_oh, spin=1, pair_screen_tol=1e-10)

    # P2-3: UHFResult rejects asymmetric AO matrices.
    asym_f = uhf_oh.fock_matrix_alpha.copy()
    asym_f[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        replace(uhf_oh, fock_matrix_alpha=asym_f)

    # P2-4: run_riump2 rejects MolecularSystem with mismatched nuclear repulsion energy.
    oh_moved = _make_system([("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.5))], spin=1)
    with pytest.raises(ValueError, match="nuclear_repulsion_energy"):
        run_riump2(uhf_oh, ri_oh, system=oh_moved, config=RIUMP2Config(frozen_core=True))

    # P2-2: Non-finite Fock from extreme initial_density raises ValueError cleanly.
    huge_d = 1e308 * np.eye(ri_oh.n_ao, dtype=np.float64)
    with pytest.raises(ValueError, match="non-finite"):
        run_uhf(ri_oh, spin=1, initial_density=(huge_d, huge_d), config=UHFConfig(diis_space=0))


def test_audit_hardening_level_shift_trace_tiling_and_extreme_regimes() -> None:
    """Regression suite for P0/P1/P2 audit findings on RI-UHF and RI-UMP2."""

    # 1. P0-1: level_shift > 0 on non-aufbau sigma_u^2 initial_density must escape
    # and never certify an inconsistent hybrid state.
    for basis, lshift in (("sto-3g", 2.0), ("def2-svp", 3.0)):
        h2 = _make_system(_H2_EQ_ATOMS, spin=0)
        ri_h2 = build_ri_integrals(h2, basis, aux_basis="def2-svp-jkfit")
        uhf_ref = run_uhf(ri_h2, spin=0, config=_TIGHT_UHF_CFG)
        c_u = uhf_ref.mo_coefficients_alpha[:, 1:2]
        p_u = c_u @ c_u.T
        uhf_ls = run_uhf(
            ri_h2,
            spin=0,
            initial_density=(p_u, p_u),
            config=UHFConfig(max_iterations=200, level_shift=lshift),
        )
        assert uhf_ls.converged
        assert abs(uhf_ls.total_energy - uhf_ref.total_energy) <= 1e-8
        # Verify returned density and Fock are mutually consistent.
        h_core = ri_h2.kinetic + ri_h2.nuclear
        e_from_ret = 0.5 * (
            float(np.sum(uhf_ls.density_matrix_alpha * (h_core + uhf_ls.fock_matrix_alpha)))
            + float(np.sum(uhf_ls.density_matrix_beta * (h_core + uhf_ls.fock_matrix_beta)))
        ) + ri_h2.nuclear_repulsion_energy
        assert abs(e_from_ret - uhf_ls.total_energy) <= 1e-8

    # 2. P1-1: Slightly mis-scaled wrong-trace initial_density must not stop at iter 1
    # with an energy error exceeding energy_tol.
    o2 = _make_system(_O2_ATOMS, spin=2)
    ri_o2 = build_ri_integrals(o2, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_o2_ref = run_uhf(ri_o2, spin=2, config=_TIGHT_UHF_CFG)
    scale = 1.0 - 5e-9
    uhf_o2_pert = run_uhf(
        ri_o2,
        spin=2,
        initial_density=(
            scale * uhf_o2_ref.density_matrix_alpha,
            scale * uhf_o2_ref.density_matrix_beta,
        ),
        config=UHFConfig(),
    )
    assert uhf_o2_pert.converged
    assert uhf_o2_pert.iterations >= 2
    assert abs(uhf_o2_pert.total_energy - uhf_o2_ref.total_energy) <= 1e-10

    # 3. P1-3: _select_tile_sizes respects 64 MiB cap for unequal virtual counts > 2896.
    for n_oa, n_va, n_ob, n_vb in (
        (50, 100, 10, 5000),
        (20, 200, 10, 4000),
        (289, 10, 10, 100000),
    ):
        ba, bb = _ump2_mod._select_tile_sizes(n_oa, n_va, n_ob, n_vb, None)
        assert ba >= 1 and bb >= 1
        assert ba * bb * n_va * n_vb * 8 <= _ump2_mod._UMP2_TILE_CAP_BYTES

    # 4. P2-1: Subnormal positive overlap diagonal dropped by lindep_ao does not NaN GWH.
    h2_min = _make_system(_H2_EQ_ATOMS, spin=0)
    ri_h2_min = build_ri_integrals(h2_min, "sto-3g", aux_basis="def2-svp-jkfit")
    na = ri_h2_min.n_ao
    s_sub = np.zeros((na + 1, na + 1), dtype=np.float64)
    t_sub = np.zeros((na + 1, na + 1), dtype=np.float64)
    v_sub = np.zeros((na + 1, na + 1), dtype=np.float64)
    b_sub = np.zeros((ri_h2_min.n_aux, na + 1, na + 1), dtype=np.float64)
    s_sub[:na, :na] = ri_h2_min.overlap
    s_sub[na, na] = 1e-320
    t_sub[:na, :na] = ri_h2_min.kinetic
    v_sub[:na, :na] = ri_h2_min.nuclear
    v_sub[na, na] = -1.0
    b_sub[:, :na, :na] = ri_h2_min.b_tensor
    ri_sub = RIIntegrals(
        overlap=s_sub,
        kinetic=t_sub,
        nuclear=v_sub,
        b_tensor=b_sub,
        nuclear_repulsion_energy=ri_h2_min.nuclear_repulsion_energy,
        n_electrons=ri_h2_min.n_electrons,
    )
    uhf_sub = run_uhf(ri_sub, spin=0, config=_TIGHT_UHF_CFG)
    uhf_h2_ref = run_uhf(ri_h2_min, spin=0, config=_TIGHT_UHF_CFG)
    assert uhf_sub.converged and uhf_sub.n_mo == na
    assert abs(uhf_sub.total_energy - uhf_h2_ref.total_energy) <= 1e-13

    # 5. High-spin n_virt_alpha == 0 with n_virt_beta >= 2 (distorted H4^2- triplet, sto-3g):
    # E_aa == 0.0, E_os == 0.0, and nonzero E_bb matches brute-force 4-index reference.
    h4_atoms = [
        ("H", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, 1.5)),
        ("H", (1.6, 0.2, 0.0)),
        ("H", (1.7, 0.3, 1.8)),
    ]
    h4_sys = _make_system(h4_atoms, charge=-2, spin=2)
    ri_h4 = build_ri_integrals(h4_sys, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_h4 = run_uhf(ri_h4, spin=2, config=_TIGHT_UHF_CFG)
    ump2_h4 = run_riump2(uhf_h4, ri_h4, system=h4_sys)
    assert uhf_h4.converged
    assert ump2_h4.n_virt_alpha == 0 and ump2_h4.n_virt_beta == 2
    assert ump2_h4.alpha_alpha_energy == 0.0 and ump2_h4.opposite_spin_energy == 0.0
    assert ump2_h4.beta_beta_energy < -1e-6

    cb_o = uhf_h4.mo_coefficients_beta[:, :2]
    cb_v = uhf_h4.mo_coefficients_beta[:, 2:]
    b_ia_b = np.einsum("puv,ui,va->iap", ri_h4.b_tensor, cb_o, cb_v, optimize=True)
    eri_b = np.einsum("iap,jbp->iajb", b_ia_b, b_ia_b, optimize=True)
    eb_o = uhf_h4.mo_energies_beta[:2]
    eb_v = uhf_h4.mo_energies_beta[2:]
    asym_b = eri_b - eri_b.transpose(0, 3, 2, 1)
    denom_b = eb_o[:, None, None, None] + eb_o[None, None, :, None] - (
        eb_v[None, :, None, None] + eb_v[None, None, None, :]
    )
    e_bb_ref = 0.25 * float(np.sum((asym_b * asym_b) / denom_b))
    assert abs(ump2_h4.beta_beta_energy - e_bb_ref) <= 1e-14

    # 6. Additional edge cases: open-shell mix_homo_lumo, zero-density recovery,
    # spin=0 n_frozen=n_beta, and H atom inverted-gap rejection.
    oh = _make_system(_OH_ATOMS, spin=1)
    ri_oh = build_ri_integrals(oh, "sto-3g", aux_basis="def2-svp-jkfit")
    uhf_oh_mix = run_uhf(ri_oh, spin=1, config=replace(_TIGHT_UHF_CFG, mix_homo_lumo=True))
    assert uhf_oh_mix.converged
    z_ao = np.zeros((ri_oh.n_ao, ri_oh.n_ao), dtype=np.float64)
    uhf_oh_zero = run_uhf(ri_oh, spin=1, initial_density=(z_ao, z_ao), config=_TIGHT_UHF_CFG)
    assert uhf_oh_zero.converged

    ump2_h2_allfrz = run_riump2(uhf_h2_ref, ri_h2_min, config=RIUMP2Config(n_frozen=1))
    assert ump2_h2_allfrz.n_alpha_active == 0 and ump2_h2_allfrz.n_beta_active == 0
    assert ump2_h2_allfrz.correlation_energy == 0.0

    h_sys = _make_system(_H_ATOM, spin=1)
    ri_h = build_ri_integrals(h_sys, "def2-svp", aux_basis="def2-svp-jkfit")
    uhf_h = run_uhf(ri_h, spin=1, config=_TIGHT_UHF_CFG)
    with pytest.raises(ValueError, match="strictly positive"):
        run_riump2(replace(uhf_h, fock_matrix_alpha=-uhf_h.fock_matrix_alpha), ri_h)

    # 7. Near-linearly-dependent retained AO overlap (s_min = 1e-8 and 2e-10, above
    # default lindep_ao = 1e-10) must not amplify cond(S) roundoff into negative <S^2>.
    sys_fix, ri_fix = _load_h2o_fixture()
    uhf_fix_ref = run_uhf(ri_fix, spin=0, config=_TIGHT_UHF_CFG)
    n_ao_f = ri_fix.n_ao
    rng_ld = np.random.default_rng(7)
    q_ld, _ = scipy.linalg.qr(rng_ld.standard_normal((n_ao_f + 1, n_ao_f + 1)))
    for s_min, dtol in ((1e-8, 1e-8), (2e-10, 1e-7)):
        s_pad = np.zeros((n_ao_f + 1, n_ao_f + 1), dtype=np.float64)
        t_pad = np.zeros((n_ao_f + 1, n_ao_f + 1), dtype=np.float64)
        v_pad = np.zeros((n_ao_f + 1, n_ao_f + 1), dtype=np.float64)
        b_pad = np.zeros((ri_fix.n_aux, n_ao_f + 1, n_ao_f + 1), dtype=np.float64)
        s_pad[:n_ao_f, :n_ao_f] = ri_fix.overlap
        s_pad[n_ao_f, n_ao_f] = s_min
        t_pad[:n_ao_f, :n_ao_f] = ri_fix.kinetic
        t_pad[n_ao_f, n_ao_f] = 5.0 * s_min
        v_pad[:n_ao_f, :n_ao_f] = ri_fix.nuclear
        b_pad[:, :n_ao_f, :n_ao_f] = ri_fix.b_tensor
        ri_near = RIIntegrals(
            overlap=q_ld @ s_pad @ q_ld.T,
            kinetic=q_ld @ t_pad @ q_ld.T,
            nuclear=q_ld @ v_pad @ q_ld.T,
            b_tensor=np.einsum("ai,pij,bj->pab", q_ld, b_pad, q_ld, optimize=True),
            nuclear_repulsion_energy=ri_fix.nuclear_repulsion_energy,
            n_electrons=ri_fix.n_electrons,
        )
        min_ev = float(scipy.linalg.eigvalsh(ri_near.overlap)[0])
        assert min_ev > 1e-10
        uhf_near = run_uhf(
            ri_near,
            spin=0,
            config=UHFConfig(max_iterations=150, density_tol=dtol),
        )
        assert uhf_near.converged
        assert uhf_near.n_mo == n_ao_f + 1
        assert abs(uhf_near.total_energy - uhf_fix_ref.total_energy) <= 1e-11
        assert abs(uhf_near.s_squared) <= 1e-12
        assert abs(uhf_near.multiplicity - 1.0) <= 1e-12
    _ = sys_fix


@pytest.mark.reference
@pytest.mark.parametrize(
    (
        "case_id",
        "atoms",
        "charge",
        "spin",
        "basis",
        "aux_jk",
        "aux_ri",
        "frozen_core",
        "mix_homo_lumo",
        "hint_pyscf",
    ),
    [
        ("H-def2svp", _H_ATOM, 0, 1, "def2-svp", "def2-svp-jkfit", None, False, False, False),
        (
            "H2plus-def2svp",
            _H2_PLUS_ATOMS,
            1,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            None,
            False,
            False,
            False,
        ),
        (
            "H2-triplet-def2svp",
            _H2_EQ_ATOMS,
            0,
            2,
            "def2-svp",
            "def2-svp-jkfit",
            None,
            False,
            False,
            False,
        ),
        (
            "O2-triplet-FC-split",
            _O2_ATOMS,
            0,
            2,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "OH-AE-split",
            _OH_ATOMS,
            0,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            False,
            False,
            False,
        ),
        (
            "OH-FC-split",
            _OH_ATOMS,
            0,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "CH3-FC-split",
            _CH3_ATOMS,
            0,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "H2Oplus-FC-split",
            _H2O_ATOMS,
            1,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "H2-stretched-BS",
            _H2_STRETCH_ATOMS,
            0,
            0,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            False,
            True,
            True,
        ),
        (
            "H2O-closed-FC-split",
            _H2O_ATOMS,
            0,
            0,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "Cu-doublet-def2svp",
            _CU_ATOM,
            0,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            False,
        ),
        (
            "Sc2plus-doublet-def2svp",
            _SC_ATOM,
            2,
            1,
            "def2-svp",
            "def2-svp-jkfit",
            "def2-svp-ri",
            True,
            False,
            True,
        ),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_pyscf_reference_uhf_and_ump2_parity(
    case_id: str,
    atoms: list[tuple[str, tuple[float, float, float]]],
    charge: int,
    spin: int,
    basis: str,
    aux_jk: str,
    aux_ri: str | None,
    frozen_core: bool,
    mix_homo_lumo: bool,
    hint_pyscf: bool,
) -> None:
    """Match PySCF 2.15.1 DF-UHF and DF-UMP2 to <= 1e-10 Ha across 12 open/closed cases."""

    gto, scf, mp = _load_pyscf_modules()
    sys = _make_system(atoms, charge=charge, spin=spin)
    ri = build_ri_integrals(sys, basis, aux_basis=aux_jk, aux_basis_mp2=aux_ri)
    uhf = run_uhf(
        ri,
        spin=spin,
        config=replace(_TIGHT_UHF_CFG, mix_homo_lumo=mix_homo_lumo),
    )
    ump2 = run_riump2(
        uhf,
        ri,
        system=sys if frozen_core else None,
        config=RIUMP2Config(frozen_core=frozen_core),
    )

    mol = gto.M(
        atom=atoms,
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Bohr",
        verbose=0,
    )
    mf = scf.UHF(mol).density_fit(auxbasis=aux_jk)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 200
    if hint_pyscf:
        # Hint broken-symmetry H2 or true 3d^1 Sc2+ ground state so both solve the same minimum.
        dm0 = np.array([uhf.density_matrix_alpha, uhf.density_matrix_beta])
        mf.kernel(dm0=dm0)
    else:
        mf.kernel()
    assert mf.converged
    s2_ref, _ = mf.spin_square()

    mypt = mp.UMP2(mf, frozen=ump2.n_frozen).density_fit(auxbasis=aux_ri or aux_jk)
    mypt.kernel()

    assert uhf.converged, f"{case_id} did not converge"
    assert abs(uhf.total_energy - float(mf.e_tot)) <= 1e-10
    assert abs(uhf.s_squared - float(s2_ref)) <= 1e-10
    assert abs(ump2.correlation_energy - float(mypt.e_corr)) <= 1e-10
    assert abs(ump2.same_spin_energy - float(mypt.e_corr_ss)) <= 1e-10
    assert abs(ump2.opposite_spin_energy - float(mypt.e_corr_os)) <= 1e-10


@pytest.mark.reference
def test_pyscf_reference_water_vertical_ionization_potential() -> None:
    """Match PySCF 2.15.1 vertical IP = E(H2O+) - E(H2O) at RI-UHF and RI-UMP2 levels."""

    gto, scf, mp = _load_pyscf_modules()
    results: dict[str, tuple[float, float]] = {}
    refs: dict[str, tuple[float, float]] = {}

    for label, charge, spin in (("neutral", 0, 0), ("cation", 1, 1)):
        sys = _make_system(_H2O_ATOMS, charge=charge, spin=spin)
        ri = build_ri_integrals(
            sys,
            "def2-svp",
            aux_basis="def2-svp-jkfit",
            aux_basis_mp2="def2-svp-ri",
        )
        uhf = run_uhf(ri, spin=spin, config=_TIGHT_UHF_CFG)
        ump2 = run_riump2(uhf, ri, system=sys, config=RIUMP2Config(frozen_core=True))
        results[label] = (uhf.total_energy, ump2.total_energy)

        mol = gto.M(
            atom=_H2O_ATOMS,
            basis="def2-svp",
            charge=charge,
            spin=spin,
            unit="Bohr",
            verbose=0,
        )
        mf = scf.UHF(mol).density_fit(auxbasis="def2-svp-jkfit")
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-10
        mf.max_cycle = 150
        mf.kernel()
        mypt = mp.UMP2(mf, frozen=1).density_fit(auxbasis="def2-svp-ri")
        mypt.kernel()
        refs[label] = (float(mf.e_tot), float(mypt.e_tot))

    ip_uhf = results["cation"][0] - results["neutral"][0]
    ip_ump2 = results["cation"][1] - results["neutral"][1]
    ip_uhf_ref = refs["cation"][0] - refs["neutral"][0]
    ip_ump2_ref = refs["cation"][1] - refs["neutral"][1]

    assert 0.35 < ip_uhf < 0.50
    assert 0.40 < ip_ump2 < 0.55
    assert abs(ip_uhf - ip_uhf_ref) <= 1e-10
    assert abs(ip_ump2 - ip_ump2_ref) <= 1e-10
