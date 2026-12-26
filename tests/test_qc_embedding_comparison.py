"""Tests for fixed-geometry two-field PBE0 RI-TDA embedding comparisons."""

from __future__ import annotations

import importlib
import math
from dataclasses import replace

import numpy as np
import pytest

import mlx_atomistic.qc.embedding_comparison as emb_cmp_mod
from mlx_atomistic.qc import EmbeddingComparisonResult, compare_pbe0_tda_embeddings
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell, select_embedding_shell
from mlx_atomistic.qc.integrals import build_ri_integrals
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.state_tracking import StateTrackingError

_H2O_ATOMS = ("O", "H", "H")
_H2O_POS_BOHR = np.array(
    [[0.0, 0.0, 0.0], [0.0, 1.43, 1.108], [0.0, -1.43, 1.108]], dtype=np.float64
)
_MM_COORDS_BOHR = np.array(
    [[3.5, 0.2, 0.0], [-3.5, -0.2, 0.0], [0.3, -0.4, -4.2], [-0.3, 0.4, 5.2]],
    dtype=np.float64,
)
_MM_CHARGES = np.array([0.35, -0.05, -1.20, 1.20], dtype=np.float64)
_MM_GROUPS = (10, 10, 20, 20)


@pytest.fixture(scope="module")
def h2o_fixture():
    """Return a tiny fixed-geometry water fixture with two distinct MM shells."""

    system = MolecularSystem.from_positions(_H2O_ATOMS, _H2O_POS_BOHR, unit="bohr")
    basis = load_basis(system, "sto-3g")
    grid = build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
    pool = PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES)
    near = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], _MM_GROUPS, cutoff_bohr=3.8)
    full = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], _MM_GROUPS, cutoff_bohr=6.0)
    return system, basis, grid, near, full


def test_reuses_vacuum_ri_once_and_tracks_physical_root_swap(h2o_fixture, monkeypatch) -> None:
    """Verify single-RI reuse, independent fresh-build parity, and S2/S3 crossing."""

    system, basis, grid, near, full = h2o_fixture
    integrals_mod = importlib.import_module("mlx_atomistic.qc.integrals")
    calls = {"eri_2c": 0, "eri_3c": 0}
    orig_2c = integrals_mod.compute_eri_2c_matrix
    orig_3c = integrals_mod._compute_eri_3c_with_info

    def counted_2c(*args, **kwargs):
        calls["eri_2c"] += 1
        return orig_2c(*args, **kwargs)

    def counted_3c(*args, **kwargs):
        calls["eri_3c"] += 1
        return orig_3c(*args, **kwargs)

    monkeypatch.setattr(integrals_mod, "compute_eri_2c_matrix", counted_2c)
    monkeypatch.setattr(integrals_mod, "_compute_eri_3c_with_info", counted_3c)

    # State 3 in near is z-polarized bright and crosses below the dark state to root 2 in full.
    res = compare_pbe0_tda_embeddings(
        system,
        basis,
        near,
        full,
        reference_label="near_3p8_bohr",
        target_label="full_6p0_bohr",
        state_index=3,
        n_roots=4,
        grid=grid,
    )
    assert isinstance(res, EmbeddingComparisonResult)
    assert calls == {"eri_2c": 1, "eri_3c": 1}
    assert res.reference_selected_indices == (0, 1)
    assert res.target_selected_indices == (0, 1, 2, 3)
    assert res.reference_net_charge == pytest.approx(0.30, abs=1e-15)
    assert res.target_net_charge == pytest.approx(0.30, abs=1e-15)
    assert res.reference_state_index == 3
    assert res.matched_target_state_index == 2
    assert res.matched_overlap > 0.995
    assert res.physical_overlap > 0.99
    assert res.physical_overlap <= res.matched_overlap + 1e-12

    naive_shift = float(
        res.target_tda.excitation_energies_ev[2] - res.reference_tda.excitation_energies_ev[2]
    )
    assert abs(res.excitation_energy_shift_ev - naive_shift) > 0.25

    # Independent fresh RI builds per field must give the same energy differences.
    monkeypatch.undo()
    cfg = RKSConfig(functional="pbe0", grid_level=grid.level, backend="cpu", grid_backend="cpu")
    i_near = build_ri_integrals(system, basis, point_charges=near.field, eri_backend="cpu")
    i_full = build_ri_integrals(system, basis, point_charges=full.field, eri_backend="cpu")
    r_near = run_rks(i_near, basis, grid, functional="pbe0", config=cfg)
    r_full = run_rks(i_full, basis, grid, functional="pbe0", config=cfg)
    t_near = run_ri_tda(r_near, i_near, system=system, basis=basis, grid=grid, n_roots=4)
    t_full = run_ri_tda(r_full, i_full, system=system, basis=basis, grid=grid, n_roots=4)
    assert res.excitation_energy_shift_ev == pytest.approx(
        float(t_full.excitation_energies_ev[1] - t_near.excitation_energies_ev[2]), abs=1e-11
    )
    assert res.ground_energy_shift_ha == pytest.approx(
        float(r_full.total_energy - r_near.total_energy), abs=1e-12
    )

    empty = select_embedding_shell(
        PointChargeField(_MM_COORDS_BOHR, _MM_CHARGES), [[0.0, 0.0, 0.0]], _MM_GROUPS, 0.0
    )
    from_empty = compare_pbe0_tda_embeddings(
        system,
        "sto-3g",
        empty,
        near,
        reference_label="empty_0p0_bohr",
        target_label="near_3p8_bohr",
        state_index=1,
        n_frozen=1,
        n_roots=3,
        grid=grid,
    )
    assert from_empty.reference_selected_indices == ()
    assert from_empty.reference_net_charge == 0.0
    assert from_empty.physical_overlap > 0.99


def test_controlled_root_permutation_and_orbital_gauge(h2o_fixture, monkeypatch) -> None:
    """Verify exact shift invariance when target roots and MO signs/order are permuted."""

    system, basis, grid, near, full = h2o_fixture
    base = compare_pbe0_tda_embeddings(
        system,
        basis,
        near,
        full,
        reference_label="near",
        target_label="full",
        state_index=3,
        n_roots=4,
        grid=grid,
    )

    mo_order = [0, 1, 3, 2, 4, 6, 5]
    mo_signs = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    root_order = [3, 2, 0, 1]
    root_signs = np.array([1.0, 1.0, 1.0, -1.0], dtype=np.float64)

    rks_calls = 0
    tda_calls = 0

    def stub_rks(*args, **kwargs):
        nonlocal rks_calls
        rks_calls += 1
        if rks_calls == 1:
            return base.reference_rks
        tgt = base.target_rks
        return replace(
            tgt,
            mo_coefficients=(tgt.mo_coefficients * mo_signs)[:, mo_order],
            orbital_energies=tgt.orbital_energies[mo_order],
        )

    def stub_tda(*args, **kwargs):
        nonlocal tda_calls
        tda_calls += 1
        if tda_calls == 1:
            return base.reference_tda
        tgt = base.target_tda
        n_occ = base.target_rks.n_occ
        vir_order = [k - n_occ for k in mo_order[n_occ:]]
        amps = (tgt.amplitudes * mo_signs[:n_occ, None] * mo_signs[n_occ:])[:, mo_order[:n_occ]][
            :, :, vir_order
        ]
        amps = amps[root_order] * root_signs[:, None, None]
        return replace(
            tgt,
            amplitudes=amps,
            x_amplitudes=amps,
            excitation_energies=tgt.excitation_energies[root_order],
            excitation_energies_ev=tgt.excitation_energies_ev[root_order],
            excited_total_energies=tgt.excited_total_energies[root_order],
            wavelengths_nm=tgt.wavelengths_nm[root_order],
        )

    monkeypatch.setattr(emb_cmp_mod, "run_rks", stub_rks)
    monkeypatch.setattr(emb_cmp_mod, "run_ri_tda", stub_tda)
    permuted = compare_pbe0_tda_embeddings(
        system,
        basis,
        near,
        full,
        reference_label="near",
        target_label="full",
        state_index=3,
        n_roots=4,
        grid=grid,
    )
    assert permuted.matched_target_state_index == 4
    assert permuted.phase_sign == -base.phase_sign
    assert permuted.excitation_energy_shift_ev == pytest.approx(
        base.excitation_energy_shift_ev, abs=1e-13
    )
    assert permuted.physical_overlap == pytest.approx(base.physical_overlap, abs=1e-13)


def test_rejects_unconverged_low_overlap_ambiguous_and_bad_shells(h2o_fixture, monkeypatch) -> None:
    """Verify fail-closed rejection on unconverged solves, ambiguity, low overlap, and shells."""

    system, basis, grid, near, full = h2o_fixture
    base = compare_pbe0_tda_embeddings(
        system,
        basis,
        near,
        full,
        reference_label="near",
        target_label="full",
        state_index=1,
        n_roots=4,
        grid=grid,
    )

    for bad_shell, pattern in (
        (EmbeddingShell(near.field, (1, 0), near.net_charge), "strictly increasing"),
        (EmbeddingShell(near.field, (0,), near.net_charge), "length"),
        (EmbeddingShell(near.field, (0, 1), near.net_charge + 0.1), "net_charge"),
        (
            EmbeddingShell(
                replace(near.field, include_nuc_mm=False), near.selected_indices, near.net_charge
            ),
            "include_nuc_mm",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            compare_pbe0_tda_embeddings(
                system,
                basis,
                bad_shell,
                full,
                reference_label="near",
                target_label="full",
                grid=grid,
            )

    with pytest.raises(ValueError, match="distinct"):
        compare_pbe0_tda_embeddings(
            system, basis, near, full, reference_label="x", target_label=" x ", grid=grid
        )

    def _run_with_target(target_rks, target_tda, **kwargs):
        r_seq = iter((base.reference_rks, target_rks))
        t_seq = iter((base.reference_tda, target_tda))
        monkeypatch.setattr(emb_cmp_mod, "run_rks", lambda *a, **k: next(r_seq))
        monkeypatch.setattr(emb_cmp_mod, "run_ri_tda", lambda *a, **k: next(t_seq))
        return compare_pbe0_tda_embeddings(
            system,
            basis,
            near,
            full,
            reference_label="near",
            target_label="full",
            state_index=1,
            n_roots=4,
            grid=grid,
            **kwargs,
        )

    with pytest.raises(ValueError, match="RI-RKS failed to converge"):
        _run_with_target(replace(base.target_rks, converged=False), base.target_tda)
    with pytest.raises(ValueError, match="RI-TDA failed to converge"):
        _run_with_target(base.target_rks, replace(base.target_tda, converged=False))

    amps = base.target_tda.amplitudes.copy()
    v0, v1 = amps[0].copy(), amps[1].copy()
    amps[0] = (v0 + v1) / math.sqrt(2.0)
    amps[1] = (v0 - v1) / math.sqrt(2.0)
    with pytest.raises(StateTrackingError, match="ambiguous"):
        _run_with_target(
            base.target_rks,
            replace(base.target_tda, amplitudes=amps, x_amplitudes=amps),
            min_overlap=0.5,
        )

    amps_low = base.target_tda.amplitudes.copy()
    amps_low[0] = math.cos(0.75) * v0 + math.sin(0.75) * v1
    amps_low[1] = -math.sin(0.75) * v0 + math.cos(0.75) * v1
    with pytest.raises(StateTrackingError, match="below min_overlap"):
        _run_with_target(
            base.target_rks,
            replace(base.target_tda, amplitudes=amps_low, x_amplitudes=amps_low),
            min_overlap=0.85,
        )

    # Particle-hole collapse from occupied-virtual rotation must fail physical_overlap.
    c_rot = base.target_rks.mo_coefficients.copy()
    occ_col, vir_col = c_rot[:, 4].copy(), c_rot[:, 5].copy()
    c_rot[:, 4] = math.cos(1.05) * occ_col + math.sin(1.05) * vir_col
    c_rot[:, 5] = -math.sin(1.05) * occ_col + math.cos(1.05) * vir_col
    with pytest.raises(StateTrackingError, match="physical overlap"):
        _run_with_target(replace(base.target_rks, mo_coefficients=c_rot), base.target_tda)

    # Diagonal-overlap target degeneracy in a permuted root window must still fail closed.
    perm = [2, 0, 3, 1]
    e_ha = base.target_tda.excitation_energies[perm].copy()
    e_ha[3] = e_ha[1] + 5e-7
    deg_tgt = replace(
        base.target_tda,
        amplitudes=base.target_tda.amplitudes[perm],
        x_amplitudes=base.target_tda.x_amplitudes[perm],
        excitation_energies=e_ha,
        excitation_energies_ev=e_ha * 27.211386245988,
        excited_total_energies=base.target_tda.ground_energy + e_ha,
        wavelengths_nm=base.target_tda.wavelengths_nm[perm],
    )
    with pytest.raises(StateTrackingError, match="matched target state 2 is degenerate"):
        _run_with_target(base.target_rks, deg_tgt)


def test_invalid_comparison_fails_before_grid_or_integrals(h2o_fixture, monkeypatch):
    system, basis, _, near, full = h2o_fixture

    def unexpected(*args, **kwargs):
        pytest.fail("invalid comparison started a grid or integral build")

    monkeypatch.setattr(emb_cmp_mod, "build_molecular_grid", unexpected)
    monkeypatch.setattr(emb_cmp_mod, "build_ri_integrals", unexpected)
    for name, value in (
        ("n_roots", 1),
        ("n_frozen", 5),
        ("min_overlap", 0.0),
        ("ambiguity_margin", -0.01),
        ("degeneracy_tol_ev", np.nan),
    ):
        with pytest.raises(ValueError, match=name):
            compare_pbe0_tda_embeddings(
                system,
                basis,
                near,
                full,
                reference_label="near",
                target_label="full",
                state_index=2,
                **{name: value},
            )
