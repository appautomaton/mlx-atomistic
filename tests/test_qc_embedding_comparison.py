"""Tests for fixed-geometry two-field PBE0 RI-TDA embedding comparisons and shift gradients."""

from __future__ import annotations

import importlib
import math
from dataclasses import replace

import numpy as np
import pytest

import mlx_atomistic.qc.embedding_comparison as emb_cmp_mod
from mlx_atomistic.qc import (
    EmbeddingComparisonResult,
    EmbeddingShiftGradientResult,
    EmbeddingSubspaceComparisonResult,
    compare_pbe0_tda_embedding_subspace,
    compare_pbe0_tda_embeddings,
    compute_pbe0_tda_embedding_shift_gradient,
)
from mlx_atomistic.qc.basis import load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell, select_embedding_shell
from mlx_atomistic.qc.integrals import (
    build_ri_integrals,
    compute_kinetic_matrix,
    compute_nuclear_matrix,
    compute_overlap_matrix,
    compute_point_charge_attraction,
)
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, run_rks
from mlx_atomistic.qc.mol_tda_grad import run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import run_ri_tda
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    compute_cross_ao_overlap,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
)

_HARTREE_TO_EV = 27.211386245988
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


@pytest.fixture(scope="module")
def hf_doublet_fixture():
    """Return a 2-atom HF fixture whose axial Pi doublet splits and rotates off-axis."""

    system = MolecularSystem.from_positions(
        ("F", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.733]], unit="bohr"
    )
    basis = load_basis(system, "sto-3g")
    grid = build_molecular_grid(system, level="coarse", n_radial=15, angular_degree=7)
    theta = 0.65
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    coords = np.array(
        [
            [0.0, 0.0, -3.5],
            [4.2 * cos_t, 4.2 * sin_t, 0.0],
            [-4.2 * cos_t, -4.2 * sin_t, 0.0],
        ],
        dtype=np.float64,
    )
    pool = PointChargeField(coords, [0.25, 0.30, -0.30])
    axial = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2, 2), cutoff_bohr=3.6)
    tilted = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2, 2), cutoff_bohr=5.0)
    return system, basis, grid, axial, tilted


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
        excitation_energies_ev=e_ha * _HARTREE_TO_EV,
        excited_total_energies=base.target_tda.ground_energy + e_ha,
        wavelengths_nm=base.target_tda.wavelengths_nm[perm],
    )
    with pytest.raises(StateTrackingError, match="matched target state 2 is degenerate"):
        _run_with_target(base.target_rks, deg_tgt)


def test_invalid_comparison_fails_before_grid_or_integrals(h2o_fixture, monkeypatch):
    """Verify invalid options fail before building grids or RI integrals."""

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
    for bad_kw in ({"cpks_tol": 0.0}, {"cpks_max_iter": 0}):
        with pytest.raises(ValueError, match=next(iter(bad_kw))):
            compute_pbe0_tda_embedding_shift_gradient(
                system,
                basis,
                near,
                full,
                reference_label="near",
                target_label="full",
                **bad_kw,
            )
    for bad_idx in ({1, 2}, (), (1, 1)):
        with pytest.raises(ValueError, match="reference_state_indices"):
            compare_pbe0_tda_embedding_subspace(
                system,
                basis,
                near,
                full,
                reference_label="near",
                target_label="full",
                reference_state_indices=bad_idx,  # type: ignore[arg-type]
            )


def _assert_same_physical_state_across_displacement(
    center_basis,
    center_rks,
    center_tda,
    center_root0: int,
    disp_basis,
    disp_rks,
    disp_tda,
    disp_root0: int,
    n_frozen: int,
) -> None:
    s_cross = compute_cross_ao_overlap(center_basis, disp_basis)
    c0, c1 = center_rks.mo_coefficients, disp_rks.mo_coefficients
    proj = project_cis_amplitudes_across_geometries(
        center_tda.amplitudes,
        c_occ_ref=c0[:, n_frozen : center_rks.n_occ],
        c_vir_ref=c0[:, center_rks.n_occ : center_rks.n_mo],
        c_occ_target=c1[:, n_frozen : disp_rks.n_occ],
        c_vir_target=c1[:, disp_rks.n_occ : disp_rks.n_mo],
        ao_overlap_ref_target=s_cross,
    )
    tracking = match_excited_states(
        proj, disp_tda.amplitudes, target_energies_ev=disp_tda.excitation_energies_ev
    )
    matched, _ = resolve_tracked_root(center_root0, tracking, min_overlap=0.999)
    assert matched == disp_root0
    assert abs(float(np.sum(proj[center_root0] * disp_tda.amplitudes[disp_root0]))) > 0.999


@pytest.mark.parametrize("n_frozen", (0, 1))
def test_matched_excitation_shift_gradient_matches_central_difference(
    h2o_fixture,
    n_frozen: int,
    monkeypatch,
) -> None:
    """Verify analytic excitation-shift derivative against central FD with fixed MM shells."""

    system0, basis0, grid0, near, full = h2o_fixture
    near_coords_before = near.field.coords_bohr.copy()
    full_coords_before = full.field.coords_bohr.copy()

    counts = {"ri": 0, "rks": 0, "tda": 0}
    orig_ri = emb_cmp_mod.build_ri_integrals
    orig_rks = emb_cmp_mod.run_rks
    orig_tda = emb_cmp_mod.run_ri_tda
    monkeypatch.setattr(
        emb_cmp_mod,
        "build_ri_integrals",
        lambda *a, **k: (counts.__setitem__("ri", counts["ri"] + 1) or orig_ri(*a, **k)),
    )
    monkeypatch.setattr(
        emb_cmp_mod,
        "run_rks",
        lambda *a, **k: (counts.__setitem__("rks", counts["rks"] + 1) or orig_rks(*a, **k)),
    )
    monkeypatch.setattr(
        emb_cmp_mod,
        "run_ri_tda",
        lambda *a, **k: (counts.__setitem__("tda", counts["tda"] + 1) or orig_tda(*a, **k)),
    )
    shift_grad = compute_pbe0_tda_embedding_shift_gradient(
        system0,
        basis0,
        near,
        full,
        reference_label="near",
        target_label="full",
        state_index=3,
        n_roots=4,
        n_frozen=n_frozen,
        grid=grid0,
    )
    monkeypatch.undo()
    assert isinstance(shift_grad, EmbeddingShiftGradientResult)
    assert counts == {"ri": 1, "rks": 2, "tda": 2}
    cmp0 = shift_grad.comparison
    assert cmp0.reference_state_index == 3
    assert cmp0.matched_target_state_index == 2
    assert not shift_grad.excitation_shift_gradient_ev_bohr.flags.writeable

    # Rebuild geometry-dependent inputs at +/- h while keeping MM selections and coordinates fixed.
    direction = np.array(
        [[0.5, -0.3, 0.2], [-0.4, 0.6, -0.1], [-0.1, -0.3, -0.1]], dtype=np.float64
    )
    direction /= float(np.linalg.norm(direction))
    step_bohr = 1e-4

    displaced = []
    for sign in (1.0, -1.0):
        sys_d = MolecularSystem.from_positions(
            _H2O_ATOMS, _H2O_POS_BOHR + sign * step_bohr * direction, unit="bohr"
        )
        basis_d = load_basis(sys_d, "sto-3g")
        grid_d = build_molecular_grid(sys_d, level="coarse", n_radial=15, angular_degree=7)
        cmp_d = compare_pbe0_tda_embeddings(
            sys_d,
            basis_d,
            near,
            full,
            reference_label="near",
            target_label="full",
            state_index=3,
            n_roots=4,
            n_frozen=n_frozen,
            grid=grid_d,
        )
        assert cmp_d.matched_target_state_index == 2
        _assert_same_physical_state_across_displacement(
            basis0,
            cmp0.reference_rks,
            cmp0.reference_tda,
            2,
            basis_d,
            cmp_d.reference_rks,
            cmp_d.reference_tda,
            2,
            n_frozen,
        )
        _assert_same_physical_state_across_displacement(
            basis0,
            cmp0.target_rks,
            cmp0.target_tda,
            1,
            basis_d,
            cmp_d.target_rks,
            cmp_d.target_tda,
            1,
            n_frozen,
        )
        displaced.append(cmp_d)

    np.testing.assert_array_equal(near.field.coords_bohr, near_coords_before)
    np.testing.assert_array_equal(full.field.coords_bohr, full_coords_before)

    cmp_plus, cmp_minus = displaced
    fd_exc_ev = (
        cmp_plus.excitation_energy_shift_ev - cmp_minus.excitation_energy_shift_ev
    ) / (2.0 * step_bohr)
    fd_gnd_ha = (cmp_plus.ground_energy_shift_ha - cmp_minus.ground_energy_shift_ha) / (
        2.0 * step_bohr
    )
    fd_tot_ha = (
        cmp_plus.excited_total_energy_shift_ha - cmp_minus.excited_total_energy_shift_ha
    ) / (2.0 * step_bohr)

    ref_g, tgt_g = shift_grad.reference_gradient, shift_grad.target_gradient
    ana_exc_ev = float(np.sum(shift_grad.excitation_shift_gradient_ev_bohr * direction))
    ana_exc_ha = float(
        np.sum((tgt_g.tda_excitation_gradient - ref_g.tda_excitation_gradient) * direction)
    )
    ana_gnd_ha = float(np.sum((tgt_g.rks_gradient - ref_g.rks_gradient) * direction))
    ana_tot_ha = float(np.sum((tgt_g.gradient - ref_g.gradient) * direction))

    assert ana_exc_ev == pytest.approx(fd_exc_ev, abs=5e-7)
    assert ana_exc_ha * _HARTREE_TO_EV == pytest.approx(ana_exc_ev, abs=1e-13)
    assert ana_gnd_ha == pytest.approx(fd_gnd_ha, abs=5e-8)
    assert ana_tot_ha == pytest.approx(fd_tot_ha, abs=5e-8)

    # Discriminate sign flip, missing eV unit conversion, and unsubtracted ground-state shift.
    assert abs((-ana_exc_ev) - fd_exc_ev) > 0.2
    assert abs(ana_exc_ha - fd_exc_ev) > 0.1
    assert abs(ana_tot_ha * _HARTREE_TO_EV - fd_exc_ev) > 0.05

    # Discriminate differentiating the wrong target root index (root 3 instead of matched root 2).
    if n_frozen == 0:
        wrong_target = compute_pbe0_tda_embedding_shift_gradient(
            system0,
            basis0,
            full,
            near,
            reference_label="full",
            target_label="near",
            state_index=3,
            n_roots=4,
            grid=grid0,
        )
        assert wrong_target.comparison.matched_target_state_index == 2
        wrong_same_index_dir_ev = float(
            np.sum(
                (
                    wrong_target.reference_gradient.tda_excitation_gradient
                    - ref_g.tda_excitation_gradient
                )
                * _HARTREE_TO_EV
                * direction
            )
        )
        assert abs(wrong_same_index_dir_ev - fd_exc_ev) > 1.0


def test_shift_gradient_rejects_degenerate_unconverged_and_truncated_states(
    h2o_fixture,
    hf_doublet_fixture,
    monkeypatch,
) -> None:
    """Verify shift-gradient helper refuses degenerate, truncated, or unconverged solves."""

    system, basis, grid, near, full = h2o_fixture
    hf_sys, hf_basis, hf_grid, axial, tilted = hf_doublet_fixture
    for ref_sh, tgt_sh, r_lbl, t_lbl in (
        (axial, tilted, "axial", "tilted"),
        (tilted, axial, "tilted", "axial"),
    ):
        with pytest.raises(StateTrackingError):
            compute_pbe0_tda_embedding_shift_gradient(
                hf_sys,
                hf_basis,
                ref_sh,
                tgt_sh,
                reference_label=r_lbl,
                target_label=t_lbl,
                state_index=1,
                n_roots=3,
                grid=hf_grid,
            )

    with pytest.raises(StateTrackingError, match="truncated root window"):
        compute_pbe0_tda_embedding_shift_gradient(
            system,
            basis,
            near,
            full,
            reference_label="near",
            target_label="full",
            state_index=3,
            n_roots=3,
            grid=grid,
        )

    orig_grad = emb_cmp_mod.run_ri_tda_gradient
    monkeypatch.setattr(
        emb_cmp_mod,
        "run_ri_tda_gradient",
        lambda *a, **k: replace(orig_grad(*a, **k), cpks_converged=False),
    )
    with pytest.raises(ValueError, match="CPKS"):
        compute_pbe0_tda_embedding_shift_gradient(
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


def test_subspace_comparison_invariance_projection_loss_and_truncation(
    hf_doublet_fixture,
    h2o_fixture,
    monkeypatch,
) -> None:
    """Verify explicit-cluster singular values, O(2)/gauge/permutation invariance, and loss."""

    hf_sys, hf_basis, hf_grid, axial, tilted = hf_doublet_fixture
    with pytest.raises(StateTrackingError):
        compare_pbe0_tda_embeddings(
            hf_sys,
            hf_basis,
            axial,
            tilted,
            reference_label="axial",
            target_label="tilted",
            state_index=1,
            n_roots=3,
            grid=hf_grid,
        )

    sub = compare_pbe0_tda_embedding_subspace(
        hf_sys,
        hf_basis,
        axial,
        tilted,
        reference_label="axial",
        target_label="tilted",
        reference_state_indices=(1, 2),
        degeneracy_tol_ev=0.05,
        n_roots=3,
        grid=hf_grid,
    )
    assert isinstance(sub, EmbeddingSubspaceComparisonResult)
    assert sub.reference_state_indices == (1, 2)
    assert sub.matched_target_state_indices == (1, 2)
    assert len(sub.physical_singular_values) == 2
    assert sub.physical_singular_values[-1] > 0.999
    assert sub.subspace_projection_retention > 0.999
    assert sub.subspace_captured_weight > 0.999
    assert 0.0 < sub.outside_target_max_overlap < 0.05

    rev = compare_pbe0_tda_embedding_subspace(
        hf_sys,
        hf_basis,
        tilted,
        axial,
        reference_label="tilted",
        target_label="axial",
        reference_state_indices=(1, 2),
        degeneracy_tol_ev=0.05,
        n_roots=3,
        grid=hf_grid,
    )
    assert rev.centroid_energy_shift_ev == pytest.approx(-sub.centroid_energy_shift_ev, abs=1e-13)
    np.testing.assert_allclose(
        rev.physical_singular_values, sub.physical_singular_values, rtol=0.0, atol=1e-12
    )

    # Transform the 2D target doublet by an O(2) reflection (det = -1), flip MOs, and permute.
    angle = 0.93
    rot2 = np.array(
        [[math.cos(angle), math.sin(angle)], [math.sin(angle), -math.cos(angle)]],
        dtype=np.float64,
    )
    mo_signs = np.array([-1.0, 1.0, -1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    perm = [2, 1, 0]
    tgt_rks_g = replace(sub.target_rks, mo_coefficients=sub.target_rks.mo_coefficients * mo_signs)
    amps_g = sub.target_tda.amplitudes * mo_signs[:5, None] * mo_signs[5:]
    pair = np.tensordot(rot2, amps_g[:2], axes=([1], [0]))
    amps_rot = np.concatenate([pair, amps_g[2:]], axis=0)[perm]
    tgt_tda_g = replace(
        sub.target_tda,
        amplitudes=amps_rot,
        x_amplitudes=amps_rot,
        excitation_energies=sub.target_tda.excitation_energies[perm],
        excitation_energies_ev=sub.target_tda.excitation_energies_ev[perm],
        excited_total_energies=sub.target_tda.excited_total_energies[perm],
        wavelengths_nm=sub.target_tda.wavelengths_nm[perm],
    )

    r_seq = iter((sub.reference_rks, tgt_rks_g))
    t_seq = iter((sub.reference_tda, tgt_tda_g))
    monkeypatch.setattr(emb_cmp_mod, "run_rks", lambda *a, _it=r_seq, **k: next(_it))
    monkeypatch.setattr(emb_cmp_mod, "run_ri_tda", lambda *a, _it=t_seq, **k: next(_it))
    inv = compare_pbe0_tda_embedding_subspace(
        hf_sys,
        hf_basis,
        axial,
        tilted,
        reference_label="axial",
        target_label="tilted",
        reference_state_indices=(2, 1),
        degeneracy_tol_ev=0.05,
        n_roots=3,
        grid=hf_grid,
    )
    monkeypatch.undo()
    assert inv.reference_state_indices == (1, 2)
    assert inv.matched_target_state_indices == (2, 3)
    assert inv.centroid_energy_shift_ev == pytest.approx(sub.centroid_energy_shift_ev, abs=1e-13)
    assert inv.subspace_projection_retention == pytest.approx(
        sub.subspace_projection_retention, abs=1e-13
    )
    np.testing.assert_allclose(
        inv.physical_singular_values, sub.physical_singular_values, rtol=0.0, atol=1e-13
    )

    with pytest.raises(StateTrackingError, match="mixes outside"):
        compare_pbe0_tda_embedding_subspace(
            hf_sys,
            hf_basis,
            axial,
            tilted,
            reference_label="axial",
            target_label="tilted",
            reference_state_indices=(1, 2),
            degeneracy_tol_ev=0.05,
            ambiguity_margin=0.99,
            n_roots=3,
            grid=hf_grid,
        )
    with pytest.raises(StateTrackingError, match="splits a degenerate"):
        compare_pbe0_tda_embedding_subspace(
            hf_sys,
            hf_basis,
            axial,
            tilted,
            reference_label="axial",
            target_label="tilted",
            reference_state_indices=(1,),
            n_roots=3,
            grid=hf_grid,
        )
    with pytest.raises(StateTrackingError, match="truncated root window"):
        compare_pbe0_tda_embedding_subspace(
            hf_sys,
            hf_basis,
            axial,
            tilted,
            reference_label="axial",
            target_label="tilted",
            reference_state_indices=(1, 2),
            n_roots=2,
            grid=hf_grid,
        )

    # Particle-hole projection loss remains visible on physical_singular_values and fails closed.
    h2o_sys, h2o_basis, h2o_grid, near, full = h2o_fixture
    h2o_base = compare_pbe0_tda_embeddings(
        h2o_sys,
        h2o_basis,
        near,
        full,
        reference_label="near",
        target_label="full",
        state_index=1,
        n_roots=4,
        grid=h2o_grid,
    )
    c_rot = h2o_base.target_rks.mo_coefficients.copy()
    occ_col, vir_col = c_rot[:, 4].copy(), c_rot[:, 5].copy()
    c_rot[:, 4] = math.cos(1.05) * occ_col + math.sin(1.05) * vir_col
    c_rot[:, 5] = -math.sin(1.05) * occ_col + math.cos(1.05) * vir_col
    collapsed_tgt_rks = replace(h2o_base.target_rks, mo_coefficients=c_rot)

    for min_ov in (0.7, 0.2):
        r_seq = iter((h2o_base.reference_rks, collapsed_tgt_rks))
        t_seq = iter((h2o_base.reference_tda, h2o_base.target_tda))
        monkeypatch.setattr(emb_cmp_mod, "run_rks", lambda *a, _it=r_seq, **k: next(_it))
        monkeypatch.setattr(emb_cmp_mod, "run_ri_tda", lambda *a, _it=t_seq, **k: next(_it))
        if min_ov > 0.6:
            with pytest.raises(StateTrackingError, match="minimum physical singular value"):
                compare_pbe0_tda_embedding_subspace(
                    h2o_sys,
                    h2o_basis,
                    near,
                    full,
                    reference_label="near",
                    target_label="full",
                    reference_state_indices=(1,),
                    n_roots=4,
                    grid=h2o_grid,
                    min_overlap=min_ov,
                )
        else:
            lossy = compare_pbe0_tda_embedding_subspace(
                h2o_sys,
                h2o_basis,
                near,
                full,
                reference_label="near",
                target_label="full",
                reference_state_indices=(1,),
                n_roots=4,
                grid=h2o_grid,
                min_overlap=min_ov,
            )
            assert 0.0 < lossy.subspace_projection_retention < 0.10
            assert 0.20 < lossy.physical_singular_values[-1] < 0.30
    monkeypatch.undo()


def test_asymmetric_formaldehyde_independent_fresh_build_shift_and_gradient() -> None:
    """Verify two-field PBE0 RI-TDA shift and derivative on C1 CH2O via independent builds."""

    atoms = ("C", "O", "H", "H")
    pos0 = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.04, -0.03, 2.28],
            [0.12, 1.79, -1.08],
            [-0.18, -1.74, -1.14],
        ],
        dtype=np.float64,
    )
    mm_coords = np.array(
        [
            [0.25, 3.10, 0.60],
            [-0.30, -3.15, 0.50],
            [0.10, -0.10, 5.95],
            [-0.15, 0.12, -3.85],
        ],
        dtype=np.float64,
    )
    mm_charges = np.array([0.20, -0.10, 0.95, -0.85], dtype=np.float64)
    pool = PointChargeField(mm_coords, mm_charges)
    ref_shell = select_embedding_shell(pool, pos0[:2], (1, 1, 2, 2), cutoff_bohr=3.3)
    tgt_shell = select_embedding_shell(pool, pos0[:2], (1, 1, 2, 2), cutoff_bohr=4.2)
    ref_coords_before = ref_shell.field.coords_bohr.copy()
    tgt_coords_before = tgt_shell.field.coords_bohr.copy()
    ref_charges_before = ref_shell.field.charges.copy()
    tgt_charges_before = tgt_shell.field.charges.copy()

    sys0 = MolecularSystem.from_positions(atoms, pos0, unit="bohr")
    basis0 = load_basis(sys0, "sto-3g")
    grid0 = build_molecular_grid(sys0, level="coarse", n_radial=15, angular_degree=7)
    n_frozen = 2
    n_roots = 4

    cmp_default = compare_pbe0_tda_embeddings(
        sys0,
        basis0,
        ref_shell,
        tgt_shell,
        reference_label="side_only",
        target_label="with_axial_dipole",
        state_index=1,
        n_roots=n_roots,
        n_frozen=n_frozen,
        grid=grid0,
    )
    shift_grad = compute_pbe0_tda_embedding_shift_gradient(
        sys0,
        basis0,
        ref_shell,
        tgt_shell,
        reference_label="side_only",
        target_label="with_axial_dipole",
        state_index=1,
        n_roots=n_roots,
        n_frozen=n_frozen,
        grid=grid0,
    )
    cmp_tight = shift_grad.comparison
    assert cmp_default.reference_selected_indices == (0, 1)
    assert cmp_default.target_selected_indices == (0, 1, 2, 3)
    assert cmp_default.reference_net_charge == pytest.approx(0.10, abs=1e-15)
    assert cmp_default.target_net_charge == pytest.approx(0.20, abs=1e-15)
    assert cmp_tight.reference_state_index == 1
    assert cmp_tight.matched_target_state_index == 1
    assert cmp_tight.excitation_energy_shift_ev > 0.25
    assert 0.98 < cmp_tight.physical_overlap < 0.995

    for rks_res in (
        cmp_default.reference_rks,
        cmp_default.target_rks,
        cmp_tight.reference_rks,
        cmp_tight.target_rks,
    ):
        assert rks_res.converged
        assert rks_res.backend_used == "cpu"
        assert rks_res.grid_backend_used == "cpu"
        assert rks_res.eri_precision == "fp64"
    for tda_res in (
        cmp_default.reference_tda,
        cmp_default.target_tda,
        cmp_tight.reference_tda,
        cmp_tight.target_tda,
    ):
        assert tda_res.converged
        assert tda_res.backend_used == "cpu"
        assert tda_res.grid_backend_used == "cpu"
        assert tda_res.n_frozen == n_frozen
        assert tda_res.functional == "pbe0"
        assert tda_res.spin_state == "singlet"
    for grad_res in (shift_grad.reference_gradient, shift_grad.target_gradient):
        assert grad_res.cpks_converged
        assert grad_res.backend_used == "cpu"
        assert grad_res.grid_backend_used == "cpu"
        assert grad_res.n_frozen == n_frozen
        assert grad_res.functional == "pbe0"
        assert grad_res.spin_state == "singlet"

    # Independent fresh per-field core and RI builds at the center geometry.
    def _fresh_field_solve(sys_g, basis_g, grid_g, field, *, tight: bool):
        ints_g = build_ri_integrals(
            sys_g, basis_g, point_charges=field, eri_precision="fp64", eri_backend="cpu"
        )
        cfg_g = (
            RKSConfig(
                functional="pbe0",
                grid_level=grid_g.level,
                energy_tol=1e-12,
                density_tol=1e-10,
                grad_tol=1e-10,
                backend="cpu",
                grid_backend="cpu",
            )
            if tight
            else RKSConfig(
                functional="pbe0", grid_level=grid_g.level, backend="cpu", grid_backend="cpu"
            )
        )
        rks_g = run_rks(ints_g, basis_g, grid_g, functional="pbe0", config=cfg_g)
        tda_g = run_ri_tda(
            rks_g,
            ints_g,
            system=sys_g,
            basis=basis_g,
            grid=grid_g,
            n_roots=n_roots,
            n_frozen=n_frozen,
            tol=1e-10 if tight else 1e-7,
            backend="cpu",
            grid_backend="cpu",
        )
        return ints_g, rks_g, tda_g

    s0_raw = compute_overlap_matrix(basis0)
    t0_raw = compute_kinetic_matrix(basis0)
    vnuc0_raw = compute_nuclear_matrix(sys0.atomic_numbers, sys0.positions_bohr, basis0)
    i_ref_def, r_ref_def, t_ref_def = _fresh_field_solve(
        sys0, basis0, grid0, ref_shell.field, tight=False
    )
    i_tgt_def, r_tgt_def, t_tgt_def = _fresh_field_solve(
        sys0, basis0, grid0, tgt_shell.field, tight=False
    )
    for ints_f, shell_f in ((i_ref_def, ref_shell), (i_tgt_def, tgt_shell)):
        assert ints_f.eri_precision == "fp64"
        vmm_raw = compute_point_charge_attraction(shell_f.field, basis0, backend="cpu")
        np.testing.assert_allclose(ints_f.overlap, s0_raw, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(
            ints_f.kinetic + ints_f.nuclear, t0_raw + vnuc0_raw + vmm_raw, rtol=0.0, atol=1e-14
        )

    assert cmp_tight.reference_rks.geometry_fingerprint == i_ref_def.geometry_fingerprint
    assert cmp_tight.target_rks.geometry_fingerprint == i_tgt_def.geometry_fingerprint
    assert cmp_tight.reference_rks.basis_fingerprint == i_ref_def.basis_fingerprint
    assert cmp_tight.reference_rks.aux_basis_fingerprint == i_ref_def.aux_basis_fingerprint
    assert (
        cmp_tight.reference_rks.core_hamiltonian_fingerprint
        == i_ref_def.core_hamiltonian_fingerprint
    )
    assert (
        cmp_tight.target_rks.core_hamiltonian_fingerprint
        == i_tgt_def.core_hamiltonian_fingerprint
    )
    assert (
        cmp_tight.reference_rks.core_hamiltonian_fingerprint
        != cmp_tight.target_rks.core_hamiltonian_fingerprint
    )
    assert (
        cmp_tight.reference_rks.electronic_embedding_fingerprint
        == i_ref_def.electronic_embedding_fingerprint
    )
    assert (
        cmp_tight.target_rks.electronic_embedding_fingerprint
        == i_tgt_def.electronic_embedding_fingerprint
    )
    assert (
        cmp_tight.reference_rks.electronic_embedding_fingerprint
        != cmp_tight.target_rks.electronic_embedding_fingerprint
    )
    assert cmp_default.excitation_energy_shift_ev == pytest.approx(
        float(t_tgt_def.excitation_energies_ev[0] - t_ref_def.excitation_energies_ev[0]),
        abs=1e-12,
    )
    assert cmp_default.ground_energy_shift_ha == pytest.approx(
        float(r_tgt_def.total_energy - r_ref_def.total_energy), abs=1e-12
    )

    def _ao_transition_density(rks_res, tda_res, root0: int) -> np.ndarray:
        c_mo = rks_res.mo_coefficients
        c_act = c_mo[:, n_frozen : rks_res.n_occ]
        c_vir = c_mo[:, rks_res.n_occ : rks_res.n_mo]
        return c_act @ tda_res.amplitudes[root0] @ c_vir.T

    # Check root isolation and common-AO transition-density overlap directly in AO space.
    for side_tda in (cmp_tight.reference_tda, cmp_tight.target_tda):
        gaps_ha = np.abs(side_tda.excitation_energies[1:] - side_tda.excitation_energies[0])
        assert float(np.min(gaps_ha)) > 0.15
    t_ao_ref0 = _ao_transition_density(cmp_tight.reference_rks, cmp_tight.reference_tda, 0)
    t_ao_tgt0 = _ao_transition_density(cmp_tight.target_rks, cmp_tight.target_tda, 0)
    ao_inner = [
        float(
            np.sum(
                t_ao_ref0
                * (
                    s0_raw
                    @ _ao_transition_density(cmp_tight.target_rks, cmp_tight.target_tda, j)
                    @ s0_raw
                )
            )
        )
        for j in range(n_roots)
    ]
    assert abs(ao_inner[0]) == pytest.approx(cmp_tight.physical_overlap, abs=1e-12)
    assert math.copysign(1.0, ao_inner[0]) == cmp_tight.phase_sign
    assert max(abs(val) for val in ao_inner[1:]) < 0.15

    # Autonomous per-field run_ri_tda_gradient builds its own core, RI factors, SCF, and TDA.
    auto_grads = [
        run_ri_tda_gradient(
            sys0,
            basis0,
            functional="pbe0",
            spin_state="singlet",
            state_index=1,
            n_frozen=n_frozen,
            grid=grid0,
            point_charges=shell_f.field,
            eri_precision="fp64",
            eri_backend="cpu",
            cpks_tol=1e-10,
            cpks_max_iter=80,
            backend="cpu",
            grid_backend="cpu",
        )
        for shell_f in (ref_shell, tgt_shell)
    ]
    g_ref_auto, g_tgt_auto = auto_grads
    assert cmp_tight.excitation_energy_shift_ev == pytest.approx(
        float(g_tgt_auto.excitation_energy_ev - g_ref_auto.excitation_energy_ev), abs=1e-12
    )
    np.testing.assert_allclose(
        shift_grad.excitation_shift_gradient_ev_bohr,
        (g_tgt_auto.tda_excitation_gradient - g_ref_auto.tda_excitation_gradient)
        * _HARTREE_TO_EV,
        rtol=0.0,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        shift_grad.reference_gradient.mm_gradient,
        g_ref_auto.mm_gradient,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        shift_grad.target_gradient.mm_gradient,
        g_tgt_auto.mm_gradient,
        rtol=0.0,
        atol=1e-12,
    )

    # Central finite difference from fresh per-field builds at +/- h with fixed MM coordinates.
    direction = np.array(
        [
            [0.18, -0.12, -0.62],
            [-0.15, 0.14, 0.65],
            [-0.02, 0.19, -0.02],
            [-0.01, -0.21, -0.01],
        ],
        dtype=np.float64,
    )
    direction /= float(np.linalg.norm(direction))
    step_bohr = 1e-4

    fd_exc_shifts_ev = []
    fd_gnd_shifts_ha = []
    fd_tot_shifts_ha = []
    for sign in (1.0, -1.0):
        sys_d = MolecularSystem.from_positions(
            atoms, pos0 + sign * step_bohr * direction, unit="bohr"
        )
        basis_d = load_basis(sys_d, "sto-3g")
        grid_d = build_molecular_grid(sys_d, level="coarse", n_radial=15, angular_degree=7)
        s_cross = compute_cross_ao_overlap(basis0, basis_d)
        i_ref_d, r_ref_d, t_ref_d = _fresh_field_solve(
            sys_d, basis_d, grid_d, ref_shell.field, tight=True
        )
        _, r_tgt_d, t_tgt_d = _fresh_field_solve(
            sys_d, basis_d, grid_d, tgt_shell.field, tight=True
        )
        for side_tda_d in (t_ref_d, t_tgt_d):
            gaps_d = np.abs(side_tda_d.excitation_energies[1:] - side_tda_d.excitation_energies[0])
            assert float(np.min(gaps_d)) > 0.15

        t_ao_ref_d = _ao_transition_density(r_ref_d, t_ref_d, 0)
        t_ao_tgt_d = _ao_transition_density(r_tgt_d, t_tgt_d, 0)
        assert abs(float(np.sum(t_ao_ref0 * (s_cross @ t_ao_ref_d @ s_cross.T)))) > 0.9999
        assert abs(float(np.sum(t_ao_tgt0 * (s_cross @ t_ao_tgt_d @ s_cross.T)))) > 0.9999
        s_d = i_ref_d.overlap
        assert abs(float(np.sum(t_ao_ref_d * (s_d @ t_ao_tgt_d @ s_d)))) > 0.98

        fd_exc_shifts_ev.append(
            float(t_tgt_d.excitation_energies_ev[0] - t_ref_d.excitation_energies_ev[0])
        )
        fd_gnd_shifts_ha.append(float(r_tgt_d.total_energy - r_ref_d.total_energy))
        fd_tot_shifts_ha.append(
            float(t_tgt_d.excited_total_energies[0] - t_ref_d.excited_total_energies[0])
        )

    np.testing.assert_array_equal(ref_shell.field.coords_bohr, ref_coords_before)
    np.testing.assert_array_equal(tgt_shell.field.coords_bohr, tgt_coords_before)
    np.testing.assert_array_equal(ref_shell.field.charges, ref_charges_before)
    np.testing.assert_array_equal(tgt_shell.field.charges, tgt_charges_before)

    fd_exc_ev = (fd_exc_shifts_ev[0] - fd_exc_shifts_ev[1]) / (2.0 * step_bohr)
    fd_gnd_ha = (fd_gnd_shifts_ha[0] - fd_gnd_shifts_ha[1]) / (2.0 * step_bohr)
    fd_tot_ha = (fd_tot_shifts_ha[0] - fd_tot_shifts_ha[1]) / (2.0 * step_bohr)

    ref_g, tgt_g = shift_grad.reference_gradient, shift_grad.target_gradient
    ana_exc_ev = float(np.sum(shift_grad.excitation_shift_gradient_ev_bohr * direction))
    ana_exc_ha = float(
        np.sum((tgt_g.tda_excitation_gradient - ref_g.tda_excitation_gradient) * direction)
    )
    ana_gnd_ha = float(np.sum((tgt_g.rks_gradient - ref_g.rks_gradient) * direction))
    ana_tot_ha = float(np.sum((tgt_g.gradient - ref_g.gradient) * direction))

    assert ana_exc_ev == pytest.approx(fd_exc_ev, abs=5e-7)
    assert ana_exc_ha * _HARTREE_TO_EV == pytest.approx(ana_exc_ev, abs=1e-13)
    assert ana_gnd_ha == pytest.approx(fd_gnd_ha, abs=5e-8)
    assert ana_tot_ha == pytest.approx(fd_tot_ha, abs=5e-8)

    # Discriminate reversed target-minus-reference sign, missing eV conversion, and unsubtracted
    # ground-state nuclear derivative.
    assert abs((-ana_exc_ev) - fd_exc_ev) > 3.0
    assert abs(ana_exc_ha - fd_exc_ev) > 1.5
    assert abs(ana_tot_ha * _HARTREE_TO_EV - fd_exc_ev) > 0.9
