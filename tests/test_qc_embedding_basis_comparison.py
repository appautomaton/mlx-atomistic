"""CPU float64 tests for solver-free cross-basis PBE0 RI-TDA embedding comparisons."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import mlx_atomistic.qc.embedding_comparison as ec_mod
import mlx_atomistic.qc.integrals as int_mod
import mlx_atomistic.qc.mol_ks as ks_mod
import mlx_atomistic.qc.mol_tda_grad as grad_mod
import mlx_atomistic.qc.mol_tddft as tddft_mod
from mlx_atomistic.qc import (
    EmbeddingBasisComparisonResult,
    EmbeddingBasisFieldMatch,
    EmbeddingComparisonResult,
    MolecularSystem,
    StateTrackingError,
    compare_pbe0_tda_embedding_bases,
    compare_pbe0_tda_embedding_subspace,
    compare_pbe0_tda_embeddings,
    compute_cross_ao_overlap,
    load_basis,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    select_embedding_shell,
)
from mlx_atomistic.qc._ks_identity import KSModel
from mlx_atomistic.qc.basis import BasisSet, BasisShell
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.mol_grids import build_molecular_grid
from mlx_atomistic.qc.mol_xc import resolve_functional

type _HeFixture = tuple[
    BasisSet,
    EmbeddingComparisonResult,
    BasisSet,
    EmbeddingComparisonResult,
    np.ndarray,
    np.ndarray,
]


@pytest.fixture(scope="module")
def he_embedded_bases() -> _HeFixture:
    """Solve tiny 2-AO and 4-AO He comparisons and build exact embedded MO frames."""

    he = MolecularSystem.from_positions(("He",), np.zeros((1, 3), dtype=np.float64), unit="bohr")
    center = np.zeros(3, dtype=np.float64)

    def _mk_s(exp: float) -> BasisShell:
        return BasisShell.from_raw(
            atom_index=0,
            center_bohr=center,
            angular_momentum=0,
            exponents=np.array([exp]),
            raw_coefficients=np.array([1.0]),
            spherical=True,
        )

    sh2 = (_mk_s(2.4), _mk_s(0.7))
    sh4 = (*sh2, _mk_s(0.22), _mk_s(0.07))
    b2 = BasisSet(name="he-2s", role="orbital", spherical=True, shells=sh2, n_ao=2, max_l=0)
    b4 = BasisSet(name="he-4s", role="orbital", spherical=True, shells=sh4, n_ao=4, max_l=0)

    pool = PointChargeField([[4.0, 0.0, 0.0], [-4.0, 0.0, 0.0]], [0.20, -0.15])
    sh_ref = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2), cutoff_bohr=4.1)
    sh_tgt = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2), cutoff_bohr=4.5)
    grid = build_molecular_grid(he, level="coarse", n_radial=6, angular_degree=5)

    res2 = compare_pbe0_tda_embeddings(
        he,
        b2,
        sh_ref,
        sh_tgt,
        reference_label="in_a",
        target_label="out_a",
        n_roots=1,
        aux_basis="def2-svp-jkfit",
        grid=grid,
    )
    res4 = compare_pbe0_tda_embeddings(
        he,
        b4,
        sh_ref,
        sh_tgt,
        reference_label="in_b",
        target_label="out_b",
        n_roots=2,
        aux_basis="def2-svp-jkfit",
        grid=grid,
    )

    s22, s44 = compute_cross_ao_overlap(b2, b2), compute_cross_ao_overlap(b4, b4)
    c2 = np.linalg.inv(np.linalg.cholesky(s22)).T
    c4 = np.vstack([c2, np.zeros((2, 2), dtype=np.float64)])
    for ao_idx in (2, 3):
        e_vec = np.zeros((4, 1), dtype=np.float64)
        e_vec[ao_idx, 0] = 1.0
        v_orth = e_vec - c4 @ (c4.T @ s44 @ e_vec)
        c4 = np.hstack([c4, v_orth / float(np.sqrt((v_orth.T @ s44 @ v_orth)[0, 0]))])
    return b2, res2, b4, res4, c2, c4


def _embed_he_amplitudes(
    he_fixture: _HeFixture,
    large_root1: tuple[float, float],
    *,
    large_root2: tuple[float, float, float] = (0.0, 0.0, 1.0),
    small_sign_tgt: float = 1.0,
) -> tuple[BasisSet, EmbeddingComparisonResult, BasisSet, EmbeddingComparisonResult]:
    b2, res2_base, b4, res4_base, c2, c4 = he_fixture
    res2 = replace(
        res2_base,
        reference_rks=replace(res2_base.reference_rks, mo_coefficients=c2),
        target_rks=replace(res2_base.target_rks, mo_coefficients=c2),
        reference_tda=replace(res2_base.reference_tda, amplitudes=np.array([[[1.0]]])),
        target_tda=replace(res2_base.target_tda, amplitudes=np.array([[[small_sign_tgt]]])),
    )
    amps4 = np.array([[[large_root1[0], large_root1[1], 0.0]], [list(large_root2)]], dtype=float)
    res4 = replace(
        res4_base,
        reference_rks=replace(res4_base.reference_rks, mo_coefficients=c4),
        target_rks=replace(res4_base.target_rks, mo_coefficients=c4),
        reference_tda=replace(res4_base.reference_tda, amplitudes=amps4),
        target_tda=replace(res4_base.target_tda, amplitudes=amps4),
    )
    return b2, res2, b4, res4


@pytest.fixture(scope="module")
def h2o_basis_fixture() -> dict[str, object]:
    """Solve tiny fixed-geometry H2O two-field comparisons across orbital and aux bases."""

    h2o = MolecularSystem.from_positions(
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.0, 1.430, 1.108], [0.0, -1.430, 1.108]],
        unit="bohr",
    )
    pool = PointChargeField(
        [[3.5, 0.2, 0.0], [-3.5, -0.2, 0.0], [0.3, -0.4, -4.2], [-0.3, 0.4, 5.2]],
        [0.35, -0.05, -1.20, 1.20],
    )
    sh_ref = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (10, 10, 20, 20), cutoff_bohr=3.8)
    sh_tgt = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (10, 10, 20, 20), cutoff_bohr=6.0)
    grid = build_molecular_grid(h2o, level="coarse", n_radial=15, angular_degree=7)
    b_sto = load_basis(h2o, "sto-3g", spherical=True)
    b_631 = load_basis(h2o, "6-31g*", spherical=True)
    common = dict(state_index=1, n_roots=4, n_frozen=1, grid=grid)
    return {
        "system": h2o,
        "b_sto": b_sto,
        "b_631": b_631,
        "res_sto": compare_pbe0_tda_embeddings(
            h2o,
            b_sto,
            sh_ref,
            sh_tgt,
            reference_label="r5",
            target_label="r8",
            aux_basis="def2-svp-jkfit",
            **common,
        ),
        "res_631_svp": compare_pbe0_tda_embeddings(
            h2o,
            b_631,
            sh_ref,
            sh_tgt,
            reference_label="shell_5",
            target_label="shell_8",
            aux_basis="def2-svp-jkfit",
            **common,
        ),
        "res_631_tzvp": compare_pbe0_tda_embeddings(
            h2o,
            b_631,
            sh_ref,
            sh_tgt,
            reference_label="shell_5",
            target_label="shell_8",
            aux_basis="def2-tzvp-jkfit",
            **common,
        ),
    }


@pytest.fixture(scope="module")
def hf_pi_subspace_fixture() -> dict[str, object]:
    """Solve linear HF Pi-doublet (k=2) embedding subspace across two orbital bases."""

    hf = MolecularSystem.from_positions(
        ("F", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 1.733]], unit="bohr"
    )
    t = 0.65
    coords = [
        [0.0, 0.0, -3.5],
        [4.2 * np.cos(t), 4.2 * np.sin(t), 0.0],
        [-4.2 * np.cos(t), -4.2 * np.sin(t), 0.0],
    ]
    pool = PointChargeField(coords, [0.25, 0.30, -0.30])
    sh_ax = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2, 2), cutoff_bohr=3.6)
    sh_ti = select_embedding_shell(pool, [[0.0, 0.0, 0.0]], (1, 2, 2), cutoff_bohr=5.0)
    grid = build_molecular_grid(hf, level="coarse", n_radial=15, angular_degree=7)
    b_sto = load_basis(hf, "sto-3g", spherical=True)
    b_631 = load_basis(hf, "6-31g*", spherical=True)
    common = dict(
        reference_label="axial",
        target_label="tilted",
        reference_state_indices=(1, 2),
        n_frozen=1,
        aux_basis="def2-svp-jkfit",
        grid=grid,
    )
    return {
        "b_sto": b_sto,
        "b_631": b_631,
        "sub_sto": compare_pbe0_tda_embedding_subspace(
            hf, b_sto, sh_ax, sh_ti, n_roots=3, **common
        ),
        "sub_631": compare_pbe0_tda_embedding_subspace(
            hf, b_631, sh_ax, sh_ti, n_roots=4, **common
        ),
    }


def test_projection_loss_2pct_control_and_threshold_separation(
    he_embedded_bases: _HeFixture,
) -> None:
    """Verify the 2% retained control and strict separation of overlap vs retention."""

    b2, res2, b4, res4 = _embed_he_amplitudes(
        he_embedded_bases, (float(np.sqrt(0.02)), float(np.sqrt(0.98))), small_sign_tgt=-1.0
    )
    projected_row = project_cis_amplitudes_across_geometries(
        res4.reference_tda.amplitudes[:1],
        c_occ_ref=res4.reference_rks.mo_coefficients[:, :1],
        c_vir_ref=res4.reference_rks.mo_coefficients[:, 1:],
        c_occ_target=res2.reference_rks.mo_coefficients[:, :1],
        c_vir_target=res2.reference_rks.mo_coefficients[:, 1:],
        ao_overlap_ref_target=compute_cross_ao_overlap(b4, b2),
    )
    renorm = match_excited_states(projected_row, res2.reference_tda.amplitudes)
    assert float(renorm.assigned_overlaps[0]) == pytest.approx(1.0, abs=1e-12)

    for lhs, lb, rhs, rb in ((res4, b4, res2, b2), (res2, b2, res4, b4)):
        with pytest.raises(StateTrackingError, match="min_overlap"):
            compare_pbe0_tda_embedding_bases(lhs, lb, rhs, rb, min_overlap=0.7)

    inspected = compare_pbe0_tda_embedding_bases(res4, b4, res2, b2, min_overlap=0.1)
    for fm in (inspected.reference_field_match, inspected.target_field_match):
        assert fm.min_singular_value == pytest.approx(np.sqrt(0.02), abs=1e-12)
        assert fm.reference_in_target_retention == pytest.approx(0.02, abs=1e-12)
        assert fm.target_in_reference_retention == pytest.approx(1.0, abs=1e-12)
        assert fm.captured_weight == pytest.approx(0.02, abs=1e-12)

    b2_m, res2_m, b4_m, res4_m = _embed_he_amplitudes(
        he_embedded_bases, (0.8, 0.6), small_sign_tgt=-1.0
    )
    accepted = compare_pbe0_tda_embedding_bases(res4_m, b4_m, res2_m, b2_m, min_overlap=0.70)
    assert accepted.reference_field_match.min_singular_value == pytest.approx(0.80, abs=1e-12)
    assert accepted.reference_field_match.reference_in_target_retention == pytest.approx(
        0.64, abs=1e-12
    )
    with pytest.raises(StateTrackingError, match="min_retention"):
        compare_pbe0_tda_embedding_bases(
            res4_m, b4_m, res2_m, b2_m, min_overlap=0.70, min_retention=0.70
        )


def test_h2o_orbital_and_aux_basis_comparison_with_solver_spies(
    h2o_basis_fixture: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm zero solver/integral rebuilds, single cross-AO overlap, and swap symmetries."""

    b_sto, b_631 = h2o_basis_fixture["b_sto"], h2o_basis_fixture["b_631"]
    res_sto = h2o_basis_fixture["res_sto"]
    res_631_svp = h2o_basis_fixture["res_631_svp"]
    res_631_tzvp = h2o_basis_fixture["res_631_tzvp"]
    assert isinstance(b_sto, BasisSet) and isinstance(b_631, BasisSet)
    assert isinstance(res_sto, EmbeddingComparisonResult)
    assert isinstance(res_631_svp, EmbeddingComparisonResult)
    assert isinstance(res_631_tzvp, EmbeddingComparisonResult)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("solver or integral routine must not be called")

    for mod, attr in (
        (ec_mod, "run_rks"),
        (ec_mod, "run_ri_tda"),
        (ec_mod, "run_ri_tda_gradient"),
        (ec_mod, "build_ri_integrals"),
        (ks_mod, "run_rks"),
        (tddft_mod, "run_ri_tda"),
        (grad_mod, "run_ri_tda_gradient"),
        (int_mod, "build_ri_integrals"),
        (int_mod, "compute_overlap_matrix"),
        (int_mod, "compute_kinetic_matrix"),
        (int_mod, "compute_nuclear_matrix"),
        (int_mod, "compute_point_charge_attraction"),
    ):
        monkeypatch.setattr(mod, attr, _forbid)

    overlap_calls = 0
    real_cross_overlap = ec_mod.compute_cross_ao_overlap

    def _counted_overlap(ref_b: BasisSet, tgt_b: BasisSet) -> np.ndarray:
        nonlocal overlap_calls
        overlap_calls += 1
        return real_cross_overlap(ref_b, tgt_b)

    monkeypatch.setattr(ec_mod, "compute_cross_ao_overlap", _counted_overlap)

    ab = compare_pbe0_tda_embedding_bases(res_sto, b_sto, res_631_svp, b_631)
    ba = compare_pbe0_tda_embedding_bases(res_631_svp, b_631, res_sto, b_sto)
    aux_cmp = compare_pbe0_tda_embedding_bases(res_631_svp, b_631, res_631_tzvp, b_631)
    assert overlap_calls == 3
    assert isinstance(ab, EmbeddingBasisComparisonResult)
    assert isinstance(ab.reference_field_match, EmbeddingBasisFieldMatch)
    assert ab.shift_difference_ev == pytest.approx(
        res_631_svp.excitation_energy_shift_ev - res_sto.excitation_energy_shift_ev, abs=1e-12
    )
    assert ab.shift_difference_ev == pytest.approx(-ba.shift_difference_ev, abs=1e-12)
    assert ab.reference_field_match.reference_in_target_retention == pytest.approx(
        ba.reference_field_match.target_in_reference_retention, abs=1e-12
    )
    assert aux_cmp.reference_field_match.min_singular_value > 0.999

    s_ab = real_cross_overlap(b_sto, b_631)
    c_a, c_b = res_sto.reference_rks.mo_coefficients, res_631_svp.reference_rks.mo_coefficients
    n_oa, n_ob = res_sto.reference_rks.n_occ, res_631_svp.reference_rks.n_occ
    t_a = c_a[:, 1:n_oa] @ res_sto.reference_tda.amplitudes[0] @ c_a[:, n_oa:].T
    t_b = c_b[:, 1:n_ob] @ res_631_svp.reference_tda.amplitudes[0] @ c_b[:, n_ob:].T
    assert ab.reference_field_match.min_singular_value == pytest.approx(
        abs(float(np.trace(t_a.T @ s_ab @ t_b @ s_ab.T))), abs=1e-12
    )


def test_root_swap_and_sign_invariance_and_wrong_root_rejection(
    h2o_basis_fixture: dict[str, object],
) -> None:
    """Confirm invariance under root permutation + sign flips and reject wrong root."""

    b_sto, b_631 = h2o_basis_fixture["b_sto"], h2o_basis_fixture["b_631"]
    res_sto, res_631 = h2o_basis_fixture["res_sto"], h2o_basis_fixture["res_631_svp"]
    assert isinstance(b_sto, BasisSet) and isinstance(b_631, BasisSet)
    assert isinstance(res_sto, EmbeddingComparisonResult)
    assert isinstance(res_631, EmbeddingComparisonResult)

    baseline = compare_pbe0_tda_embedding_bases(res_sto, b_sto, res_631, b_631)
    c_mod = res_631.target_rks.mo_coefficients.copy()
    c_mod[:, 1] *= -1.0
    tda_orig = res_631.target_tda
    perm = [1, 0, *range(2, int(tda_orig.excitation_energies.shape[0]))]
    amps_mod = tda_orig.amplitudes.copy()
    amps_mod[:, 0, :] *= -1.0
    amps_mod[0] *= -1.0
    tda_perm = replace(
        tda_orig,
        excitation_energies=tda_orig.excitation_energies[perm],
        excitation_energies_ev=tda_orig.excitation_energies_ev[perm],
        excited_total_energies=tda_orig.excited_total_energies[perm],
        amplitudes=amps_mod[perm],
    )
    new_idx = perm.index(res_631.matched_target_state_index - 1) + 1
    res_perm = replace(
        res_631,
        matched_target_state_index=new_idx,
        target_rks=replace(res_631.target_rks, mo_coefficients=c_mod),
        target_tda=tda_perm,
    )
    swapped = compare_pbe0_tda_embedding_bases(res_sto, b_sto, res_perm, b_631)
    assert swapped.shift_difference_ev == pytest.approx(baseline.shift_difference_ev, abs=1e-12)
    assert swapped.target_field_match.min_singular_value == pytest.approx(
        baseline.target_field_match.min_singular_value, abs=1e-12
    )

    wrong_idx = 1 if new_idx == 2 else 2
    wrong_shift = float(
        tda_perm.excitation_energies_ev[wrong_idx - 1]
        - res_631.reference_tda.excitation_energies_ev[res_631.reference_state_index - 1]
    )
    res_wrong = replace(
        res_perm, matched_target_state_index=wrong_idx, excitation_energy_shift_ev=wrong_shift
    )
    with pytest.raises(StateTrackingError):
        compare_pbe0_tda_embedding_bases(res_sto, b_sto, res_wrong, b_631)


def test_rotated_subspace_cluster_invariance_and_split_rejection(
    hf_pi_subspace_fixture: dict[str, object],
) -> None:
    """Confirm O(2) orthogonal rotation invariance on HF Pi doublet and reject split."""

    b_sto, b_631 = hf_pi_subspace_fixture["b_sto"], hf_pi_subspace_fixture["b_631"]
    sub_sto, sub_631 = hf_pi_subspace_fixture["sub_sto"], hf_pi_subspace_fixture["sub_631"]
    assert isinstance(b_sto, BasisSet) and isinstance(b_631, BasisSet)

    base = compare_pbe0_tda_embedding_bases(sub_sto, b_sto, sub_631, b_631)
    assert base.subspace_rank == 2
    assert base.reference_field_match == replace(base.reference_field_match)
    assert not base.reference_field_match.overlap_block.flags.writeable

    rot = np.array([[np.cos(0.63), np.sin(0.63)], [np.sin(0.63), -np.cos(0.63)]], dtype=float)
    i0, i1 = (i - 1 for i in sub_631.matched_target_state_indices)
    amps_rot = sub_631.target_tda.amplitudes.copy()
    amps_rot[[i0, i1]] = (rot @ amps_rot[[i0, i1]].reshape(2, -1)).reshape(2, *amps_rot.shape[1:])
    sub_rot = replace(sub_631, target_tda=replace(sub_631.target_tda, amplitudes=amps_rot))
    rotated = compare_pbe0_tda_embedding_bases(sub_sto, b_sto, sub_rot, b_631)
    assert rotated.shift_difference_ev == pytest.approx(base.shift_difference_ev, abs=1e-12)
    assert np.allclose(
        rotated.target_field_match.physical_singular_values,
        base.target_field_match.physical_singular_values,
        atol=1e-12,
    )
    assert rotated.target_field_match.captured_weight == pytest.approx(
        base.target_field_match.captured_weight, abs=1e-12
    )

    def _split_first(sub: object) -> object:
        t0 = sub.matched_target_state_indices[0]  # type: ignore[attr-defined]
        shift0 = float(
            sub.target_tda.excitation_energies_ev[t0 - 1]  # type: ignore[attr-defined]
            - sub.reference_tda.excitation_energies_ev[0]  # type: ignore[attr-defined]
        )
        return replace(
            sub,  # type: ignore[arg-type]
            reference_state_indices=(1,),
            matched_target_state_indices=(t0,),
            centroid_energy_shift_ev=shift0,
        )

    with pytest.raises(StateTrackingError, match="splits a degenerate or mixed cluster"):
        compare_pbe0_tda_embedding_bases(_split_first(sub_sto), b_sto, _split_first(sub_631), b_631)  # type: ignore[arg-type]


def test_projection_is_admitted_once_before_either_field(
    hf_pi_subspace_fixture: dict[str, object],
    he_embedded_bases: _HeFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm one projection request that covers its arrays and refuses before them."""

    names = ("sub_631", "b_631", "sub_sto", "b_sto")
    doublet = [hf_pi_subspace_fixture[name] for name in names]
    b2, res2, b4, res4 = _embed_he_amplitudes(he_embedded_bases, (0.8, 0.6))
    requests: list[int] = []
    rows: list[int] = []
    held: list[int] = []
    denied: list[int] = []
    real_project = ec_mod.project_cis_amplitudes_across_geometries

    def _admit(*, additional_bytes: int) -> None:
        requests.append(additional_bytes)
        if len(requests) in denied:
            raise MemoryError("insufficient headroom")

    def _project(amplitudes: np.ndarray, **arrays: np.ndarray) -> np.ndarray:
        assert len(requests) == 2
        projected = real_project(amplitudes, **arrays)
        copies = sum(array.nbytes for array in arrays.values() if not array.flags.c_contiguous)
        (n_ao, n_virt), n_new = arrays["c_vir_ref"].shape, arrays["c_vir_target"].shape[1]
        n_occ = arrays["c_occ_ref"].shape[1]
        # The second direction still holds the selected and projected rows of the first.
        earlier = rows[-1] if len(rows) % 2 else 0
        rows.append(amplitudes.nbytes + projected.nbytes)
        # The half-transformed occupied map is gone before the virtual map exists.
        virtual_stage = 8 * n_virt * n_new + max(8 * n_new * n_ao, rows[-1])
        peak = 8 * n_occ**2 + max(8 * n_occ * n_ao, virtual_stage)
        held.append(earlier + amplitudes.nbytes + copies + peak)
        return projected

    monkeypatch.setattr(ec_mod._admission, "admit", _admit)
    monkeypatch.setattr(ec_mod, "project_cis_amplitudes_across_geometries", _project)
    # The peak comes from the projected rows, from the half-transformed occupied map in
    # the minimal basis pair, or from the half-transformed virtual map for He.
    small = doublet[2:]
    for inputs in (doublet, small + doublet[:2], small * 2, [res4, b4, res2, b2]):
        requests.clear()
        held.clear()
        compare_pbe0_tda_embedding_bases(*inputs)  # type: ignore[arg-type]
        assert (len(requests), len(held)) == (2, 4)
        assert max(held) <= requests[1] < 1.1 * max(held)

    requests.clear()
    denied.append(2)
    with pytest.raises(MemoryError, match="insufficient headroom"):
        compare_pbe0_tda_embedding_bases(res4, b4, res2, b2)
    assert len(held) == 4


def test_provenance_truncation_and_leakage_rejections(
    h2o_basis_fixture: dict[str, object],
    hf_pi_subspace_fixture: dict[str, object],
    he_embedded_bases: _HeFixture,
) -> None:
    """Confirm provenance mismatches raise ValueError and truncation/leakage fail closed."""

    h2o = h2o_basis_fixture["system"]
    b_sto, b_631 = h2o_basis_fixture["b_sto"], h2o_basis_fixture["b_631"]
    res_sto, r6 = h2o_basis_fixture["res_sto"], h2o_basis_fixture["res_631_svp"]
    sub_631 = hf_pi_subspace_fixture["sub_631"]
    assert isinstance(h2o, MolecularSystem)
    assert isinstance(b_sto, BasisSet) and isinstance(b_631, BasisSet)
    assert isinstance(res_sto, EmbeddingComparisonResult) and isinstance(
        r6, EmbeddingComparisonResult
    )

    aux_b = load_basis(h2o, "def2-svp-jkfit")
    cart_b = load_basis(h2o, "6-31g*", spherical=False)
    moved_shells = tuple(
        replace(s, center_bohr=s.center_bohr + np.array([0.05, 0.0, 0.0])) for s in b_631.shells
    )
    moved_b = replace(b_631, shells=moved_shells)

    g2 = build_molecular_grid(h2o, level="coarse", n_radial=10, angular_degree=5)
    m2 = KSModel.from_inputs(resolve_functional("pbe0"), 1e-12, g2)
    r6_g2 = replace(
        r6,
        reference_rks=replace(r6.reference_rks, grid_points=g2.n_grid, ks_model=m2),
        reference_tda=replace(
            r6.reference_tda, scf_model=m2.without_grid(), response_model=m2.without_grid()
        ),
    )
    swapped_tda_shift = float(
        r6.reference_tda.excitation_energies_ev[r6.matched_target_state_index - 1]
        - r6.reference_tda.excitation_energies_ev[r6.reference_state_index - 1]
    )
    r6_swapped_tda = replace(
        r6, target_tda=r6.reference_tda, excitation_energy_shift_ev=swapped_tda_shift
    )
    r6_no_aux = replace(
        r6,
        reference_rks=replace(r6.reference_rks, aux_basis_fingerprint=None),
        target_rks=replace(r6.target_rks, aux_basis_fingerprint=None),
    )

    def _relabel_alpha(res: EmbeddingComparisonResult) -> EmbeddingComparisonResult:
        assert res.reference_rks.ks_model is not None
        fake_spec = replace(res.reference_rks.ks_model.functional, hf_exchange_alpha=0.5)
        fake_m = replace(res.reference_rks.ks_model, functional=fake_spec)
        fake_m_nogrid = fake_m.without_grid()
        return replace(
            res,
            reference_rks=replace(res.reference_rks, ks_model=fake_m),
            target_rks=replace(res.target_rks, ks_model=fake_m),
            reference_tda=replace(
                res.reference_tda, scf_model=fake_m_nogrid, response_model=fake_m_nogrid
            ),
            target_tda=replace(
                res.target_tda, scf_model=fake_m_nogrid, response_model=fake_m_nogrid
            ),
        )

    amps_doubled = r6.target_tda.amplitudes.copy()
    amps_doubled[r6.matched_target_state_index - 1] *= 2.0
    r6_doubled = replace(r6, target_tda=replace(r6.target_tda, amplitudes=amps_doubled))

    bad_cases = [
        (res_sto, aux_b, r6, b_631, "orbital BasisSet"),
        (res_sto, b_sto, r6, cart_b, "spherical"),
        (res_sto, b_sto, r6, moved_b, "shell centers"),
        (res_sto, b_631, r6, b_631, "basis_fingerprint"),
        (res_sto, b_sto, sub_631, b_631, "subspace rank mismatch"),
        (res_sto, b_sto, replace(r6, reference_selected_indices=(0,)), b_631, "selected MM"),
        (res_sto, b_sto, replace(r6, reference_net_charge=0.99), b_631, "net MM charges"),
        (
            res_sto,
            b_sto,
            replace(r6, reference_rks=replace(r6.reference_rks, converged=False)),
            b_631,
            "not converged",
        ),
        (res_sto, b_sto, r6_swapped_tda, b_631, "ground_energy"),
        (res_sto, b_sto, r6_no_aux, b_631, "auxiliary basis"),
        (_relabel_alpha(res_sto), b_sto, _relabel_alpha(r6), b_631, "canonical 'pbe0'"),
        (res_sto, b_sto, r6_doubled, b_631, "orthonormal unit vectors"),
        (
            res_sto,
            b_sto,
            replace(
                r6,
                reference_rks=replace(r6.reference_rks, geometry_fingerprint="other"),
                target_rks=replace(r6.target_rks, geometry_fingerprint="other"),
            ),
            b_631,
            "geometry_fingerprint",
        ),
        (
            res_sto,
            b_sto,
            replace(
                r6,
                reference_tda=replace(r6.reference_tda, spin_state="triplet"),
                target_tda=replace(r6.target_tda, spin_state="triplet"),
            ),
            b_631,
            "spin_state",
        ),
        (res_sto, b_sto, r6_g2, b_631, "quadrature grid"),
        (
            res_sto,
            b_sto,
            replace(r6, reference_rks=replace(r6.reference_rks, grid_points=999)),
            b_631,
            "ks_model",
        ),
        (
            res_sto,
            b_sto,
            replace(
                r6,
                reference_rks=replace(r6.reference_rks, electronic_embedding_fingerprint="other"),
            ),
            b_631,
            "electronic_embedding_fingerprint",
        ),
        (
            res_sto,
            b_sto,
            replace(
                r6,
                reference_rks=replace(
                    r6.reference_rks,
                    nuclear_repulsion_energy=r6.reference_rks.nuclear_repulsion_energy + 0.05,
                ),
            ),
            b_631,
            "nuclear_repulsion_energy",
        ),
    ]
    for r_res, r_b, t_res, t_b, pattern in bad_cases:
        with pytest.raises(ValueError, match=pattern):
            compare_pbe0_tda_embedding_bases(r_res, r_b, t_res, t_b)

    tda_1 = replace(
        r6.reference_tda,
        excitation_energies=r6.reference_tda.excitation_energies[:1],
        excitation_energies_ev=r6.reference_tda.excitation_energies_ev[:1],
        excited_total_energies=r6.reference_tda.excited_total_energies[:1],
        amplitudes=r6.reference_tda.amplitudes[:1],
    )
    with pytest.raises(StateTrackingError, match="truncated root window"):
        compare_pbe0_tda_embedding_bases(res_sto, b_sto, replace(r6, reference_tda=tda_1), b_631)

    s_comp = float(np.sqrt(1.0 - 0.72**2))
    b2, res2, b4, res4 = _embed_he_amplitudes(
        he_embedded_bases, (0.72, s_comp), large_root2=(s_comp, -0.72, 0.0)
    )
    with pytest.raises(StateTrackingError, match="mixes outside the matched selection"):
        compare_pbe0_tda_embedding_bases(
            res4, b4, res2, b2, min_overlap=0.70, ambiguity_margin=0.05
        )
