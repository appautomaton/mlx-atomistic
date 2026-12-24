"""Regression and GPU-residency tests for Wave E non-QC Metal GPU fixes."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._bioemu2_model import weighted_rigid_align
from mlx_atomistic.analysis import compute_local_electric_field
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.dft.fft import fft3, fft_backend, ifft3
from mlx_atomistic.gbsa import GBSAForcePotential
from mlx_atomistic.mlip_graph import CandidateGraph, CandidateGraphManager
from mlx_atomistic.mlmm import CovalentMLMMForceTerm, LinkAtomSpec
from mlx_atomistic.neighbors import build_neighbor_list
from mlx_atomistic.pet import PETForceTerm, _sum_scaled_compensated
from mlx_atomistic.pme import PMEConfig, pme_coulomb_energy_forces
from tests.helpers.pet_synthetic import synthetic_weights as make_pet_weights


def _np_kabsch_ref(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    w = (weights * mask)[..., None]
    w_sum = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    sc = src - np.sum(w * src, axis=1, keepdims=True) / w_sum
    dc = dst - np.sum(w * dst, axis=1, keepdims=True) / w_sum
    cov = np.einsum("bni,bnj->bij", w * dc, sc)
    u, _, vt = np.linalg.svd(cov)
    det = np.linalg.det(u @ vt)
    u_s = u.copy()
    u_s[det < 0.0, :, 2] *= -1.0
    rot = u_s @ vt
    aligned = np.einsum("bni,bji->bnj", sc, rot) + np.sum(w * dst, axis=1, keepdims=True) / w_sum
    return aligned, rot


def test_bioemu2_weighted_rigid_align_runs_without_cpu_svd(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(77)
    src = rng.normal(size=(6, 12, 3)).astype(np.float64)
    weights = rng.uniform(0.2, 2.5, size=(6, 12)).astype(np.float64)
    mask = np.ones((6, 12), dtype=bool)
    mask[:, 9:] = False
    dst = np.empty_like(src)
    for b in range(6):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if (b % 2 == 0 and np.linalg.det(q) < 0) or (b % 2 == 1 and np.linalg.det(q) > 0):
            q[:, 0] *= -1.0
        dst[b] = src[b] @ q.T + rng.normal(scale=0.05, size=(12, 3))
    ref_aligned, ref_rot = _np_kabsch_ref(src, dst, weights, mask)

    def _forbid_svd(*args: object, **kwargs: object) -> object:
        raise AssertionError("weighted_rigid_align must not call np.linalg.svd on CPU")

    monkeypatch.setattr(np.linalg, "svd", _forbid_svd)
    aligned, rot, _ = weighted_rigid_align(
        mx.array(src, dtype=mx.float32),
        mx.array(dst, dtype=mx.float32),
        mx.array(weights, dtype=mx.float32),
        mx.array(mask, dtype=mx.bool_),
    )
    mx.eval(aligned, rot)
    rot_np = np.asarray(rot, dtype=np.float64)
    aligned_np = np.asarray(aligned, dtype=np.float64)
    for b in range(6):
        assert np.linalg.norm(rot_np[b].T @ rot_np[b] - np.eye(3)) < 1e-5
        assert abs(np.linalg.det(rot_np[b]) - 1.0) < 1e-5
    np.testing.assert_allclose(rot_np, ref_rot, atol=2e-4, rtol=0.0)
    np.testing.assert_allclose(aligned_np[:, :9, :], ref_aligned[:, :9, :], atol=2e-4, rtol=0.0)

    # Empty batch must return empty (0, 3, 3) cleanly without argmax errors.
    empty_a, empty_r, empty_t = weighted_rigid_align(
        mx.zeros((0, 4, 3), dtype=mx.float32),
        mx.zeros((0, 4, 3), dtype=mx.float32),
        mx.zeros((0, 4), dtype=mx.float32),
        mx.zeros((0, 4), dtype=mx.bool_),
    )
    mx.eval(empty_a, empty_r, empty_t)
    assert tuple(empty_r.shape) == (0, 3, 3)


def test_mlip_graph_device_finiteness_fp16_and_pet_far_origin_virial() -> None:
    cell = Cell.orthorhombic([8.0, 8.5, 9.0])
    pos = mx.array(
        [[1.0, 1.0, 1.0], [1.9, 1.0, 1.0], [1.0, 1.9, 1.0], [4.5, 4.5, 4.5]],
        dtype=mx.float32,
    )
    mgr = CandidateGraphManager(cutoff=3.0, skin=0.5, active_indices=[0, 1, 2])
    graph, _ = mgr.update_and_edge_vectors(pos, cell)

    # Non-finite active or inactive atoms must raise ValueError on all device entrypoints.
    pos_inactive_nan = mx.array(
        [[1.0, 1.0, 1.0], [1.9, 1.0, 1.0], [1.0, 1.9, 1.0], [np.nan, 4.5, 4.5]],
        dtype=mx.float32,
    )
    with pytest.raises(ValueError, match="finite"):
        graph.covers(pos_inactive_nan, cell)
    with pytest.raises(ValueError, match="finite"):
        graph.edge_vectors(pos_inactive_nan, cell)
    with pytest.raises(ValueError, match="finite"):
        mgr.update_and_edge_vectors(pos_inactive_nan, cell)

    # FP16 output with coordinates beyond FP16 max (65504) must unwrap in FP32 before casting.
    far_pos = pos + mx.array([1.0e5, -1.0e5, 1.0e5], dtype=mx.float32)
    vec_f16 = graph.edge_vectors(far_pos, cell, dtype=mx.float16)
    mx.eval(vec_f16)
    assert np.all(np.isfinite(np.asarray(vec_f16)))

    # Empty compensated energy sum returns finite scalar 0.
    zero_e = _sum_scaled_compensated(mx.zeros((0,), dtype=mx.float32), mx.float32)
    mx.eval(zero_e)
    assert float(zero_e.item()) == 0.0

    # FP64 NumPy rigid-molecule virial stays translationally invariant at 1e6 A offset.
    weights = make_pet_weights()
    numbers = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    mols = [0, 0, 0, 1, 1, 1]
    base_np = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.96, 1.0, 1.0],
            [0.76, 1.92, 1.0],
            [4.5, 4.5, 4.5],
            [5.46, 4.5, 4.5],
            [4.26, 5.42, 4.5],
        ],
        dtype=np.float64,
    )
    term = PETForceTerm(weights, numbers, skin=0.5)
    v_origin = np.asarray(term.analytic_virial_tensor(base_np, cell=cell, molecule_ids=mols))
    v_shifted = np.asarray(
        term.analytic_virial_tensor(base_np + 1.0e6, cell=cell, molecule_ids=mols)
    )
    np.testing.assert_allclose(v_shifted, v_origin, atol=1e-4, rtol=1e-4)


def test_mlip_graph_and_pet_avoid_host_follow_on_cache_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = make_pet_weights()
    numbers = np.array([8, 1, 1, 6], dtype=np.int32)
    cell = Cell.orthorhombic([8.0, 8.5, 9.0])
    pos0 = mx.array(
        [[1.0, 1.0, 1.0], [1.9, 1.0, 1.0], [1.0, 1.9, 1.0], [4.5, 4.5, 4.5]],
        dtype=mx.float32,
    )
    delta = mx.array(
        [[0.02, -0.01, 0.01], [0.0, 0.01, -0.01], [0.0, 0.0, 0.0], [0.01, 0.0, 0.0]],
        dtype=mx.float32,
    )
    pos1 = pos0 + delta

    term = PETForceTerm(weights, numbers, skin=0.5)
    e0, f0, v0 = term.energy_forces_virial(pos0, cell)
    mx.eval(e0, f0, v0)
    assert term._graphs.rebuild_count == 1

    # On a cache-hit FP32 MLX step, neither CandidateGraph._follow nor np.add.at should run.
    def _forbid_follow(*args: object, **kwargs: object) -> object:
        raise AssertionError("cache-hit FP32 MLX step must not call host CandidateGraph._follow")

    def _forbid_add_at(*args: object, **kwargs: object) -> object:
        raise AssertionError("_with_rigid_molecules must not use CPU np.add.at")

    monkeypatch.setattr(CandidateGraph, "_follow", _forbid_follow)
    monkeypatch.setattr(np.add, "at", _forbid_add_at)

    e1, f1, v1 = term.energy_forces_virial(pos1, cell)
    v1_mol = term.analytic_virial_tensor(pos1, cell=cell, molecule_ids=[0, 0, 0, 1])
    mx.eval(e1, f1, v1, v1_mol)
    assert term._graphs.rebuild_count == 1
    assert np.isfinite(float(e1.item()))
    assert np.all(np.isfinite(np.asarray(f1)))
    assert np.all(np.isfinite(np.asarray(v1_mol)))


def test_covalent_mlmm_triclinic_avoids_cpu_matrix_inv(monkeypatch: pytest.MonkeyPatch) -> None:
    cell = Cell.triclinic([[18.0, 0.0, 0.0], [3.0, 17.5, 0.0], [1.5, 2.0, 16.5]])
    positions = mx.array(
        [[2.0, 2.0, 2.0], [3.4, 2.1, 2.0], [4.9, 2.2, 2.0]],
        dtype=mx.float32,
    )

    def _dummy_active(coords: mx.array, z: mx.array | None) -> tuple[mx.array, mx.array]:
        del z
        return mx.sum(coords * coords), -2.0 * coords

    term = CovalentMLMMForceTerm(
        _dummy_active,
        active_indices=[0, 1],
        link_specs=[LinkAtomSpec(q1_local=1, q1_global=1, m1_global=2, scale=0.72)],
        atom_count=3,
        atomic_numbers=[6, 6, 1],
        active_bonds=[[0, 1]],
    )

    def _forbid_inv(*args: object, **kwargs: object) -> object:
        raise AssertionError("triclinic FP32 covalent unwrapping must not call np.linalg.inv")

    monkeypatch.setattr(np.linalg, "inv", _forbid_inv)
    energy, forces = term.energy_forces(positions, cell=cell)
    mx.eval(energy, forces)
    assert np.isfinite(float(energy.item()))
    assert np.all(np.isfinite(np.asarray(forces)))


def test_triclinic_pme_electric_field_uses_mlx_fft_not_numpy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cell = Cell.triclinic([[22.0, 0.0, 0.0], [4.0, 21.0, 0.0], [1.5, 2.5, 20.0]])
    positions = np.array(
        [
            [2.0, 3.0, 4.0],
            [5.5, 6.0, 7.0],
            [11.0, 9.0, 8.0],
            [14.0, 15.0, 12.0],
        ],
        dtype=np.float64,
    )
    charges = np.array([0.8, -0.8, 0.5, -0.5], dtype=np.float64)
    probes = np.array([[8.0, 7.5, 9.0]], dtype=np.float64)

    ewald_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell,
        mode="ewald",
        cutoff=8.0,
        alpha=0.35,
        kmax=6,
    )

    def _forbid_np_fft(*args: object, **kwargs: object) -> object:
        raise AssertionError("triclinic PME field must use MLX FFT, not np.fft.fftn")

    monkeypatch.setattr(np.fft, "fftn", _forbid_np_fft)
    monkeypatch.setattr(np.fft, "ifftn", _forbid_np_fft)

    pme_res = compute_local_electric_field(
        positions,
        charges,
        probes,
        cell=cell,
        mode="pme",
        cutoff=8.0,
        alpha=0.35,
        pme_mesh_shape=(48, 48, 48),
        pme_order=5,
    )
    np.testing.assert_allclose(pme_res.field_mv_cm, ewald_res.field_mv_cm, rtol=5e-3, atol=5e-2)


def test_dft_fft_uses_mlx_only() -> None:
    assert fft_backend() == "mlx"
    field = mx.ones((4, 4, 4), dtype=mx.float32)
    rec = fft3(field)
    back = ifft3(rec)
    mx.eval(back)
    np.testing.assert_allclose(np.asarray(mx.real(back)), np.ones((4, 4, 4)), atol=1e-5)


def test_gbsa_and_pme_device_validation_paths() -> None:
    gbsa = GBSAForcePotential(
        charges=[0.5, -0.5, 0.0],
        radius=[1.5, 1.5, 1.7],
        scale=[0.8, 0.8, 0.72],
    )
    pos = mx.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=mx.float32)
    pairs = mx.array([[0, 1], [0, 2], [1, 2]], dtype=mx.int32)
    e, f = gbsa.energy_forces(pos, pairs=pairs)
    mx.eval(e, f)
    assert np.isfinite(float(e.item()))
    with pytest.raises(ValueError, match="finite"):
        gbsa.energy_forces(
            mx.array([[np.nan, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=mx.float32)
        )
    with pytest.raises(ValueError, match="outside"):
        gbsa._validated_pairs(mx.array([[0, 5]], dtype=mx.int32), 3)

    cell = Cell.cubic(14.0)
    pme_cfg = PMEConfig(real_cutoff=5.0, alpha=0.35, mesh_shape=(16, 16, 16))
    e_pme, f_pme, _ = pme_coulomb_energy_forces(
        pos,
        mx.array([0.5, -0.5, 0.0], dtype=mx.float32),
        cell,
        config=pme_cfg,
        direct_space_pairs=pairs,
    )
    mx.eval(e_pme, f_pme)
    assert np.isfinite(float(e_pme.item()))
    with pytest.raises(ValueError, match="outside"):
        pme_coulomb_energy_forces(
            pos,
            mx.array([0.5, -0.5, 0.0], dtype=mx.float32),
            cell,
            config=pme_cfg,
            direct_space_pairs=mx.array([[0, 5]], dtype=mx.int32),
        )


def test_build_neighbor_list_default_is_auto() -> None:
    positions = as_mx_array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    neighbors = build_neighbor_list(positions, Cell.cubic(10.0), cutoff=2.0, skin=0.0)
    assert neighbors.pair_count == 1
    assert neighbors.backend == "periodic_cell_list"


@pytest.mark.gpu
def test_wave_e_metal_gpu_parity_and_neighbor_default(monkeypatch: pytest.MonkeyPatch) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal GPU unavailable")

    prev_device = mx.default_device()
    monkeypatch.setenv("MLX_ATOMISTIC_DEVICE", "gpu")
    gpu_device = mx.Device(mx.gpu, 0)
    mx.set_default_device(gpu_device)
    mx.set_default_stream(mx.new_stream(gpu_device))
    old_cache = mx.set_cache_limit(256 * 1024 * 1024)
    try:
        # 1. BioEmu-2 Horn-Kabsch GPU parity vs FP64 CPU reference.
        rng = np.random.default_rng(2026)
        src = rng.normal(size=(4, 16, 3)).astype(np.float64)
        weights = rng.uniform(0.5, 2.0, size=(4, 16)).astype(np.float64)
        mask = np.ones((4, 16), dtype=bool)
        dst = np.empty_like(src)
        for b in range(4):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            if b % 2 == 1 and np.linalg.det(q) > 0:
                q[:, 0] *= -1.0
            dst[b] = src[b] @ q.T + 0.1 * rng.normal(size=(16, 3))
        ref_aligned, ref_rot = _np_kabsch_ref(src, dst, weights, mask)

        aligned_gpu, rot_gpu, _ = weighted_rigid_align(
            mx.array(src, dtype=mx.float32),
            mx.array(dst, dtype=mx.float32),
            mx.array(weights, dtype=mx.float32),
            mx.array(mask, dtype=mx.bool_),
        )
        mx.eval(aligned_gpu, rot_gpu)
        np.testing.assert_allclose(np.asarray(rot_gpu, dtype=np.float64), ref_rot, atol=2e-4)
        np.testing.assert_allclose(
            np.asarray(aligned_gpu, dtype=np.float64), ref_aligned, atol=2e-4
        )

        # 2. build_neighbor_list default 'auto' selects Metal GPU backend on orthorhombic box.
        pos_small = mx.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [6.0, 0.0, 0.0]], dtype=mx.float32)
        nbr_gpu = build_neighbor_list(pos_small, Cell.cubic(12.0), cutoff=2.0, skin=0.0)
        assert nbr_gpu.backend == "mlx_dense_pairs"
        assert nbr_gpu.pair_count == 1

        # 3. CandidateGraphManager single-pass update_and_edge_vectors on Metal GPU.
        mgr = CandidateGraphManager(cutoff=3.5, skin=0.5)
        cell_o = Cell.cubic(12.0)
        g0, v0 = mgr.update_and_edge_vectors(pos_small, cell_o)
        g1, v1 = mgr.update_and_edge_vectors(pos_small + 0.01, cell_o)
        mx.eval(v0, v1)
        assert g0 is g1
        assert mgr.rebuild_count == 1
        np.testing.assert_allclose(np.asarray(v0), np.asarray(v1), atol=1e-5)

        # 4. Triclinic PME electric field on Metal GPU matches exact Ewald.
        tri_cell = Cell.triclinic([[22.0, 0.0, 0.0], [4.0, 21.0, 0.0], [1.5, 2.5, 20.0]])
        tri_pos = np.array(
            [[2.0, 3.0, 4.0], [5.5, 6.0, 7.0], [11.0, 9.0, 8.0], [14.0, 15.0, 12.0]],
            dtype=np.float64,
        )
        tri_q = np.array([0.8, -0.8, 0.5, -0.5], dtype=np.float64)
        tri_probe = np.array([[8.0, 7.5, 9.0]], dtype=np.float64)
        ewald_ref = compute_local_electric_field(
            tri_pos, tri_q, tri_probe, cell=tri_cell, mode="ewald", cutoff=8.0, alpha=0.35, kmax=6
        )
        pme_gpu = compute_local_electric_field(
            tri_pos,
            tri_q,
            tri_probe,
            cell=tri_cell,
            mode="pme",
            cutoff=8.0,
            alpha=0.35,
            pme_mesh_shape=(48, 48, 48),
            pme_order=5,
        )
        np.testing.assert_allclose(pme_gpu.field_mv_cm, ewald_ref.field_mv_cm, rtol=5e-3, atol=5e-2)
    finally:
        mx.set_cache_limit(old_cache)
        mx.clear_cache()
        mx.set_default_device(prev_device)
