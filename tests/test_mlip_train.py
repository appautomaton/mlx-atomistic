"""Fast CPU and opt-in Metal GPU tests for pure-MLX trainable Behler-Parrinello MLIPs."""

from __future__ import annotations

import json
import math
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mutils
import numpy as np
import pytest

import mlx_atomistic.mlip_train as mlip_train_mod
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlip import MLIPForceTerm, MLIPGraph
from mlx_atomistic.mlip_train import (
    BOHR_TO_ANGSTROM,
    EV_TO_KJ_MOL,
    HARTREE_TO_KJ_MOL,
    KCAL_TO_KJ_MOL,
    BehlerParrinelloConfig,
    BehlerParrinelloMLP,
    MLIPDataset,
    MLIPEnsemble,
    MLIPTrainingConfig,
    evaluate_mlip,
    fit_atomic_reference_energies,
    train_mlip,
)
from mlx_atomistic.neighbors import build_neighbor_list
from tests.helpers.metal import metal_device


def _zundel_geometry() -> tuple[np.ndarray, np.ndarray]:
    atomic_numbers = np.array([8, 8, 1, 1, 1, 1, 1], dtype=np.int32)
    positions = np.array(
        [
            [-1.21, 0.02, -0.01],
            [1.23, -0.01, 0.02],
            [0.06, 0.04, -0.03],
            [-1.68, 0.78, 0.25],
            [-1.72, -0.71, -0.32],
            [1.69, 0.64, -0.46],
            [1.71, -0.73, 0.39],
        ],
        dtype=np.float32,
    )
    return atomic_numbers, positions


def _random_so3_rotation(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float64)


def _synthetic_water_potential(
    pos_f64: np.ndarray, *, offset: float = -91050.0
) -> tuple[float, np.ndarray]:
    r_oh1, r_oh2, r_hh = pos_f64[1] - pos_f64[0], pos_f64[2] - pos_f64[0], pos_f64[2] - pos_f64[1]
    d1 = float(np.linalg.norm(r_oh1))
    d2 = float(np.linalg.norm(r_oh2))
    d12 = float(np.linalg.norm(r_hh))
    de, alpha, r0 = 320.0, 2.0, 0.96
    e1, e2 = math.exp(-alpha * (d1 - r0)), math.exp(-alpha * (d2 - r0))
    energy = offset + de * (1.0 - e1) ** 2 + de * (1.0 - e2) ** 2
    cos_t = float(np.dot(r_oh1, r_oh2) / (d1 * d2))
    cos0, k_ang = math.cos(math.radians(104.5)), 140.0
    energy += 0.5 * k_ang * (cos_t - cos0) ** 2
    k_hh, r_hh0 = 35.0, 1.52
    energy += 0.5 * k_hh * (d12 - r_hh0) ** 2

    grad = np.zeros_like(pos_f64, dtype=np.float64)
    g1, g2 = 2.0 * de * alpha * (1.0 - e1) * e1, 2.0 * de * alpha * (1.0 - e2) * e2
    grad[1] += g1 * (r_oh1 / d1)
    grad[0] -= g1 * (r_oh1 / d1)
    grad[2] += g2 * (r_oh2 / d2)
    grad[0] -= g2 * (r_oh2 / d2)

    g_cos = k_ang * (cos_t - cos0)
    dcos_dr1 = r_oh2 / (d1 * d2) - cos_t * r_oh1 / (d1 * d1)
    dcos_dr2 = r_oh1 / (d1 * d2) - cos_t * r_oh2 / (d2 * d2)
    grad[1] += g_cos * dcos_dr1
    grad[2] += g_cos * dcos_dr2
    grad[0] -= g_cos * (dcos_dr1 + dcos_dr2)

    g_hh = k_hh * (d12 - r_hh0)
    grad[2] += g_hh * (r_hh / d12)
    grad[1] -= g_hh * (r_hh / d12)
    return energy, -grad


def _make_grouped_water_dataset(
    *,
    n_groups: int = 4,
    frames_per_group: int = 24,
    seed: int = 42,
    offset: float = -91050.0,
) -> MLIPDataset:
    rng = np.random.default_rng(seed)
    z = np.array([8, 1, 1], dtype=np.int32)
    base = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]], dtype=np.float64)
    positions, energies, forces, groups, steps = [], [], [], [], []
    for g_idx in range(n_groups):
        rot = _random_so3_rotation(seed + g_idx * 17)
        for step in range(frames_per_group):
            disp = rng.normal(0.0, 0.075, size=(3, 3))
            geom = (base + disp) @ rot.T + rng.normal(0.0, 0.3, (1, 3))
            e_val, f_val = _synthetic_water_potential(geom, offset=offset)
            positions.append(geom)
            energies.append(e_val)
            forces.append(f_val)
            groups.append(f"run_{g_idx}")
            steps.append(step)
    return MLIPDataset(
        atomic_numbers=z,
        positions=np.stack(positions, axis=0),
        energies=np.array(energies, dtype=np.float64),
        forces=np.stack(forces, axis=0),
        group_ids=np.array(groups, dtype=str),
        step_indices=np.array(steps, dtype=np.int64),
        length_unit="angstrom",
        energy_unit="kJ/mol",
    )


def _triangle_loop_work(
    force_fn,
    vertices: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_seg: int = 64,
) -> float:
    work = 0.0
    for idx in range(3):
        start, end = vertices[idx], vertices[(idx + 1) % 3]
        delta = (end - start) / n_seg
        for seg in range(n_seg):
            forces = np.asarray(force_fn(start + (seg + 0.5) * delta), dtype=np.float64)
            work += float(np.sum(forces * delta))
    return work


def test_dataset_units_splits_logo_warmup_and_atomic_baseline():
    pos_bohr = np.array([[[0.0, 0.0, 0.0], [1.8, 0.1, -0.2]]], dtype=np.float64)
    cell_bohr = np.array([np.diag([16.0, 16.0, 16.0])], dtype=np.float64)
    ene_ha = np.array([-34.68123456789], dtype=np.float64)
    frc_ha_bohr = np.array([[[0.05, -0.02, 0.01], [-0.05, 0.02, -0.01]]], dtype=np.float64)

    ds_au = MLIPDataset.from_arrays(
        [8, 1],
        pos_bohr,
        ene_ha,
        frc_ha_bohr,
        cells=cell_bohr,
        length_unit="bohr",
        energy_unit="hartree",
    )
    np.testing.assert_array_equal(ds_au.group_ids, ["run_0"])
    np.testing.assert_array_equal(ds_au.step_indices, [0])

    ds_md = ds_au.convert_units(length_unit="angstrom", energy_unit="kJ/mol")
    np.testing.assert_allclose(ds_md.positions, pos_bohr * BOHR_TO_ANGSTROM, rtol=1e-14)
    assert ds_md.cells is not None
    np.testing.assert_allclose(ds_md.cells, cell_bohr * BOHR_TO_ANGSTROM, rtol=1e-14)
    np.testing.assert_allclose(ds_md.energies, ene_ha * HARTREE_TO_KJ_MOL, rtol=1e-14)
    np.testing.assert_allclose(
        ds_md.forces, frc_ha_bohr * (HARTREE_TO_KJ_MOL / BOHR_TO_ANGSTROM), rtol=1e-14
    )

    ds_ev_nm = ds_md.convert_units(length_unit="nm", energy_unit="eV")
    np.testing.assert_allclose(ds_ev_nm.energies, ds_md.energies / EV_TO_KJ_MOL, rtol=1e-14)
    np.testing.assert_allclose(ds_ev_nm.forces, ds_md.forces * (10.0 / EV_TO_KJ_MOL), rtol=1e-14)
    ds_kcal = ds_md.convert_units(length_unit="angstrom", energy_unit="kcal/mol")
    np.testing.assert_allclose(ds_kcal.energies, ds_md.energies / KCAL_TO_KJ_MOL, rtol=1e-14)
    rt = ds_ev_nm.convert_units(length_unit="bohr", energy_unit="hartree")
    np.testing.assert_allclose(rt.positions, pos_bohr, rtol=1e-13)
    np.testing.assert_allclose(rt.energies, ene_ha, rtol=1e-13)
    np.testing.assert_allclose(rt.forces, frc_ha_bohr, rtol=1e-13)

    ds = _make_grouped_water_dataset(n_groups=4, frames_per_group=10, seed=7)
    train_ds, val_ds = ds.split_by_group(["run_0", "run_2"], ["run_3"])
    assert set(train_ds.unique_groups) == {"run_0", "run_2"}
    assert set(val_ds.unique_groups) == {"run_3"}
    assert "run_1" not in set(train_ds.unique_groups) | set(val_ds.unique_groups)
    with pytest.raises(ValueError, match="disjoint"):
        ds.split_by_group(["run_0", "run_1"], ["run_1", "run_2"])
    with pytest.raises(ValueError, match="unknown group"):
        ds.split_by_group(["run_0"], ["run_99"])

    folds = ds.leave_one_group_out(groups=["run_0", "run_2", "run_3"])
    assert [held for held, _, _ in folds] == ["run_0", "run_2", "run_3"]
    for held, f_tr, f_va in folds:
        assert f_va.unique_groups == (held,)
        assert "run_1" not in set(f_tr.unique_groups) | set(f_va.unique_groups)

    trimmed = ds.filter_by_step(3)
    assert trimmed.n_frames == 4 * 7
    assert trimmed.step_indices is not None and int(np.min(trimmed.step_indices)) == 3

    # Rank-1 baseline assigns uniform mean(E / N) in FP64.
    refs_r1 = fit_atomic_reference_energies(ds)
    expected_u = float(np.mean(ds.energies) / 3.0)
    np.testing.assert_allclose(refs_r1[1], expected_u, rtol=1e-14)
    np.testing.assert_allclose(refs_r1[8], expected_u, rtol=1e-14)

    # Multi-stoichiometry (rank 2) recovers exact per-species energies in FP64.
    multi_z = np.array([[8, 1, 1], [8, 8, 1], [1, 1, 1], [8, 8, 8]], dtype=np.int32)
    true_o, true_h = -196800.5, -1312.25
    multi_e = np.array([true_o + 2 * true_h, 2 * true_o + true_h, 3 * true_h, 3 * true_o])
    multi_ds = MLIPDataset.from_arrays(multi_z, np.zeros((4, 3, 3)), multi_e, np.zeros((4, 3, 3)))
    refs_multi = fit_atomic_reference_energies(multi_ds)
    np.testing.assert_allclose(refs_multi[8], true_o, rtol=1e-12)
    np.testing.assert_allclose(refs_multi[1], true_h, rtol=1e-12)


@pytest.mark.parametrize("activation", ["silu", "tanh"])
def test_behler_parrinello_symmetries_fd_collinear_tiny_dist_and_zero_host_read(
    activation, monkeypatch
):
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(16, 12),
        activation=activation,
        atomic_reference_energies={1: -13000.0, 8: -13000.0},
    )
    model = BehlerParrinelloMLP(cfg, seed=5)
    term = MLIPForceTerm(model, z, cutoff=6.0, periodic=False)
    e0, f0 = term.energy_forces(pos, cell=None, pairs=None)
    mx.eval(e0, f0)

    # Zero host reads on subsequent MD steps once graph.atomic_numbers is cached.
    def fail_read(*args, **kwargs):
        pytest.fail("repeated MD step performed a host read")

    with monkeypatch.context() as patch:
        patch.setattr(mx.array, "item", fail_read)
        patch.setattr(np, "asarray", fail_read)
        e_rep, f_rep = term.energy_forces(mx.array(pos), cell=None, pairs=None)
        mx.eval(e_rep, f_rep)
    np.testing.assert_allclose(e_rep, e0, atol=1e-6)
    np.testing.assert_allclose(f_rep, f0, atol=1e-6)

    # Translation, SO(3) rotation, identical-H permutation, and mixed-species reordering.
    shift = np.array([4.25, -3.1, 2.7], dtype=np.float32)
    e_tr, f_tr = term.energy_forces(pos + shift)
    np.testing.assert_allclose(e_tr, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_tr, f0, atol=1e-5)

    rot = _random_so3_rotation(19).astype(np.float32)
    e_rot, f_rot = term.energy_forces(pos @ rot.T)
    np.testing.assert_allclose(e_rot, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_rot, np.asarray(f0) @ rot.T, atol=1e-5)

    perm_h = np.array([0, 1, 5, 2, 6, 3, 4], dtype=np.int64)
    e_ph, f_ph = term.energy_forces(pos[perm_h])
    np.testing.assert_allclose(e_ph, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_ph, np.asarray(f0)[perm_h], atol=1e-5)

    perm_all = np.array([4, 0, 2, 1, 6, 3, 5], dtype=np.int64)
    e_pa, f_pa = MLIPForceTerm(model, z[perm_all], cutoff=6.0, periodic=False).energy_forces(
        pos[perm_all]
    )
    np.testing.assert_allclose(e_pa, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_pa, np.asarray(f0)[perm_all], atol=1e-5)

    # Central finite-difference force parity.
    model_fd = BehlerParrinelloMLP(
        BehlerParrinelloConfig(
            species=(1, 8), cutoff=6.0, hidden_dims=(16, 12), activation=activation
        ),
        seed=5,
    )
    term_fd = MLIPForceTerm(model_fd, z, cutoff=6.0, periodic=False)
    _, f_ana = term_fd.energy_forces(pos)
    h = 1e-3
    f_num = np.zeros_like(pos, dtype=np.float64)
    for atom_idx in range(pos.shape[0]):
        for axis in range(3):
            p_p, p_m = pos.copy(), pos.copy()
            p_p[atom_idx, axis] += h
            p_m[atom_idx, axis] -= h
            ep, _ = term_fd.energy_forces(p_p)
            em, _ = term_fd.energy_forces(p_m)
            f_num[atom_idx, axis] = -(float(ep.item()) - float(em.item())) / (2.0 * h)
    np.testing.assert_allclose(np.asarray(f_ana), f_num, atol=1e-3)

    # Double-backward zero-NaN check on collinear 180-deg geometry and tiny 1e-19 separation.
    for geom in (
        np.array([[[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]], dtype=np.float32),
        np.array([[[0.0, 0.0, 0.0], [1e-19, 0.0, 0.0], [1.1, 0.2, 0.0]]], dtype=np.float32),
    ):
        g_pos = mx.array(geom, dtype=mx.float32)
        g_z = mx.array([[8, 1, 8]], dtype=mx.int32)

        def _f_loss(net: BehlerParrinelloMLP, p: mx.array = g_pos, zz: mx.array = g_z) -> mx.array:
            _, pf = mlip_train_mod._batch_energy_forces_bp(net, p, zz, None)
            return mx.mean(pf * pf)

        lval, grads = nn.value_and_grad(model_fd, _f_loss)(model_fd)
        flat_g = mutils.tree_flatten(grads)
        mx.eval(lval, [g for _, g in flat_g])
        assert math.isfinite(float(lval.item()))
        for key, arr in flat_g:
            assert bool(mx.all(mx.isfinite(arr)).item()), f"non-finite grad on {key}"


def test_inspect_safetensors_closed_loop_nve_and_compiled_md(tmp_path):
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(20, 14),
        activation="silu",
        atomic_reference_energies={1: -80000.125, 8: -80000.25},
    )
    model = BehlerParrinelloMLP(cfg, seed=11)
    term = MLIPForceTerm(model, z, cutoff=6.0, periodic=False)
    graph = term.graph(pos)

    insp_g = model.inspect(graph)
    insp_p = model.inspect(pos, z)
    assert isinstance(insp_g.total_energy, float)
    np.testing.assert_allclose(insp_g.total_energy, insp_p.total_energy, rtol=1e-14)
    np.testing.assert_allclose(insp_g.descriptors, insp_p.descriptors, atol=1e-6)

    # Exact FP64 total_energy check even with -560,000 kJ/mol baseline.
    expected_total_f64 = (
        float(np.sum(np.asarray(insp_g.atomic_interaction_energies, dtype=np.float64)))
        + 2.0 * (-80000.25)
        + 5.0 * (-80000.125)
    )
    np.testing.assert_allclose(insp_g.total_energy, expected_total_f64, rtol=0.0, atol=1e-9)

    channels = insp_g.descriptor_channels
    assert channels == insp_g.descriptor_slices
    assert channels[0].start == 0 and channels[-1].stop == insp_g.descriptors.shape[1]
    assert all(a.stop == b.start for a, b in zip(channels, channels[1:], strict=False))
    assert [c.neighbor_species for c in channels if c.kind == "radial"] == [(1,), (8,)]
    assert [c.neighbor_species for c in channels if c.kind == "angular"] == [(1, 1), (1, 8), (8, 8)]
    assert [layer.shape for layer in insp_g.layer_outputs] == [(7, 20), (7, 14)]

    # Per-species separation: shifting Oxygen bias leaves Hydrogen energies untouched.
    before_h = np.array(insp_g.atomic_interaction_energies)[2:]
    model.species_nets["z8"].layers[-1].bias = model.species_nets["z8"].layers[-1].bias + 1.5
    after = model.inspect(graph)
    np.testing.assert_allclose(np.array(after.atomic_interaction_energies)[2:], before_h, atol=1e-6)
    np.testing.assert_allclose(
        np.array(after.atomic_interaction_energies)[:2],
        np.array(insp_g.atomic_interaction_energies)[:2] + 1.5,
        atol=1e-5,
    )

    # Safetensors exact round-trip including hidden_dims=(), exact_fp32_metal=False, and buffers.
    for test_cfg in (
        cfg,
        BehlerParrinelloConfig(
            species=(1, 8),
            cutoff=6.0,
            hidden_dims=(),
            exact_fp32_metal=False,
            atomic_reference_energies={1: -1.25, 8: -2.5},
        ),
    ):
        m = BehlerParrinelloMLP(test_cfg, seed=3)
        m.descriptor_mean = mx.full((test_cfg.descriptor_dim,), 0.25, dtype=mx.float32)
        m.descriptor_std = mx.full((test_cfg.descriptor_dim,), 1.75, dtype=mx.float32)
        m.output_scale = mx.array(12.5, dtype=mx.float32)
        m.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)
        m._descriptor_standardized = True
        ckpt = tmp_path / f"bp_{len(test_cfg.hidden_dims)}.safetensors"
        m.save_safetensors(ckpt)
        reloaded = BehlerParrinelloMLP.load_safetensors(ckpt)
        assert reloaded.is_descriptor_standardized is True
        assert reloaded.config == test_cfg
        e1, f1 = MLIPForceTerm(m, z, cutoff=6.0, periodic=False).energy_forces(pos)
        e2, f2 = MLIPForceTerm(reloaded, z, cutoff=6.0, periodic=False).energy_forces(pos)
        np.testing.assert_allclose(e2, e1, atol=1e-6)
        np.testing.assert_allclose(f2, f1, atol=1e-6)

    # Hard cutoff vs smooth cosine cutoff near r -> rc.
    near = np.array([[0.0, 0.0, 0.0], [1.98, 0.0, 0.0]], dtype=np.float32)
    d_cos = np.asarray(
        BehlerParrinelloMLP(BehlerParrinelloConfig((1,), 2.0, cutoff_envelope="cosine"))
        .inspect(near, [1, 1])
        .descriptors
    )
    d_hard = np.asarray(
        BehlerParrinelloMLP(BehlerParrinelloConfig((1,), 2.0, cutoff_envelope="hard"))
        .inspect(near, [1, 1])
        .descriptors
    )
    assert float(np.max(np.abs(d_cos))) < 0.02 * float(np.max(np.abs(d_hard)))

    # Conservative closed-loop work vanishes.
    v0 = pos.astype(np.float64)
    v1 = v0.copy()
    v1[2] += [0.35, 0.15, 0.05]
    v2 = v0.copy()
    v2[1] += [0.10, -0.25, 0.18]
    bp_cfg_nve = BehlerParrinelloConfig((1, 8), 6.0, hidden_dims=(16, 16))
    bp_nve_model = BehlerParrinelloMLP(bp_cfg_nve, seed=7)
    bp_term = MLIPForceTerm(bp_nve_model, z, cutoff=6.0, periodic=False)
    work = _triangle_loop_work(
        lambda x: bp_term.energy_forces(x.astype(np.float32))[1], (v0, v1, v2)
    )
    assert abs(work) <= 1e-5

    # Gas-phase NVE energy conservation (both uncompiled and compiled).
    masses = mx.array([15.999, 15.999, 1.008, 1.008, 1.008, 1.008, 1.008], dtype=mx.float32)
    vels = mx.array(
        [
            [0.01, 0, 0],
            [-0.01, 0, 0],
            [0, 0.03, -0.01],
            [0, -0.01, 0.01],
            [0.01, -0.01, 0],
            [-0.01, 0.01, 0],
            [0, -0.02, 0],
        ],
        dtype=mx.float32,
    )
    for compiled in (False, True):
        nve = simulate_nve(
            pos,
            vels,
            masses=masses,
            cell=None,
            force_terms=bp_term,
            neighbor_manager=None,
            config=SimulationConfig(
                dt=0.002, steps=40, diagnostic_interval=1, compile_force_evaluator=compiled
            ),
        )
        total_e = np.asarray(nve.total_energy)
        assert np.all(np.isfinite(total_e))
        assert float(np.max(np.abs(total_e - total_e[0]))) < 1e-4


def test_train_mlip_metrics_snapshots_warm_start_fd_grad_and_determinism():
    ds = _make_grouped_water_dataset(n_groups=4, frames_per_group=24, seed=101, offset=-91050.0)
    train_ds, val_ds = ds.split_by_group(["run_0", "run_1", "run_2"], ["run_3"])
    refs = fit_atomic_reference_energies(train_ds)
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=5.0,
        radial_etas=(1.5,) * 6,
        radial_shifts=(0.75, 1.0, 1.3, 1.7, 2.2, 3.0),
        angular_etas=(0.02, 0.15),
        angular_zetas=(1.0, 4.0),
        hidden_dims=(24, 24),
        activation="silu",
        atomic_reference_energies=refs,
    )

    # Central FD check of dL/dtheta through force + energy training (_batch_energy_forces_bp).
    fd_model = BehlerParrinelloMLP(
        BehlerParrinelloConfig(
            species=(1, 8), cutoff=5.0, radial_etas=(1.5, 1.5), radial_shifts=(0.9, 1.8),
            angular_etas=(0.05,), angular_zetas=(1.0,), hidden_dims=(6,),
        ),
        seed=4,
    )
    pos_b = mx.array(train_ds.positions[:2], dtype=mx.float32)
    z_b = mx.array(train_ds.atomic_numbers_matrix()[:2], dtype=mx.int32)
    te_b = mx.array([0.8, -0.6], dtype=mx.float32)
    tf_b = mx.array(train_ds.forces[:2] * 0.005, dtype=mx.float32)

    def _scalar_loss(net: BehlerParrinelloMLP) -> mx.array:
        pe, pf = mlip_train_mod._batch_energy_forces_bp(net, pos_b, z_b, None)
        return 1.5 * mx.mean((pe - te_b) ** 2) + 5.0 * mx.mean((pf - tf_b) ** 2)

    _, ana_grads = nn.value_and_grad(fd_model, _scalar_loss)(fd_model)
    flat_ana = dict(mutils.tree_flatten(ana_grads))
    base_state = fd_model.state_dict()
    eps = 1e-3
    for key, idx in (
        ("species_nets.z8.layers.0.weight", (0, 0)),
        ("species_nets.z8.layers.1.weight", (0, 0)),
        ("species_nets.z8.layers.1.bias", (0,)),
        ("species_nets.z1.layers.1.bias", (0,)),
    ):
        g_ana = float(np.asarray(flat_ana[key])[idx])
        assert abs(g_ana) > 1e-3
        st_p = {k: np.array(v, copy=True) for k, v in base_state.items()}
        st_m = {k: np.array(v, copy=True) for k, v in base_state.items()}
        st_p[key][idx] += eps
        st_m[key][idx] -= eps
        fd_model.load_state_dict(st_p, standardized=False)
        lp = float(_scalar_loss(fd_model).item())
        fd_model.load_state_dict(st_m, standardized=False)
        lm = float(_scalar_loss(fd_model).item())
        g_num = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_num, rtol=2e-3, atol=2e-3)

    # Full grouped training accuracy, MAE/RMSE tracking, snapshots, and snapshot warm-start.
    model = BehlerParrinelloMLP(cfg, seed=0)
    model.fit_descriptor_standardization(train_ds)
    init_eval = evaluate_mlip(model, val_ds)
    probe_pos = val_ds.positions[0].astype(np.float32)
    init_term = MLIPForceTerm(model, [8, 1, 1], cutoff=5.0, periodic=False)
    init_e, init_f = init_term.energy_forces(probe_pos)

    train_cfg = MLIPTrainingConfig(
        energy_weight=1.0,
        force_weight=20.0,
        learning_rate=1.5e-2,
        min_learning_rate=1e-4,
        epochs=60,
        batch_size=24,
        seed=0,
        grad_clip_norm=50.0,
        lr_schedule="cosine",
        n_snapshots=12,
    )
    res = train_mlip(model, train_ds, val_data=val_ds, config=train_cfg)
    final_eval = evaluate_mlip(res.model, val_ds)
    np.testing.assert_allclose(res.val_energy_mae[-1], final_eval.energy_mae, rtol=1e-6)
    np.testing.assert_allclose(res.val_energy_rmse[-1], final_eval.energy_rmse, rtol=1e-6)
    np.testing.assert_allclose(res.val_force_mae[-1], final_eval.force_mae, rtol=1e-6)
    np.testing.assert_allclose(res.val_force_rmse[-1], final_eval.force_rmse, rtol=1e-6)
    assert final_eval.force_mae < init_eval.force_mae / 5.0
    assert final_eval.force_rmse < init_eval.force_rmse / 5.0
    assert final_eval.energy_rmse < init_eval.energy_rmse / 5.0

    # Snapshot reproducibility and P1-1 standardized flag preservation across load_state_dict.
    assert len(res.snapshot_steps) == 12
    assert res.snapshot_steps[0] == 0 and res.snapshot_steps[-1] == res.total_steps
    assert res.weight_snapshots[0]["species_nets.z1.layers.0.weight"].flags.writeable is False

    replay = BehlerParrinelloMLP(cfg, seed=99)
    assert replay.is_descriptor_standardized is False
    replay.load_state_dict(res.weight_snapshots[0])
    assert replay.is_descriptor_standardized is True
    replay_term = MLIPForceTerm(replay, [8, 1, 1], cutoff=5.0, periodic=False)
    re0_e, re0_f = replay_term.energy_forces(probe_pos)
    np.testing.assert_allclose(re0_e, init_e, atol=1e-5)
    np.testing.assert_allclose(re0_f, init_f, atol=1e-5)

    # Warm-start from a snapshot-reloaded model preserves mean/std/output_scale!
    replay.load_state_dict(res.weight_snapshots[-1])
    mean_snap = np.array(replay.descriptor_mean, copy=True)
    std_snap = np.array(replay.descriptor_std, copy=True)
    scale_snap = float(replay.output_scale.item())
    aug_ds = _make_grouped_water_dataset(n_groups=4, frames_per_group=12, seed=202, offset=-91050.0)
    cont_res = train_mlip(
        replay,
        aug_ds,
        val_data=val_ds,
        learning_rate=2e-3,
        min_learning_rate=5e-4,
        epochs=5,
        batch_size=24,
        seed=1,
        snapshot_steps=(0, 3),
    )
    np.testing.assert_array_equal(np.asarray(cont_res.model.descriptor_mean), mean_snap)
    np.testing.assert_array_equal(np.asarray(cont_res.model.descriptor_std), std_snap)
    assert float(cont_res.model.output_scale.item()) == scale_snap
    assert cont_res.snapshot_steps == (0, 3)
    assert cont_res.val_force_rmse[0] < init_eval.force_rmse / 4.0

    # Explicit standardized=False override works cleanly.
    replay.load_state_dict(res.weight_snapshots[-1], standardized=False)
    assert replay.is_descriptor_standardized is False

    # Identical-seed determinism.
    m_a = BehlerParrinelloMLP(cfg, seed=12)
    m_b = BehlerParrinelloMLP(cfg, seed=12)
    r_a = train_mlip(m_a, train_ds, epochs=4, batch_size=24, learning_rate=5e-3, seed=7)
    r_b = train_mlip(m_b, train_ds, epochs=4, batch_size=24, learning_rate=5e-3, seed=7)
    assert r_a.train_loss == r_b.train_loss
    sa, sb = m_a.state_dict(), m_b.state_dict()
    for k in sa:
        np.testing.assert_array_equal(sa[k], sb[k])


def test_mlip_ensemble_large_baseline_precision_pairs_and_batched():
    z, pos = _zundel_geometry()
    # P1-2: huge -400,000 kJ/mol baseline with 1e-3 kJ/mol member differences.
    base_cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(12, 12),
        atomic_reference_energies={1: -400000.0 / 7.0, 8: -400000.0 / 7.0},
    )
    m0 = BehlerParrinelloMLP(base_cfg, seed=10)
    base_state = m0.state_dict()
    members = []
    # Shift only Oxygen readout bias by 0, +0.0005, +0.001 (2 O atoms -> 0, +0.001, +0.002 kJ/mol).
    for delta in (0.0, 0.0005, 0.001):
        m = BehlerParrinelloMLP(base_cfg, seed=10)
        st = {k: np.array(v, copy=True) for k, v in base_state.items()}
        st["species_nets.z8.layers.2.bias"] = st["species_nets.z8.layers.2.bias"] + delta
        m.load_state_dict(st)
        members.append(m)

    ens = MLIPEnsemble(members, cutoff=6.0, atomic_numbers=z)
    pred = ens.predict(pos)
    expected_std = float(np.std([0.0, 0.001, 0.002], ddof=0))
    assert float(pred.energy_std.item()) > 5e-4
    np.testing.assert_allclose(float(pred.energy_std.item()), expected_std, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(
        np.std(pred.member_energies, ddof=0), expected_std, rtol=1e-3, atol=1e-6
    )

    # Distinctly seeded members: verify single, batched, periodic pairs, and singleton.
    diverse = [BehlerParrinelloMLP(base_cfg, seed=s) for s in (10, 20, 30)]
    ens_d = MLIPEnsemble(diverse, cutoff=6.0, atomic_numbers=z)
    p_single = ens_d.predict(pos)
    pos2 = pos + np.array([[0.05, -0.02, 0.01]] + [[0.0, 0.0, 0.0]] * 6, dtype=np.float32)
    p_batch = ens_d.predict(np.stack([pos, pos2], axis=0))
    assert p_batch.member_energies.shape == (3, 2)
    assert p_batch.member_forces.shape == (3, 2, 7, 3)
    np.testing.assert_allclose(p_batch.energy_mean[0], p_single.energy_mean, rtol=1e-12)
    np.testing.assert_allclose(p_batch.force_mean[0], p_single.force_mean, atol=1e-5)

    # Single-pass periodic pairs path matches non-pairs periodic path.
    cell = Cell.cubic(15.0)
    pairs = build_neighbor_list(pos, cell, cutoff=6.0).pairs
    p_pairs = ens_d.predict(pos, cell=cell, pairs=pairs)
    p_pbc = ens_d.predict(pos, cell=cell)
    np.testing.assert_allclose(p_pairs.member_energies, p_pbc.member_energies, rtol=1e-12)
    np.testing.assert_allclose(p_pairs.force_mean, p_pbc.force_mean, atol=1e-5)
    np.testing.assert_allclose(p_pairs.atom_force_spread, p_pbc.atom_force_spread, atol=1e-5)

    for coords, kwargs, prediction in (
        (pos, {}, p_single),
        (np.stack([pos, pos2]), {}, p_batch),
        (pos, {"cell": cell, "pairs": pairs}, p_pairs),
    ):
        ef_e, ef_f = ens_d.energy_forces(coords, **kwargs)
        assert ef_e.dtype == ef_f.dtype == mx.float32
        np.testing.assert_array_equal(ef_e, prediction.energy_mean.astype(np.float32))
        np.testing.assert_array_equal(ef_f, prediction.force_mean)
        forces_only = ens_d._runtime_forces(coords, **kwargs)
        np.testing.assert_array_equal(forces_only, prediction.force_mean)

    singleton = MLIPEnsemble([diverse[0]], cutoff=6.0, atomic_numbers=z)
    sp = singleton.predict(pos)
    assert float(sp.energy_std.item()) == 0.0
    np.testing.assert_array_equal(np.asarray(sp.atom_force_spread), np.zeros((7,)))


def test_mlip_ensemble_nve_compiles_on_cpu_and_skips_host_reporting():
    z, pos = _zundel_geometry()
    # Opposing references lose the interaction signal if combined in float32.
    models = [
        BehlerParrinelloMLP(
            BehlerParrinelloConfig(
                (1, 8), 6.0, hidden_dims=(8,), atomic_reference_energies={8: reference}
            ),
            seed=seed,
        )
        for seed, reference in ((31, 1e8), (32, -1e8))
    ]
    ens = MLIPEnsemble(models, cutoff=6.0, atomic_numbers=z)
    expected = ens.predict(pos)
    velocities = mx.zeros_like(mx.array(pos))
    eager = simulate_nve(
        pos, velocities, force_terms=ens, config=SimulationConfig(dt=0.002, steps=2)
    )
    with (
        patch.object(np, "std", side_effect=AssertionError("MD requested uncertainty")),
        patch.object(ens, "_energy_components", wraps=ens._energy_components) as read_energies,
    ):
        result = simulate_nve(
            pos,
            velocities,
            force_terms=ens,
            config=SimulationConfig(
                dt=0.002, steps=2, diagnostic_interval=2, compile_force_evaluator=True
            ),
        )
    assert ens.supports_compile and ens.energy_mean_route == "cpu_fp64"
    assert read_energies.call_count == 0
    expected_energy = expected.energy_mean.astype(np.float32)
    np.testing.assert_array_equal(eager.potential_energy[0], expected_energy)
    # Fused FP32 model operations can differ by a few rounding units.
    np.testing.assert_allclose(result.potential_energy, eager.potential_energy[::2], atol=1e-6)
    np.testing.assert_allclose(result.sampled_positions, eager.sampled_positions, atol=1e-6)
    np.testing.assert_allclose(result.sampled_velocities, eager.sampled_velocities, atol=1e-8)
    np.testing.assert_allclose(result.final_state.forces, eager.final_state.forces, atol=1e-6)


def test_pbc_triclinic_antisymmetry_chunked_angular_chan_variance_and_cache_restore(monkeypatch):
    # P1-3: Triclinic boundary-tie exact antisymmetry vec[i, j] == -vec[j, i].
    cell = Cell.triclinic([[6.0, 0.0, 0.0], [2.0, 5.0, 0.0], [0.5, 1.0, 7.0]])
    # Place atom 1 at exact half-box shift from atom 0 along a1 + a2 to trigger boundary tie.
    half_shift = (0.5 * (np.asarray(cell.matrix)[0] + np.asarray(cell.matrix)[1])).tolist()
    pos_tie = mx.array([[0.0, 0.0, 0.0], half_shift, [1.2, 2.3, 0.9]], dtype=mx.float32)[None, :, :]
    vec, _ = mlip_train_mod._positions_to_batch_geometry(
        pos_tie, cutoff=5.0, cells=cell.matrix[None, :, :]
    )
    vec_np = np.asarray(vec[0])
    np.testing.assert_array_equal(vec_np, -np.swapaxes(vec_np, 0, 1))

    # Chunked angular parity matches unchunked identically.
    z_zundel, pos_zundel = _zundel_geometry()
    model = BehlerParrinelloMLP(
        BehlerParrinelloConfig((1, 8), cutoff=5.0, angular_zetas=(1.0, 2.5), hidden_dims=(8,)),
        seed=1,
    )
    unchunked = model.inspect(pos_zundel, z_zundel)
    with monkeypatch.context() as patch:
        patch.setattr(mlip_train_mod, "_ANGULAR_CHUNK_THRESHOLD", 3)
        patch.setattr(mlip_train_mod, "_ANGULAR_CHUNK_SIZE", 2)
        chunked = model.inspect(pos_zundel, z_zundel)
    np.testing.assert_allclose(chunked.descriptors, unchunked.descriptors, atol=1e-6)

    # P2-1: Chan parallel variance gives identical mean/std across batch_size=1 vs full batch.
    ds = _make_grouped_water_dataset(n_groups=2, frames_per_group=8, seed=19)
    m1, s1 = mlip_train_mod._fit_descriptor_stats(model.config, ds, batch_size=1)
    m_all, s_all = mlip_train_mod._fit_descriptor_stats(model.config, ds, batch_size=16)
    np.testing.assert_allclose(m1, m_all, atol=1e-6)
    np.testing.assert_allclose(s1, s_all, atol=1e-6)

    # Metal cache limit restored in finally even when body raises an exception.
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mlip_train_mod, "_bounded_metal_limit_bytes", lambda **kw: 1_000_000_000)

    def fake_set_cache_limit(val: int) -> int:
        nonlocal limit
        previous, limit = limit, val
        return previous

    monkeypatch.setattr(mx, "set_cache_limit", fake_set_cache_limit)
    for caller in (0, 777_000_000, 2_000_000_000):
        limit = caller
        with pytest.raises(RuntimeError, match="boom"), mlip_train_mod._bounded_metal_cache():
            assert limit == min(caller, 1_000_000_000)
            raise RuntimeError("boom")
        assert limit == caller


def test_contract_validation_unsupported_species_and_corrupt_safetensors(tmp_path):
    z_ok = np.array([8, 1, 1], dtype=np.int32)
    pos_ok = np.array([[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]], dtype=np.float64)
    ene_ok = np.array([0.0], dtype=np.float64)
    frc_ok = np.zeros_like(pos_ok)

    # Dataset validation: bool numeric arrays, NaN, singular/left-handed cells, blank/None groups.
    with pytest.raises(ValueError, match="real numeric"):
        MLIPDataset(z_ok, np.ones((1, 3, 3), dtype=bool), ene_ok, frc_ok, np.array(["r0"]))
    with pytest.raises(ValueError, match="finite"):
        MLIPDataset(z_ok, pos_ok, np.array([np.nan]), frc_ok, np.array(["r0"]))
    with pytest.raises(ValueError, match="non-blank"):
        MLIPDataset(z_ok, pos_ok, ene_ok, frc_ok, np.array([None], dtype=object))
    with pytest.raises(ValueError, match="non-blank"):
        MLIPDataset(z_ok, pos_ok, ene_ok, frc_ok, np.array(["   "]))
    with pytest.raises(ValueError, match="det > 0"):
        MLIPDataset(z_ok, pos_ok, ene_ok, frc_ok, np.array(["r0"]), cells=np.zeros((1, 3, 3)))
    with pytest.raises(ValueError, match="det > 0"):
        MLIPDataset(
            z_ok,
            pos_ok,
            ene_ok,
            frc_ok,
            np.array(["r0"]),
            cells=np.array([np.diag([-5.0, 5.0, 5.0])]),
        )
    with pytest.raises(ValueError, match="unsupported length_unit"):
        MLIPDataset(z_ok, pos_ok, ene_ok, frc_ok, np.array(["r0"]), length_unit="furlong")

    # Config validation: bool/str angular_lambdas, bad cutoff, bad training hyperparameters.
    with pytest.raises(ValueError, match="angular_lambdas"):
        BehlerParrinelloConfig((1, 8), angular_lambdas=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="angular_lambdas"):
        BehlerParrinelloConfig((1, 8), angular_lambdas=("1.0",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cutoff"):
        BehlerParrinelloConfig((1, 8), cutoff=float("nan"))
    with pytest.raises(ValueError, match="epochs"):
        MLIPTrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="batch_size"):
        MLIPTrainingConfig(batch_size=0)
    with pytest.raises(ValueError, match="n_snapshots"):
        MLIPTrainingConfig(n_snapshots=0)
    with pytest.raises(ValueError, match="snapshot_steps"):
        MLIPTrainingConfig(snapshot_steps=(True,))  # type: ignore[arg-type]

    # Unsupported species fail closed everywhere (P0-1 / P1-5).
    cfg = BehlerParrinelloConfig((1, 8), cutoff=5.0, hidden_dims=(8,))
    model = BehlerParrinelloMLP(cfg, seed=0)
    with pytest.raises(ValueError, match="does not support"):
        MLIPForceTerm(model, [6, 1, 1], cutoff=5.0, periodic=False)
    with pytest.raises(ValueError, match="not supported"):
        model.interaction_energies_batch(mx.array(pos_ok, dtype=mx.float32), mx.array([[6, 1, 1]]))
    bad_graph = MLIPGraph(
        active_indices=mx.array([0, 1], dtype=mx.int32),
        atomic_numbers=mx.array([6, 1], dtype=mx.int32),
        positions=mx.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=mx.float32),
        cell=None,
        edge_index=mx.array([[0, 1], [1, 0]], dtype=mx.int32),
        edge_shifts=mx.zeros((2, 3), dtype=mx.int32),
        edge_vectors=mx.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=mx.float32),
        edge_mask=mx.array([True, True], dtype=mx.bool_),
    )
    with pytest.raises(ValueError, match="not supported"):
        model(bad_graph)
    with pytest.raises(ValueError, match="not supported"):
        model.atomic_energies(bad_graph)

    # Mismatched val_data units and bad cells shape rejected.
    ds_ang = _make_grouped_water_dataset(n_groups=2, frames_per_group=4, seed=1)
    ds_bohr = ds_ang.convert_units(length_unit="bohr", energy_unit="hartree")
    with pytest.raises(ValueError, match="must match train_data units"):
        train_mlip(model, ds_ang, val_data=ds_bohr, epochs=1)
    with pytest.raises(ValueError, match="snapshot_steps"):
        train_mlip(model, ds_ang, epochs=1, snapshot_steps=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cells must have shape"):
        mlip_train_mod._positions_to_batch_geometry(
            mx.array(pos_ok, dtype=mx.float32), cutoff=5.0, cells=mx.zeros((2, 3, 3))
        )

    # Corrupt safetensors, suffix enforcement, missing file, bad metadata, non-positive buffers.
    with pytest.raises(ValueError, match=".safetensors"):
        model.save_safetensors(tmp_path / "model.bin")
    with pytest.raises(ValueError, match=".safetensors"):
        BehlerParrinelloMLP.load_safetensors(tmp_path / "model.bin")
    with pytest.raises(FileNotFoundError):
        BehlerParrinelloMLP.load_safetensors(tmp_path / "missing.safetensors")

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"not a safetensors header")
    with pytest.raises(ValueError, match="corrupt or unreadable"):
        BehlerParrinelloMLP.load_safetensors(corrupt)

    bad_cfg = cfg.to_dict()
    bad_cfg["exact_fp32_metal"] = "false"
    with pytest.raises(ValueError, match="exact_fp32_metal must be a bool"):
        BehlerParrinelloConfig.from_dict(bad_cfg)

    bad_meta = tmp_path / "bad_meta.safetensors"
    mx.save_safetensors(
        str(bad_meta),
        dict(mutils.tree_flatten(model.parameters())),
        metadata={
            "format": mlip_train_mod._SAFETENSORS_FORMAT_TAG,
            "config_json": json.dumps(cfg.to_dict()),
            "descriptor_standardized": "maybe",
        },
    )
    with pytest.raises(ValueError, match="descriptor_standardized"):
        BehlerParrinelloMLP.load_safetensors(bad_meta)

    bad_state = {k: np.array(v, copy=True) for k, v in model.state_dict().items()}
    bad_state["descriptor_std"][0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        model.load_state_dict(bad_state)
    bad_state["descriptor_std"][0] = 1.0
    bad_state["output_scale"] = np.array(-1.0, dtype=np.float32)
    with pytest.raises(ValueError, match="strictly positive"):
        model.load_state_dict(bad_state)


@pytest.mark.gpu
def test_metal_gpu_parity_for_inference_forces_training_and_tiny_distances(monkeypatch):
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(16, 16),
        activation="silu",
        exact_fp32_metal=True,
    )
    ds = _make_grouped_water_dataset(n_groups=2, frames_per_group=8, seed=77)
    cfg_w = BehlerParrinelloConfig(species=(1, 8), cutoff=5.0, hidden_dims=(16, 16))

    # CPU reference.
    m_cpu = BehlerParrinelloMLP(cfg, seed=3)
    e_cpu, f_cpu = MLIPForceTerm(m_cpu, z, cutoff=6.0, periodic=False).energy_forces(pos)
    mx.eval(e_cpu, f_cpu)
    e_cpu_val, f_cpu_np = float(e_cpu.item()), np.asarray(f_cpu, dtype=np.float64)

    mt_cpu = BehlerParrinelloMLP(cfg_w, seed=5)
    r_cpu = train_mlip(mt_cpu, ds, epochs=3, batch_size=8, learning_rate=5e-3, seed=2)

    with metal_device(monkeypatch):
        m_gpu = BehlerParrinelloMLP(cfg, seed=3)
        e_gpu, f_gpu = MLIPForceTerm(m_gpu, z, cutoff=6.0, periodic=False).energy_forces(pos)
        mx.eval(e_gpu, f_gpu)
        np.testing.assert_allclose(float(e_gpu.item()), e_cpu_val, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            np.asarray(f_gpu, dtype=np.float64), f_cpu_np, rtol=1e-4, atol=1e-4
        )

        # Tiny 1e-10 distance guard on Metal GPU stays finite through double-backward.
        tiny_pos = mx.array(
            [[[0.0, 0.0, 0.0], [1e-10, 0.0, 0.0], [1.0, 0.2, 0.0]]], dtype=mx.float32
        )
        tiny_z = mx.array([[8, 1, 8]], dtype=mx.int32)

        def _tiny_loss(net: BehlerParrinelloMLP) -> mx.array:
            _, pf = mlip_train_mod._batch_energy_forces_bp(net, tiny_pos, tiny_z, None)
            return mx.mean(pf * pf)

        l_gpu, g_gpu = nn.value_and_grad(m_gpu, _tiny_loss)(m_gpu)
        flat_g = mutils.tree_flatten(g_gpu)
        mx.eval(l_gpu, [arr for _, arr in flat_g])
        assert math.isfinite(float(l_gpu.item()))
        for key, arr in flat_g:
            assert bool(mx.all(mx.isfinite(arr)).item()), f"Metal NaN grad on {key}"

        # Training step parity between Metal GPU and CPU.
        mt_gpu = BehlerParrinelloMLP(cfg_w, seed=5)
        r_gpu = train_mlip(mt_gpu, ds, epochs=3, batch_size=8, learning_rate=5e-3, seed=2)
        np.testing.assert_allclose(r_gpu.train_loss, r_cpu.train_loss, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(
            r_gpu.train_force_rmse, r_cpu.train_force_rmse, rtol=1e-4, atol=1e-3
        )


def test_bp_total_energy_f64_preserves_interaction_precision_under_large_offsets():
    z = np.array([8, 8, 1, 1, 1, 1, 1], dtype=np.int32)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.8, 0.1, 0.0],
            [0.95, 0.15, 0.0],
            [-0.25, 0.92, 0.0],
            [2.2, 0.85, 0.1],
            [3.4, -0.5, 0.2],
            [1.6, -0.4, -0.3],
        ],
        dtype=np.float32,
    )
    cfg_large = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(12, 12),
        atomic_reference_energies={1: -1.0e6, 8: -1.0e6},
    )
    cfg_zero = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(12, 12),
        atomic_reference_energies={1: 0.0, 8: 0.0},
    )
    model_large = BehlerParrinelloMLP(cfg_large, seed=17)
    model_zero = BehlerParrinelloMLP(cfg_zero, seed=17)
    term_large = MLIPForceTerm(model_large, z, cutoff=6.0, periodic=False)
    term_zero = MLIPForceTerm(model_zero, z, cutoff=6.0, periodic=False)
    graph = term_large.graph(pos)

    # Shift Oxygen bias by 0.01 (2 * 0.01 = 0.02 total), far below FP32 ULP (0.5) at -7e6.
    before_f64 = model_large.total_energy_f64(graph)
    before_f32 = model_large(graph)
    assert isinstance(before_f32, mx.array)
    assert before_f32.ndim == 0 and before_f32.dtype == mx.float32
    before_f32_val = float(before_f32.item())
    _, f_before = term_large.energy_forces(pos)
    _, f_zero = term_zero.energy_forces(pos)
    np.testing.assert_allclose(np.asarray(f_before), np.asarray(f_zero), rtol=0.0, atol=1e-6)

    model_large.species_nets["z8"].layers[-1].bias = (
        model_large.species_nets["z8"].layers[-1].bias + 0.01
    )
    after_f64 = model_large.total_energy_f64(graph)
    after_inspect = model_large.inspect(graph).total_energy
    after_f32_val = float(model_large(graph).item())

    # FP32 total energy absorbs the 0.02 shift into the -7e6 baseline, while FP64 preserves it.
    assert abs(after_f32_val - before_f32_val) == 0.0
    assert (after_f64 - before_f64) == pytest.approx(0.02, rel=0.0, abs=1e-6)
    assert after_inspect == pytest.approx(after_f64, rel=0.0, abs=1e-9)

    _, f_after = term_large.energy_forces(pos)
    np.testing.assert_allclose(np.asarray(f_after), np.asarray(f_zero), rtol=0.0, atol=1e-6)
