"""Fast CPU unit tests for pure-MLX trainable interatomic potentials."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.mlip_train import (
    BOHR_TO_ANGSTROM,
    EV_TO_KJ_MOL,
    HARTREE_TO_KJ_MOL,
    KCAL_TO_KJ_MOL,
    BehlerParrinelloConfig,
    BehlerParrinelloMLP,
    DirectForceMLP,
    MLIPDataset,
    MLIPEnsemble,
    MLIPTrainingConfig,
    evaluate_mlip,
    fit_atomic_reference_energies,
    train_mlip,
)


def _zundel_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Return a realistic 7-atom H5O2+ geometry in Angstrom."""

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
    mat = rng.standard_normal((3, 3))
    q, r = np.linalg.qr(mat)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float64)


def _synthetic_water_potential(
    pos_f64: np.ndarray, *, offset: float = -91050.0
) -> tuple[float, np.ndarray]:
    """Smooth analytic multi-body H2O potential (O=0, H=1, H=2) with exact forces."""

    r_oh1 = pos_f64[1] - pos_f64[0]
    r_oh2 = pos_f64[2] - pos_f64[0]
    r_hh = pos_f64[2] - pos_f64[1]
    d1 = float(np.linalg.norm(r_oh1))
    d2 = float(np.linalg.norm(r_oh2))
    d12 = float(np.linalg.norm(r_hh))

    # Morse O-H stretches.
    de, alpha, r0 = 320.0, 2.0, 0.96
    e1 = math.exp(-alpha * (d1 - r0))
    e2 = math.exp(-alpha * (d2 - r0))
    energy = offset + de * (1.0 - e1) ** 2 + de * (1.0 - e2) ** 2

    # Harmonic angle in cos(theta).
    cos_t = float(np.dot(r_oh1, r_oh2) / (d1 * d2))
    cos0 = math.cos(math.radians(104.5))
    k_ang = 140.0
    energy += 0.5 * k_ang * (cos_t - cos0) ** 2

    # Soft H-H pair term.
    k_hh, r_hh0 = 35.0, 1.52
    energy += 0.5 * k_hh * (d12 - r_hh0) ** 2

    # Exact analytic gradient -> forces = -dE/dR.
    grad = np.zeros_like(pos_f64, dtype=np.float64)
    g_d1 = 2.0 * de * alpha * (1.0 - e1) * e1
    g_d2 = 2.0 * de * alpha * (1.0 - e2) * e2
    grad[1] += g_d1 * (r_oh1 / d1)
    grad[0] -= g_d1 * (r_oh1 / d1)
    grad[2] += g_d2 * (r_oh2 / d2)
    grad[0] -= g_d2 * (r_oh2 / d2)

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
    base = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        dtype=np.float64,
    )
    positions: list[np.ndarray] = []
    energies: list[float] = []
    forces: list[np.ndarray] = []
    groups: list[str] = []
    steps: list[int] = []
    for g_idx in range(n_groups):
        rot = _random_so3_rotation(seed + g_idx * 17)
        for step in range(frames_per_group):
            disp = rng.normal(0.0, 0.075, size=(3, 3))
            geom = (base + disp) @ rot.T + rng.normal(0.0, 0.3, size=(1, 3))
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
    """Integrate work W = oint F . dr around a closed triangle via midpoint rule."""

    work = 0.0
    for idx in range(3):
        start = vertices[idx]
        end = vertices[(idx + 1) % 3]
        delta = (end - start) / n_seg
        for seg in range(n_seg):
            mid = start + (seg + 0.5) * delta
            forces = np.asarray(force_fn(mid), dtype=np.float64)
            work += float(np.sum(forces * delta))
    return work


def test_dataset_unit_conversion_codata2018_and_roundtrip():
    pos_bohr = np.array([[[0.0, 0.0, 0.0], [1.8, 0.1, -0.2]]], dtype=np.float64)
    cell_bohr = np.array([np.diag([16.0, 16.0, 16.0])], dtype=np.float64)
    ene_ha = np.array([-34.68123456789], dtype=np.float64)
    frc_ha_bohr = np.array([[[0.05, -0.02, 0.01], [-0.05, 0.02, -0.01]]], dtype=np.float64)

    ds_au = MLIPDataset.from_arrays(
        ["O", "H"],
        pos_bohr,
        ene_ha,
        frc_ha_bohr,
        cells=cell_bohr,
        length_unit="bohr",
        energy_unit="hartree",
    )
    np.testing.assert_array_equal(ds_au.atomic_numbers, [8, 1])
    np.testing.assert_array_equal(ds_au.group_ids, ["run_0"])
    np.testing.assert_array_equal(ds_au.step_indices, [0])

    ds_md = ds_au.convert_units(length_unit="angstrom", energy_unit="kJ/mol")
    assert ds_md.length_unit == "angstrom"
    assert ds_md.energy_unit == "kJ/mol"
    np.testing.assert_allclose(ds_md.positions, pos_bohr * BOHR_TO_ANGSTROM, rtol=1e-14)
    assert ds_md.cells is not None
    np.testing.assert_allclose(ds_md.cells, cell_bohr * BOHR_TO_ANGSTROM, rtol=1e-14)
    np.testing.assert_allclose(ds_md.energies, ene_ha * HARTREE_TO_KJ_MOL, rtol=1e-14)
    np.testing.assert_allclose(
        ds_md.forces,
        frc_ha_bohr * (HARTREE_TO_KJ_MOL / BOHR_TO_ANGSTROM),
        rtol=1e-14,
    )

    ds_ev_nm = ds_md.convert_units(length_unit="nm", energy_unit="eV")
    np.testing.assert_allclose(ds_ev_nm.positions, ds_md.positions / 10.0, rtol=1e-14)
    np.testing.assert_allclose(ds_ev_nm.energies, ds_md.energies / EV_TO_KJ_MOL, rtol=1e-14)
    np.testing.assert_allclose(
        ds_ev_nm.forces,
        ds_md.forces * (10.0 / EV_TO_KJ_MOL),
        rtol=1e-14,
    )

    ds_kcal = ds_md.convert_units(length_unit="angstrom", energy_unit="kcal/mol")
    np.testing.assert_allclose(ds_kcal.energies, ds_md.energies / KCAL_TO_KJ_MOL, rtol=1e-14)

    roundtrip = ds_ev_nm.convert_units(length_unit="bohr", energy_unit="hartree")
    np.testing.assert_allclose(roundtrip.positions, pos_bohr, rtol=1e-13)
    np.testing.assert_allclose(roundtrip.energies, ene_ha, rtol=1e-13)
    np.testing.assert_allclose(roundtrip.forces, frc_ha_bohr, rtol=1e-13)


def test_dataset_grouped_npz_splitting_logo_warmup_and_atomic_baseline(tmp_path):
    rng = np.random.default_rng(123)
    kinds = np.array(["O", "O", "H", "H", "H", "H", "H"])
    payload: dict[str, np.ndarray] = {"kinds": kinds}
    for seed_idx in (1, 2, 3, 4):
        prefix = f"seed{seed_idx}"
        payload[f"{prefix}_x"] = rng.normal(0.0, 1.5, size=(10, 7, 3))
        payload[f"{prefix}_E"] = -34.68 + rng.normal(0.0, 0.01, size=(10,))
        payload[f"{prefix}_F"] = rng.normal(0.0, 0.05, size=(10, 7, 3))
    archive_path = tmp_path / "grouped_h5o2.npz"
    np.savez(archive_path, **payload)

    ds = MLIPDataset.from_grouped_npz(archive_path)
    assert ds.n_frames == 40
    assert ds.n_atoms == 7
    assert ds.unique_groups == ("seed1", "seed2", "seed3", "seed4")
    np.testing.assert_array_equal(ds.atomic_numbers, [8, 8, 1, 1, 1, 1, 1])
    assert ds.length_unit == "angstrom"
    assert ds.energy_unit == "kJ/mol"
    assert ds.step_indices is not None
    np.testing.assert_array_equal(ds.step_indices[:10], np.arange(10))

    # Trajectory-grouped split prevents leakage and rejects overlap or unknown groups.
    train_ds, val_ds = ds.split_by_group(["seed1", "seed3"], ["seed4"])
    assert set(train_ds.unique_groups) == {"seed1", "seed3"}
    assert set(val_ds.unique_groups) == {"seed4"}
    assert set(train_ds.group_ids.tolist()).isdisjoint(set(val_ds.group_ids.tolist()))
    assert "seed2" not in set(train_ds.unique_groups) | set(val_ds.unique_groups)

    with pytest.raises(ValueError, match="disjoint"):
        ds.split_by_group(["seed1", "seed2"], ["seed2", "seed3"])
    with pytest.raises(ValueError, match="unknown group"):
        ds.split_by_group(["seed1"], ["seed99"])

    # Leave-one-group-out on non-sealed runs excludes seed2 from every fold.
    folds = ds.leave_one_group_out(groups=["seed1", "seed3", "seed4"])
    assert len(folds) == 3
    assert [held for held, _, _ in folds] == ["seed1", "seed3", "seed4"]
    for held, f_train, f_val in folds:
        assert f_val.unique_groups == (held,)
        assert held not in f_train.unique_groups
        assert "seed2" not in f_train.unique_groups
        assert "seed2" not in f_val.unique_groups

    # Warmup exclusion keeps only steps >= min_step per trajectory.
    trimmed = ds.filter_by_step(3)
    assert trimmed.n_frames == 4 * 7
    assert trimmed.step_indices is not None
    assert int(np.min(trimmed.step_indices)) == 3

    # Rank-1 single-stoichiometry baseline gives exact uniform per-atom baseline in FP64.
    refs_rank1 = fit_atomic_reference_energies(ds)
    expected_uniform = float(np.mean(ds.energies) / 7.0)
    assert set(refs_rank1.keys()) == {1, 8}
    np.testing.assert_allclose(refs_rank1[1], expected_uniform, rtol=1e-14)
    np.testing.assert_allclose(refs_rank1[8], expected_uniform, rtol=1e-14)
    shifted = ds.energies - (2.0 * refs_rank1[8] + 5.0 * refs_rank1[1])
    np.testing.assert_allclose(np.mean(shifted), 0.0, atol=1e-10)

    # Multi-stoichiometry dataset (rank 2) recovers exact per-species linear energies.
    multi_z = np.array([[8, 1, 1], [8, 8, 1], [1, 1, 1], [8, 8, 8]], dtype=np.int32)
    true_o, true_h = -196800.5, -1312.25
    multi_e = np.array(
        [
            true_o + 2 * true_h,
            2 * true_o + true_h,
            3 * true_h,
            3 * true_o,
        ],
        dtype=np.float64,
    )
    multi_ds = MLIPDataset.from_arrays(
        multi_z,
        np.zeros((4, 3, 3), dtype=np.float64),
        multi_e,
        np.zeros((4, 3, 3), dtype=np.float64),
    )
    refs_multi = fit_atomic_reference_energies(multi_ds)
    np.testing.assert_allclose(refs_multi[8], true_o, rtol=1e-12)
    np.testing.assert_allclose(refs_multi[1], true_h, rtol=1e-12)


@pytest.mark.parametrize("basis", ["gaussian", "chebyshev"])
@pytest.mark.parametrize("activation", ["silu", "tanh"])
def test_behler_parrinello_symmetries_finite_diff_and_double_backward(basis, activation):
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        basis=basis,
        hidden_dims=(16, 12),
        activation=activation,
        atomic_reference_energies={1: -13000.0, 8: -13000.0},
    )
    model = BehlerParrinelloMLP(cfg, seed=5)
    term = MLIPForceTerm(model, z, cutoff=6.0, periodic=False)
    e0, f0 = term.energy_forces(pos, cell=None, pairs=None)
    mx.eval(e0, f0)

    # Translation invariance.
    shift = np.array([4.25, -3.1, 2.7], dtype=np.float32)
    e_tr, f_tr = term.energy_forces(pos + shift, cell=None, pairs=None)
    np.testing.assert_allclose(e_tr, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_tr, f0, atol=1e-5)

    # SO(3) rotation invariance (energy) and equivariance (forces).
    rot = _random_so3_rotation(19).astype(np.float32)
    e_rot, f_rot = term.energy_forces(pos @ rot.T, cell=None, pairs=None)
    np.testing.assert_allclose(e_rot, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_rot, np.asarray(f0) @ rot.T, atol=1e-5)

    # Identical-species H permutation invariance and equivariance.
    perm_h = np.array([0, 1, 5, 2, 6, 3, 4], dtype=np.int64)
    e_perm, f_perm = term.energy_forces(pos[perm_h], cell=None, pairs=None)
    np.testing.assert_allclose(e_perm, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_perm, np.asarray(f0)[perm_h], atol=1e-5)

    # Mixed-species atom reordering invariance.
    perm_all = np.array([4, 0, 2, 1, 6, 3, 5], dtype=np.int64)
    term_reordered = MLIPForceTerm(model, z[perm_all], cutoff=6.0, periodic=False)
    e_reord, f_reord = term_reordered.energy_forces(pos[perm_all], cell=None, pairs=None)
    np.testing.assert_allclose(e_reord, e0, atol=1e-4, rtol=1e-6)
    np.testing.assert_allclose(f_reord, np.asarray(f0)[perm_all], atol=1e-5)

    # Central finite-difference force parity on zero-reference model (full FP32 precision).
    cfg_zero_ref = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        basis=basis,
        hidden_dims=(16, 12),
        activation=activation,
        atomic_reference_energies=None,
    )
    model_fd = BehlerParrinelloMLP(cfg_zero_ref, seed=5)
    term_fd = MLIPForceTerm(model_fd, z, cutoff=6.0, periodic=False)
    _, f_ana = term_fd.energy_forces(pos, cell=None, pairs=None)
    h = 1e-3
    f_num = np.zeros_like(pos, dtype=np.float64)
    for atom_idx in range(pos.shape[0]):
        for axis in range(3):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[atom_idx, axis] += h
            p_minus[atom_idx, axis] -= h
            ep, _ = term_fd.energy_forces(p_plus, cell=None, pairs=None)
            em, _ = term_fd.energy_forces(p_minus, cell=None, pairs=None)
            f_num[atom_idx, axis] = -(float(ep.item()) - float(em.item())) / (2.0 * h)
    np.testing.assert_allclose(np.asarray(f_ana), f_num, atol=1e-3)

    # Double-backward (force-loss gradients w.r.t. parameters) has zero NaNs even
    # at a strictly collinear 180-degree O-H-O geometry (cos_theta == -1.0).
    collinear_pos = mx.array(
        [[[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0]]],
        dtype=mx.float32,
    )
    collinear_z = mx.array([[8, 1, 8]], dtype=mx.int32)

    def force_loss(net: BehlerParrinelloMLP) -> mx.array:
        def sum_e(p: mx.array) -> mx.array:
            return mx.sum(net.interaction_energies_batch(p, collinear_z))

        g = mx.grad(sum_e)(collinear_pos)
        return mx.mean(g * g)

    import mlx.nn as nn
    import mlx.utils as mutils

    loss_val, param_grads = nn.value_and_grad(model_fd, force_loss)(model_fd)
    flat_grads = mutils.tree_flatten(param_grads)
    mx.eval(loss_val, [g for _, g in flat_grads])
    assert math.isfinite(float(loss_val.item()))
    for key, grad_arr in flat_grads:
        assert bool(mx.all(mx.isfinite(grad_arr)).item()), f"non-finite double-backward grad: {key}"


def test_behler_parrinello_inspect_safetensors_hard_cutoff_and_nve(tmp_path):
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        basis="gaussian",
        hidden_dims=(20, 14),
        activation="silu",
        atomic_reference_energies={1: -10.5, 8: -25.25},
    )
    model = BehlerParrinelloMLP(cfg, seed=11)
    term = MLIPForceTerm(model, z, cutoff=6.0, periodic=False)
    graph = term.graph(pos, cell=None, pairs=None)

    insp_graph = model.inspect(graph)
    insp_pos = model.inspect(pos, z)
    np.testing.assert_allclose(insp_graph.total_energy, insp_pos.total_energy, atol=1e-6)
    np.testing.assert_allclose(insp_graph.atomic_energies, insp_pos.atomic_energies, atol=1e-6)
    np.testing.assert_allclose(insp_graph.descriptors, insp_pos.descriptors, atol=1e-6)

    # Energy decomposition consistency.
    np.testing.assert_allclose(
        mx.sum(insp_graph.atomic_energies), insp_graph.total_energy, atol=1e-5
    )
    np.testing.assert_allclose(
        insp_graph.atomic_interaction_energies + insp_graph.atomic_reference_energies,
        insp_graph.atomic_energies,
        atol=1e-6,
    )
    expected_refs = np.array([-25.25, -25.25, -10.5, -10.5, -10.5, -10.5, -10.5], dtype=np.float32)
    np.testing.assert_allclose(insp_graph.atomic_reference_energies, expected_refs, atol=1e-6)

    # Descriptor channel slices cover [0, D) contiguously and layer shapes match hidden_dims.
    channels = insp_graph.descriptor_channels
    assert channels == insp_graph.descriptor_slices
    assert channels[0].start == 0
    for prev, nxt in zip(channels, channels[1:], strict=False):
        assert prev.stop == nxt.start
    assert channels[-1].stop == insp_graph.descriptors.shape[1]
    assert [c.neighbor_species for c in channels if c.kind == "radial"] == [(1,), (8,)]
    assert [c.neighbor_species for c in channels if c.kind == "angular"] == [(1, 1), (1, 8), (8, 8)]
    assert len(insp_graph.layer_outputs) == 2
    assert insp_graph.layer_outputs[0].shape == (7, 20)
    assert insp_graph.layer_outputs[1].shape == (7, 14)

    # Separate per-species MLPs: perturbing Oxygen weights does not alter Hydrogen energies.
    before_h = np.array(insp_graph.atomic_interaction_energies)[2:]
    model.species_nets["z8"].layers[-1].bias = model.species_nets["z8"].layers[-1].bias + 1.5
    after = model.inspect(graph)
    np.testing.assert_allclose(np.array(after.atomic_interaction_energies)[2:], before_h, atol=1e-6)
    np.testing.assert_allclose(
        np.array(after.atomic_interaction_energies)[:2],
        np.array(insp_graph.atomic_interaction_energies)[:2] + 1.5,
        atol=1e-5,
    )

    # Safetensors exact round-trip (weights, standardization stats, FP64 atomic reference energies).
    model.descriptor_mean = mx.full((cfg.descriptor_dim,), 0.25, dtype=mx.float32)
    model.descriptor_std = mx.full((cfg.descriptor_dim,), 1.75, dtype=mx.float32)
    model.output_scale = mx.array(12.5, dtype=mx.float32)
    model.freeze(keys=["descriptor_mean", "descriptor_std", "output_scale"], recurse=False)
    model._descriptor_standardized = True
    ckpt_path = tmp_path / "bp_model.safetensors"
    model.save_safetensors(ckpt_path)
    reloaded = BehlerParrinelloMLP.load_safetensors(ckpt_path)
    assert reloaded.is_descriptor_standardized is True
    assert reloaded.config.atomic_reference_energies == cfg.atomic_reference_energies
    e_orig, f_orig = term.energy_forces(pos, cell=None, pairs=None)
    term_reloaded = MLIPForceTerm(reloaded, z, cutoff=6.0, periodic=False)
    e_rel, f_rel = term_reloaded.energy_forces(pos, cell=None, pairs=None)
    np.testing.assert_allclose(e_rel, e_orig, atol=1e-6)
    np.testing.assert_allclose(f_rel, f_orig, atol=1e-6)

    # Hard cutoff stays nonzero right below cutoff while cosine vanishes smoothly near cutoff.
    cfg_cos = BehlerParrinelloConfig(species=(1,), cutoff=2.0, cutoff_envelope="cosine")
    cfg_hard = BehlerParrinelloConfig(species=(1,), cutoff=2.0, cutoff_envelope="hard")
    near_cut = np.array([[0.0, 0.0, 0.0], [1.98, 0.0, 0.0]], dtype=np.float32)
    d_cos = np.asarray(BehlerParrinelloMLP(cfg_cos).inspect(near_cut, [1, 1]).descriptors)
    d_hard = np.asarray(BehlerParrinelloMLP(cfg_hard).inspect(near_cut, [1, 1]).descriptors)
    assert float(np.max(np.abs(d_cos))) < 0.02 * float(np.max(np.abs(d_hard)))

    # End-to-end gas-phase NVE energy conservation on 7-atom H5O2+ with cell=None.
    cfg_nve = BehlerParrinelloConfig(species=(1, 8), cutoff=6.0, hidden_dims=(16, 16))
    nve_model = BehlerParrinelloMLP(cfg_nve, seed=3)
    nve_term = MLIPForceTerm(nve_model, z, cutoff=6.0, periodic=False)
    masses = mx.array([15.999, 15.999, 1.008, 1.008, 1.008, 1.008, 1.008], dtype=mx.float32)
    velocities = mx.array(
        [
            [0.01, 0.0, 0.0],
            [-0.01, 0.0, 0.0],
            [0.0, 0.03, -0.01],
            [0.0, -0.01, 0.01],
            [0.01, -0.01, 0.0],
            [-0.01, 0.01, 0.0],
            [0.0, -0.02, 0.0],
        ],
        dtype=mx.float32,
    )
    nve = simulate_nve(
        pos,
        velocities,
        masses=masses,
        cell=None,
        force_terms=nve_term,
        neighbor_manager=None,
        config=SimulationConfig(dt=0.002, steps=50, diagnostic_interval=1),
    )
    total_e = np.asarray(nve.total_energy)
    assert np.all(np.isfinite(total_e))
    assert float(np.max(np.abs(total_e - total_e[0]))) < 1e-4


def test_closed_loop_work_vanishes_for_conservative_and_is_nonzero_for_direct_force():
    z, pos = _zundel_geometry()
    v0 = pos.astype(np.float64)
    v1 = v0.copy()
    v1[2] += np.array([0.35, 0.15, 0.05])
    v1[0] += np.array([-0.15, 0.10, 0.0])
    v2 = v0.copy()
    v2[1] += np.array([0.10, -0.25, 0.18])
    v2[3] += np.array([-0.20, 0.20, -0.10])
    vertices = (v0, v1, v2)

    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(16, 16),
        activation="silu",
        cutoff_envelope="cosine",
    )
    bp_model = BehlerParrinelloMLP(cfg, seed=7)
    bp_term = MLIPForceTerm(bp_model, z, cutoff=6.0, periodic=False)
    bp_work = _triangle_loop_work(
        lambda x: bp_term.energy_forces(x.astype(np.float32), cell=None, pairs=None)[1],
        vertices,
    )
    assert abs(bp_work) <= 1e-5

    direct = DirectForceMLP(cfg, atomic_numbers=z, edge_hidden_dim=16, seed=7)
    assert direct.uses_neighbor_list is False
    assert direct.supports_virial is False
    assert direct.supports_npt is False

    # Symmetries and Newton's third law on DirectForceMLP.
    e_direct, f0 = direct.energy_forces(v0.astype(np.float32), cell=None, pairs=None)
    mx.eval(e_direct, f0)
    assert float(e_direct.item()) == 0.0
    np.testing.assert_allclose(np.sum(np.asarray(f0), axis=0), np.zeros(3), atol=1e-5)

    shift = np.array([2.5, -1.7, 3.3], dtype=np.float32)
    f_tr = direct.predict_forces(v0.astype(np.float32) + shift)
    np.testing.assert_allclose(f_tr, f0, atol=1e-5)

    rot = _random_so3_rotation(31).astype(np.float32)
    f_rot = direct.predict_forces(v0.astype(np.float32) @ rot.T)
    np.testing.assert_allclose(f_rot, np.asarray(f0) @ rot.T, atol=1e-5)

    perm_h = np.array([0, 1, 5, 2, 6, 3, 4], dtype=np.int64)
    f_perm = direct.predict_forces(v0.astype(np.float32)[perm_h])
    np.testing.assert_allclose(f_perm, np.asarray(f0)[perm_h], atol=1e-5)

    # Genuine multi-body non-conservative curl produces strictly non-zero closed-loop work.
    direct_work = _triangle_loop_work(
        lambda x: direct.predict_forces(x.astype(np.float32)),
        vertices,
    )
    assert abs(direct_work) > 1e-2


def test_train_mlip_accuracy_metrics_snapshots_warm_start_and_direct_force():
    ds = _make_grouped_water_dataset(n_groups=4, frames_per_group=24, seed=101, offset=-91050.0)
    train_ds, val_ds = ds.split_by_group(["run_0", "run_1", "run_2"], ["run_3"])
    assert set(train_ds.group_ids.tolist()).isdisjoint(set(val_ds.group_ids.tolist()))

    refs = fit_atomic_reference_energies(train_ds)
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=5.0,
        radial_etas=(1.5, 1.5, 1.5, 1.5, 1.5, 1.5),
        radial_shifts=(0.75, 1.0, 1.3, 1.7, 2.2, 3.0),
        angular_etas=(0.02, 0.15),
        angular_zetas=(1.0, 4.0),
        hidden_dims=(24, 24),
        activation="silu",
        atomic_reference_energies=refs,
    )
    model = BehlerParrinelloMLP(cfg, seed=0)
    model.fit_descriptor_standardization(train_ds)
    initial_eval = evaluate_mlip(model, val_ds)
    init_e, init_f = MLIPForceTerm(model, [8, 1, 1], cutoff=5.0, periodic=False).energy_forces(
        val_ds.positions[0].astype(np.float32)
    )

    train_cfg = MLIPTrainingConfig(
        energy_weight=1.0,
        force_weight=20.0,
        learning_rate=1.5e-2,
        epochs=60,
        batch_size=24,
        seed=0,
        grad_clip_norm=50.0,
        lr_schedule="cosine",
        n_snapshots=12,
    )
    res = train_mlip(model, train_ds, val_data=val_ds, config=train_cfg)

    # History lengths and both MAE and per-component RMSE metrics match evaluate_mlip.
    assert len(res.train_loss) == 60
    assert len(res.val_loss) == 60
    assert len(res.train_energy_mae) == len(res.train_energy_rmse) == 60
    assert len(res.train_force_mae) == len(res.train_force_rmse) == 60
    assert len(res.val_energy_mae) == len(res.val_energy_rmse) == 60
    assert len(res.val_force_mae) == len(res.val_force_rmse) == 60
    assert 0 <= res.best_epoch < 60

    final_eval = evaluate_mlip(res.model, val_ds)
    np.testing.assert_allclose(res.val_energy_mae[-1], final_eval.energy_mae, rtol=1e-6)
    np.testing.assert_allclose(res.val_energy_rmse[-1], final_eval.energy_rmse, rtol=1e-6)
    np.testing.assert_allclose(res.val_force_mae[-1], final_eval.force_mae, rtol=1e-6)
    np.testing.assert_allclose(res.val_force_rmse[-1], final_eval.force_rmse, rtol=1e-6)

    # Held-out trajectory group force MAE and RMSE both drop by > 5x.
    assert final_eval.force_mae < initial_eval.force_mae / 5.0
    assert final_eval.force_rmse < initial_eval.force_rmse / 5.0
    assert final_eval.energy_rmse < initial_eval.energy_rmse / 3.0

    # Weight snapshots: exact count, endpoints, read-only arrays, and prediction reproducibility.
    assert len(res.snapshot_steps) == 12
    assert len(res.weight_snapshots) == 12
    assert res.snapshot_steps[0] == 0
    assert res.snapshot_steps[-1] == res.total_steps
    assert list(res.snapshot_steps) == sorted(set(res.snapshot_steps))
    assert res.weight_snapshots[0]["species_nets.z1.layers.0.weight"].flags.writeable is False

    probe_pos = val_ds.positions[0].astype(np.float32)
    final_term = MLIPForceTerm(res.model, [8, 1, 1], cutoff=5.0, periodic=False)
    final_e, final_f = final_term.energy_forces(probe_pos)
    replay = BehlerParrinelloMLP(cfg, seed=99)
    replay_term = MLIPForceTerm(replay, [8, 1, 1], cutoff=5.0, periodic=False)
    replay.load_state_dict(res.weight_snapshots[0])
    re_init_e, re_init_f = replay_term.energy_forces(probe_pos)
    np.testing.assert_allclose(re_init_e, init_e, atol=1e-5)
    np.testing.assert_allclose(re_init_f, init_f, atol=1e-5)

    replay.load_state_dict(res.weight_snapshots[-1])
    re_final_e, re_final_f = replay_term.energy_forces(probe_pos)
    np.testing.assert_allclose(re_final_e, final_e, atol=1e-5)
    np.testing.assert_allclose(re_final_f, final_f, atol=1e-5)

    # Warm-start continuation preserves standardization and continues from trained weights.
    mean_before = np.array(res.model.descriptor_mean, copy=True)
    std_before = np.array(res.model.descriptor_std, copy=True)
    aug_ds = _make_grouped_water_dataset(n_groups=4, frames_per_group=16, seed=202, offset=-91050.0)
    cont_res = train_mlip(
        res.model,
        aug_ds,
        val_data=val_ds,
        learning_rate=2e-3,
        epochs=8,
        batch_size=32,
        seed=1,
        snapshot_steps=(0, 4),
    )
    np.testing.assert_array_equal(np.asarray(cont_res.model.descriptor_mean), mean_before)
    np.testing.assert_array_equal(np.asarray(cont_res.model.descriptor_std), std_before)
    assert cont_res.snapshot_steps == (0, 4)
    replay.load_state_dict(cont_res.weight_snapshots[0])
    re_cont0_e, re_cont0_f = replay_term.energy_forces(probe_pos)
    np.testing.assert_allclose(re_cont0_e, final_e, atol=1e-5)
    np.testing.assert_allclose(re_cont0_f, final_f, atol=1e-5)
    assert cont_res.val_force_rmse[0] < initial_eval.force_rmse / 4.0

    # Training DirectForceMLP reduces force MAE and RMSE directly.
    direct = DirectForceMLP(cfg, atomic_numbers=[8, 1, 1], edge_hidden_dim=16, seed=2)
    direct_init = evaluate_mlip(direct, val_ds)
    assert math.isnan(direct_init.energy_mae)
    assert math.isnan(direct_init.energy_rmse)
    direct_res = train_mlip(
        direct,
        train_ds,
        val_data=val_ds,
        learning_rate=1.5e-2,
        epochs=40,
        batch_size=24,
        seed=2,
    )
    assert direct_res.val_force_mae[-1] < direct_init.force_mae / 2.5
    assert direct_res.val_force_rmse[-1] < direct_init.force_rmse / 2.5


def test_mlip_ensemble_mean_and_spread_single_batched_and_singleton():
    z, pos = _zundel_geometry()
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=6.0,
        hidden_dims=(12, 12),
        atomic_reference_energies={1: -5.0, 8: -12.0},
    )
    models = [BehlerParrinelloMLP(cfg, seed=s) for s in (10, 20, 30)]
    ensemble = MLIPEnsemble(models, cutoff=6.0, atomic_numbers=z)
    assert len(ensemble) == 3

    # Single geometry check against manual member evaluations.
    pred = ensemble.predict(pos)
    manual_e = []
    manual_f = []
    manual_ae = []
    for member in models:
        term = MLIPForceTerm(member, z, cutoff=6.0, periodic=False)
        graph = term.graph(pos, cell=None, pairs=None)
        e_m, f_m = term.energy_forces(pos, cell=None, pairs=None)
        ae_m = member.atomic_energies(graph)
        manual_e.append(float(e_m.item()))
        manual_f.append(np.asarray(f_m, dtype=np.float64))
        manual_ae.append(np.asarray(ae_m, dtype=np.float64))

    e_arr = np.array(manual_e, dtype=np.float64)
    f_arr = np.stack(manual_f, axis=0)
    ae_arr = np.stack(manual_ae, axis=0)
    f_mean_ref = np.mean(f_arr, axis=0)
    f_diff_ref = f_arr - f_mean_ref[None, :, :]
    atom_spread_ref = np.sqrt(np.mean(np.sum(f_diff_ref * f_diff_ref, axis=-1), axis=0))

    np.testing.assert_allclose(pred.member_energies, e_arr, atol=1e-5)
    np.testing.assert_allclose(pred.member_forces, f_arr, atol=1e-5)
    np.testing.assert_allclose(pred.member_atomic_energies, ae_arr, atol=1e-5)
    np.testing.assert_allclose(pred.energy_mean, np.mean(e_arr), atol=1e-5)
    np.testing.assert_allclose(pred.energy_std, np.std(e_arr, ddof=0), atol=1e-5)
    np.testing.assert_allclose(pred.force_mean, f_mean_ref, atol=1e-5)
    np.testing.assert_allclose(pred.force_std, np.std(f_arr, axis=0, ddof=0), atol=1e-5)
    np.testing.assert_allclose(pred.atom_force_spread, atom_spread_ref, atol=1e-5)
    np.testing.assert_allclose(pred.max_atom_force_spread, np.max(atom_spread_ref), atol=1e-5)

    # ForceTerm compatibility returns mean energy and forces.
    ef_e, ef_f = ensemble.energy_forces(pos)
    np.testing.assert_allclose(ef_e, pred.energy_mean, atol=1e-6)
    np.testing.assert_allclose(ef_f, pred.force_mean, atol=1e-6)

    # Batched geometry check.
    pos2 = pos + np.array([[0.05, -0.02, 0.01]] + [[0.0, 0.0, 0.0]] * 6, dtype=np.float32)
    batch = np.stack([pos, pos2], axis=0)
    bpred = ensemble.predict(batch)
    assert bpred.member_energies.shape == (3, 2)
    assert bpred.member_forces.shape == (3, 2, 7, 3)
    assert bpred.member_atomic_energies.shape == (3, 2, 7)
    assert bpred.energy_mean.shape == (2,)
    assert bpred.atom_force_spread.shape == (2, 7)
    assert bpred.max_atom_force_spread.shape == (2,)
    np.testing.assert_allclose(bpred.energy_mean[0], pred.energy_mean, atol=1e-5)
    np.testing.assert_allclose(bpred.force_mean[0], pred.force_mean, atol=1e-5)
    np.testing.assert_allclose(bpred.atom_force_spread[0], pred.atom_force_spread, atol=1e-5)

    # Periodic cell evaluation inside ensemble.
    cell = Cell.cubic(15.0)
    ppred = ensemble.predict(pos, cell=cell)
    np.testing.assert_allclose(ppred.energy_mean, pred.energy_mean, atol=1e-5)
    np.testing.assert_allclose(ppred.force_mean, pred.force_mean, atol=1e-5)

    # Singleton ensemble produces exact zero spreads without NaNs.
    singleton = MLIPEnsemble([models[0]], cutoff=6.0, atomic_numbers=z)
    spred = singleton.predict(pos)
    assert float(spred.energy_std.item()) == 0.0
    np.testing.assert_array_equal(np.asarray(spred.force_std), np.zeros((7, 3)))
    np.testing.assert_array_equal(np.asarray(spred.atom_force_spread), np.zeros((7,)))


def test_edge_cases_single_diatomic_chunked_angular_periodic_and_energy_bias_grad(monkeypatch):
    import mlx.nn as nn
    import mlx.utils as mutils

    import mlx_atomistic.mlip_train as mlip_train_mod
    from mlx_atomistic.neighbors import build_neighbor_list

    # 1. Single isolated atom and diatomic molecule stay finite through double-backward.
    cfg = BehlerParrinelloConfig(
        species=(1, 8),
        cutoff=5.0,
        angular_zetas=(1.0, 2.5),
        hidden_dims=(8,),
    )
    model = BehlerParrinelloMLP(cfg, seed=1)
    for atoms_pos, atoms_z in [
        (np.array([[0.0, 0.0, 0.0]], dtype=np.float32), np.array([8], dtype=np.int32)),
        (
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
            np.array([8, 1], dtype=np.int32),
        ),
    ]:
        term = MLIPForceTerm(model, atoms_z, cutoff=5.0, periodic=False)
        e_val, f_val = term.energy_forces(atoms_pos, cell=None, pairs=None)
        insp = model.inspect(atoms_pos, atoms_z)
        mx.eval(e_val, f_val, insp.descriptors)
        assert math.isfinite(float(e_val.item()))
        assert bool(mx.all(mx.isfinite(f_val)).item())
        assert bool(mx.all(mx.isfinite(insp.descriptors)).item())

    # 2. Chunked angular evaluation matches unchunked evaluation identically.
    z_zundel, pos_zundel = _zundel_geometry()
    unchunked = model.inspect(pos_zundel, z_zundel)
    with monkeypatch.context() as patch:
        patch.setattr(mlip_train_mod, "_ANGULAR_CHUNK_THRESHOLD", 3)
        patch.setattr(mlip_train_mod, "_ANGULAR_CHUNK_SIZE", 2)
        chunked = model.inspect(pos_zundel, z_zundel)
    np.testing.assert_allclose(chunked.descriptors, unchunked.descriptors, atol=1e-6)
    np.testing.assert_allclose(chunked.total_energy, unchunked.total_energy, atol=1e-6)

    # 3. Periodic MLIPForceTerm with BehlerParrinelloMLP wraps across box boundaries cleanly.
    cell = Cell.cubic(12.0)
    pos_wrapped = pos_zundel.copy()
    pos_wrapped[0] += np.array([12.0, -12.0, 0.0], dtype=np.float32)
    pairs = build_neighbor_list(pos_wrapped, cell, cutoff=5.0).pairs
    periodic_term = MLIPForceTerm(model, z_zundel, cutoff=5.0, periodic=True)
    gas_term = MLIPForceTerm(model, z_zundel, cutoff=5.0, periodic=False)
    e_pbc, f_pbc = periodic_term.energy_forces(pos_wrapped, cell=cell, pairs=pairs)
    e_gas, f_gas = gas_term.energy_forces(pos_zundel, cell=None, pairs=None)
    np.testing.assert_allclose(e_pbc, e_gas, atol=1e-5)
    np.testing.assert_allclose(f_pbc, f_gas, atol=1e-5)

    # 4. Regression guard: energy loss flows into readout biases through _batch_energy_forces_bp.
    pos_b = mx.array(pos_zundel[None, :, :], dtype=mx.float32)
    z_b = mx.array(z_zundel[None, :], dtype=mx.int32)
    target_e = mx.array([42.0], dtype=mx.float32)

    def energy_only_loss(net: BehlerParrinelloMLP) -> mx.array:
        pred_e, _ = mlip_train_mod._batch_energy_forces_bp(net, pos_b, z_b, None)
        return mx.mean((pred_e - target_e) ** 2)

    _, grads = nn.value_and_grad(model, energy_only_loss)(model)
    flat_g = dict(mutils.tree_flatten(grads))
    mx.eval(flat_g["species_nets.z1.layers.1.bias"], flat_g["species_nets.z8.layers.1.bias"])
    assert abs(float(flat_g["species_nets.z1.layers.1.bias"][0].item())) > 1.0
    assert abs(float(flat_g["species_nets.z8.layers.1.bias"][0].item())) > 1.0

    # 5. n_snapshots exceeding total_steps + 1 clamps cleanly to every step without duplicates.
    ds = _make_grouped_water_dataset(n_groups=2, frames_per_group=4, seed=9)
    res = train_mlip(model, ds, epochs=2, batch_size=4, n_snapshots=60)
    assert res.total_steps == 4
    assert res.snapshot_steps == (0, 1, 2, 3, 4)
    assert len(res.weight_snapshots) == 5
