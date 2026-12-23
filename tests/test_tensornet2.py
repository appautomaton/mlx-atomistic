"""CPU unit tests for the pure-MLX TensorNet2 model and AceFFForceTerm."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.tensornet2 import (
    DEFAULT_SUPPORTED_ELEMENTS,
    EV_TO_KJ_MOL_CODATA,
    OPENMM_ML_ADAPTER_EV_TO_KJ_MOL,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
    _forward_interaction_and_charges,
    charge_equilibrate,
    compose_tensor,
    cosine_cutoff,
    coulomb_damping,
    decompose_tensor,
    exp_normal_smearing,
    outer_to_symtensor,
    skewtensor_to_vector,
    tensor_matmul_o3,
    tensor_matmul_so3,
    tensor_norm,
    tensornet2_energy,
    tensornet2_energy_forces,
    vector_to_skewtensor,
)


def _make_config(**overrides) -> TensorNet2Config:
    base = {
        "embedding_dimension": 8,
        "num_layers": 2,
        "num_rbf": 6,
        "rbf_type": "expnorm",
        "trainable_rbf": False,
        "activation": "silu",
        "cutoff_lower": 0.0,
        "cutoff_upper": 5.0,
        "max_z": 60,
        "equivariance_invariance_group": "O(3)",
        "q_dim": 3,
        "output_model": "ScalarPlusWeightedCoulomb",
        "output_mlp_num_layers": 0,
        "reduce_op": "sum",
        "q_weights": (0.2, 0.3, 0.5),
        "coulomb_cutoff": None,
        "coulomb_epsilon_solvent": 78.3,
        "coulomb_damping_cutoff": 4.6,
        "standardize": False,
        "mean": 0.0,
        "std": 1.0,
        "remove_ref_energy": False,
        "repulsion": False,
        "supported_elements": DEFAULT_SUPPORTED_ELEMENTS,
        "supported_total_charges": None,
    }
    base.update(overrides)
    return TensorNet2Config.from_mapping(base)


def _make_state_dict(
    config: TensorNet2Config,
    *,
    seed: int = 0,
    scale: float = 0.25,
    atomref: dict[int, float] | None = None,
    include_qweights: bool = True,
) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    h = config.embedding_dimension
    num_rbf = config.num_rbf
    q_dim = config.q_dim
    max_z = config.max_z

    def randn(*shape: int, factor: float = scale) -> mx.array:
        return mx.array((rng.standard_normal(shape) * factor).astype(np.float32))

    def add_linear(d: dict[str, mx.array], prefix: str, in_f: int, out_f: int, bias: bool = True):
        fan = math.sqrt(2.0 / (in_f + out_f))
        d[f"{prefix}.weight"] = randn(out_f, in_f, factor=scale * fan * 2.0)
        if bias:
            d[f"{prefix}.bias"] = randn(out_f, factor=scale * 0.1)

    def add_ln(d: dict[str, mx.array], prefix: str, features: int):
        d[f"{prefix}.weight"] = mx.array(
            (1.0 + rng.standard_normal(features) * 0.05).astype(np.float32)
        )
        d[f"{prefix}.bias"] = randn(features, factor=0.05)

    def add_mlp(
        d: dict[str, mx.array],
        prefix: str,
        in_f: int,
        hid_f: int,
        out_f: int,
        num_hidden: int,
    ):
        add_linear(d, f"{prefix}.layers.0", in_f, hid_f)
        for i in range(num_hidden):
            add_linear(d, f"{prefix}.layers.{2 * (i + 1)}", hid_f, hid_f)
        add_linear(d, f"{prefix}.layers.{2 * (num_hidden + 1)}", hid_f, out_f)

    def add_cp(d: dict[str, mx.array], prefix: str):
        add_ln(d, f"{prefix}.q_norm", 3 * h)
        add_mlp(d, f"{prefix}.q_mlp", 3 * h, h, 2 * q_dim, 1)

    state: dict[str, mx.array] = {}
    start_val = math.exp(-config.cutoff_upper + config.cutoff_lower)
    means = np.linspace(start_val, 1.0, num_rbf, dtype=np.float32)
    betas = np.full(
        (num_rbf,), (2.0 / num_rbf * (1.0 - start_val)) ** -2, dtype=np.float32
    )
    state["representation_model.distance_expansion.means"] = mx.array(means)
    state["representation_model.distance_expansion.betas"] = mx.array(betas)

    ep = "representation_model.tensor_embedding"
    state[f"{ep}.emb.weight"] = randn(max_z, h, factor=scale)
    add_linear(state, f"{ep}.emb2", 2 * h, h)
    add_linear(state, f"{ep}.distance_proj1", num_rbf, h)
    add_linear(state, f"{ep}.distance_proj2", num_rbf, h)
    add_linear(state, f"{ep}.distance_proj3", num_rbf, h)
    add_ln(state, f"{ep}.init_norm", h)
    add_linear(state, f"{ep}.linears_scalar.0", h, 2 * h)
    add_linear(state, f"{ep}.linears_scalar.1", 2 * h, 3 * h)
    for i in range(3):
        add_linear(state, f"{ep}.linears_tensor.{i}", h, h, bias=False)

    add_cp(state, "representation_model.charge_predict_0")

    for layer_idx in range(config.num_layers):
        lp = f"representation_model.layers.{layer_idx}"
        add_linear(state, f"{lp}.linears_scalar.0", num_rbf + 2 * q_dim, h)
        add_linear(state, f"{lp}.linears_scalar.1", h, 2 * h)
        add_linear(state, f"{lp}.linears_scalar.2", 2 * h, 3 * h)
        for i in range(6):
            add_linear(state, f"{lp}.linears_tensor.{i}", h, h, bias=False)
        add_cp(state, f"representation_model.charge_predicts.{layer_idx}")

    add_ln(state, "representation_model.out_norm", 3 * h)
    add_linear(state, "representation_model.linear", 3 * h, h)
    add_mlp(
        state,
        "output_model.output_network",
        h,
        h // 2,
        1,
        config.output_mlp_num_layers,
    )
    if include_qweights:
        qw = np.repeat(np.asarray(config.q_weights, dtype=np.float32), q_dim)
        state["output_model.qweights"] = mx.array(qw)

    if atomref is not None:
        table = np.zeros((max_z, 1), dtype=np.float64)
        for z, val in atomref.items():
            table[z, 0] = val
        state["prior_model.0.atomref.weight"] = mx.array(table.astype(np.float32))
        state["prior_model.0.initial_atomref"] = mx.array(table.astype(np.float32))

    return state


def _sample_molecule() -> tuple[np.ndarray, np.ndarray]:
    z = np.array([6, 8, 7, 1, 1], dtype=np.int32)
    pos = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.22, 0.15, -0.08],
            [-1.31, 0.28, 0.11],
            [-1.92, -0.45, 0.39],
            [-1.58, 1.18, -0.25],
        ],
        dtype=np.float32,
    )
    return z, pos


def _random_orthogonal(rng: np.random.Generator, *, improper: bool = False) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    if improper:
        q[:, 0] *= -1.0
    return q.astype(np.float32)


def test_no_torch_imported():
    assert "torch" not in sys.modules


def test_unit_constants_remain_distinct():
    assert math.isclose(EV_TO_KJ_MOL_CODATA, 96.48533212331002, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(OPENMM_ML_ADAPTER_EV_TO_KJ_MOL, 96.4916, rel_tol=0.0, abs_tol=1e-12)
    assert EV_TO_KJ_MOL_CODATA != OPENMM_ML_ADAPTER_EV_TO_KJ_MOL


def test_tensor_primitives_and_elementwise_matmul():
    rng = np.random.default_rng(7)
    t_np = rng.standard_normal((2, 4, 3, 3, 5)).astype(np.float32)
    y_np = rng.standard_normal((2, 4, 3, 3, 5)).astype(np.float32)
    t = mx.array(t_np)
    y = mx.array(y_np)

    iso, skew, sym = decompose_tensor(t)
    rebuilt = compose_tensor(iso, skew, sym)
    np.testing.assert_allclose(np.asarray(rebuilt), t_np, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(skew), -np.asarray(mx.swapaxes(skew, -3, -2)), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(sym), np.asarray(mx.swapaxes(sym, -3, -2)), atol=1e-6
    )
    trace = np.asarray(sym[..., 0, 0, :] + sym[..., 1, 1, :] + sym[..., 2, 2, :])
    np.testing.assert_allclose(trace, 0.0, atol=1e-5)

    vec = skewtensor_to_vector(skew)
    np.testing.assert_allclose(np.asarray(vector_to_skewtensor(vec)), np.asarray(skew), atol=1e-6)

    sym_proj = outer_to_symtensor(t)
    np.testing.assert_allclose(np.asarray(sym_proj), np.asarray(sym), atol=1e-6)

    norm_expected = np.sum(t_np.astype(np.float64) ** 2, axis=(-3, -2))
    np.testing.assert_allclose(np.asarray(tensor_norm(t)), norm_expected, rtol=1e-5, atol=1e-5)

    so3_expected = np.einsum(
        "...ikf,...kjf->...ijf", y_np.astype(np.float64), t_np.astype(np.float64)
    )
    o3_expected = so3_expected + np.einsum(
        "...ikf,...kjf->...ijf", t_np.astype(np.float64), y_np.astype(np.float64)
    )
    np.testing.assert_allclose(np.asarray(tensor_matmul_so3(y, t)), so3_expected, atol=1e-5)
    np.testing.assert_allclose(np.asarray(tensor_matmul_o3(y, t)), o3_expected, atol=1e-5)


def test_radial_primitives_and_damping_gradients():
    d = mx.array([0.0, 0.5, 2.5, 4.6, 5.0, 6.0], dtype=mx.float32)
    env = np.asarray(cosine_cutoff(d, 0.0, 5.0))
    assert np.isclose(env[0], 1.0)
    assert np.isclose(env[2], 0.5)
    assert env[4] == 0.0
    assert env[5] == 0.0

    env_lo = np.asarray(cosine_cutoff(mx.array([0.0, 0.5, 1.0, 3.0, 5.0]), 1.0, 5.0))
    assert env_lo[0] == 0.0
    assert env_lo[1] == 0.0
    assert env_lo[2] == 0.0
    assert env_lo[3] > 0.0
    assert env_lo[4] == 0.0

    means = mx.array([0.2, 0.6, 1.0], dtype=mx.float32)
    betas = mx.array([4.0, 4.0, 4.0], dtype=mx.float32)
    rbf_0 = np.asarray(exp_normal_smearing(mx.array([0.0]), means, betas, 1.0, 5.0))
    assert np.all(rbf_0 > 0.0), "ExpNormalSmearing must use CosineCutoff(0, cutoff_upper)"

    damp, grad_d = mx.value_and_grad(lambda r: mx.sum(coulomb_damping(r, rc=4.6)))(d)
    damp_np = np.asarray(coulomb_damping(d, rc=4.6))
    assert np.isclose(damp_np[0], 0.0, atol=1e-6)
    assert 0.0 < damp_np[1] < damp_np[2] < 1.0
    assert np.isclose(damp_np[3], 1.0, atol=1e-6)
    assert np.isclose(damp_np[5], 1.0, atol=1e-6)
    assert np.all(np.isfinite(np.asarray(grad_d)))
    assert np.isfinite(float(np.asarray(damp)))


def test_self_loop_contribution_and_edge_sign_convention():
    config = _make_config(num_layers=0, q_weights=(1.0,))
    state = _make_state_dict(config, seed=11)
    weights = TensorNet2Weights.from_state_dict(state, config)

    # Single atom has only the (0, 0) self-loop; RBF(0) != 0 gives nonzero output.
    out_single = tensornet2_energy(
        weights,
        config,
        np.array([6], dtype=np.int32),
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
    )
    assert np.isfinite(float(np.asarray(out_single.energy_interaction)))
    assert abs(float(np.asarray(out_single.energy_interaction))) > 1e-6

    # Check embedding sign convention directly: edge_vec[src, dst] = pos[src] - pos[dst].
    from mlx_atomistic.tensornet2 import _pairwise_geometry, _tensor_embedding

    pos = mx.array([[[0.0, 0.0, 0.0], [1.4, -0.3, 0.5]]], dtype=mx.float32)
    z = mx.array([[6, 8]], dtype=mx.int32)
    mask = mx.array([[True, True]], dtype=mx.bool_)
    ew, _, evn, em, _ = _pairwise_geometry(pos, mask, 0.0, 5.0)
    evn_np = np.asarray(evn)
    expected_01 = (np.asarray(pos[0, 0]) - np.asarray(pos[0, 1])) / np.linalg.norm(
        np.asarray(pos[0, 0]) - np.asarray(pos[0, 1])
    )
    np.testing.assert_allclose(evn_np[0, 0, 1], expected_01, atol=1e-6)
    np.testing.assert_allclose(evn_np[0, 1, 0], -expected_01, atol=1e-6)

    ea = exp_normal_smearing(ew, weights.rbf_means, weights.rbf_betas, 0.0, 5.0) * em[..., None]
    x_pos = _tensor_embedding(weights, config, z, mask, ew, evn, ea, em)
    x_neg = _tensor_embedding(weights, config, z, mask, ew, -evn, ea, em)
    iso_p, skew_p, sym_p = decompose_tensor(x_pos)
    iso_n, skew_n, sym_n = decompose_tensor(x_neg)
    np.testing.assert_allclose(np.asarray(iso_p), np.asarray(iso_n), atol=1e-5)
    np.testing.assert_allclose(np.asarray(sym_p), np.asarray(sym_n), atol=1e-5)
    np.testing.assert_allclose(np.asarray(skew_p), -np.asarray(skew_n), atol=1e-5)


def test_nan_safe_padding_matches_unpadded():
    config = _make_config()
    weights = TensorNet2Weights.from_state_dict(_make_state_dict(config, seed=3), config)
    z, pos = _sample_molecule()

    out_ref, f_ref = tensornet2_energy_forces(weights, config, z, pos, total_charge=-1.0)

    # Pad with 3 dummy atoms placed exactly on top of real atoms and each other.
    z_pad = np.concatenate([z, np.array([0, 6, 99], dtype=np.int32)])
    pos_pad = np.concatenate([pos, pos[:2], pos[:1]], axis=0)
    mask_pad = np.array([True] * len(z) + [False] * 3, dtype=bool)
    out_pad, f_pad = tensornet2_energy_forces(
        weights, config, z_pad, pos_pad, total_charge=-1.0, atom_mask=mask_pad
    )

    assert np.all(np.isfinite(np.asarray(f_pad)))
    assert np.all(np.isfinite(np.asarray(out_pad.charges)))
    np.testing.assert_allclose(
        float(np.asarray(out_pad.energy_interaction)),
        float(np.asarray(out_ref.energy_interaction)),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(out_pad.charges[: len(z)]), np.asarray(out_ref.charges), atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(out_pad.charges[len(z) :]), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(f_pad[: len(z)]), np.asarray(f_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(f_pad[len(z) :]), 0.0, atol=1e-7)


@pytest.mark.parametrize("reduce_op", ["sum", "mean"])
def test_standardize_prior_reduce_mean_order(reduce_op: str):
    atomref = {1: -13.6, 6: -1028.1, 7: -1480.3, 8: -2040.7}
    mean_val = 42.5
    std_val = 2.75

    cfg_base = _make_config(standardize=False, mean=0.0, std=1.0, reduce_op=reduce_op)
    cfg_std = _make_config(
        standardize=True, mean=mean_val, std=std_val, reduce_op=reduce_op
    )
    state = _make_state_dict(cfg_std, seed=5, atomref=atomref)
    w_base = TensorNet2Weights.from_state_dict(state, cfg_base)
    w_std = TensorNet2Weights.from_state_dict(state, cfg_std)

    for z, pos in (
        (
            np.array([6, 1, 1], dtype=np.int32),
            np.array([[0, 0, 0], [1.0, 0, 0], [-0.5, 0.9, 0]], np.float32),
        ),
        _sample_molecule(),
    ):
        n_atoms = len(z)
        out_raw = tensornet2_energy(w_base, cfg_base, z, pos, remove_ref_energy=True)
        out_full = tensornet2_energy(w_std, cfg_std, z, pos, remove_ref_energy=False)
        out_noref = tensornet2_energy(w_std, cfg_std, z, pos, remove_ref_energy=True)

        ref_sum = sum(atomref[int(zi)] for zi in z)
        expected_ref = ref_sum if reduce_op == "sum" else ref_sum / n_atoms
        # mean must be added ONCE per molecule (not N times).
        expected_full = (
            float(np.asarray(out_raw.energy_interaction)) * std_val + expected_ref + mean_val
        )
        expected_noref = float(np.asarray(out_raw.energy_interaction)) * std_val + mean_val

        np.testing.assert_allclose(out_full.total_energy_f64(), expected_full, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(
            out_noref.total_energy_f64(), expected_noref, rtol=1e-5, atol=1e-4
        )

        out_kj = tensornet2_energy(
            w_std, cfg_std, z, pos, remove_ref_energy=False, energy_scale=EV_TO_KJ_MOL_CODATA
        )
        np.testing.assert_allclose(
            out_kj.total_energy_f64(),
            out_full.total_energy_f64() * EV_TO_KJ_MOL_CODATA,
            rtol=1e-5,
            atol=1e-2,
        )


def test_qeq_charge_conservation():
    # Use scale=1.0 so synthetic f_u values stay O(1), matching trained weights where f_sum >> eps.
    config = _make_config()
    weights = TensorNet2Weights.from_state_dict(
        _make_state_dict(config, seed=13, scale=1.0), config
    )
    z, pos = _sample_molecule()

    for total_q in (-2.0, -1.0, 0.0, 1.0, 2.0):
        out = tensornet2_energy(weights, config, z, pos, total_charge=total_q)
        per_step = np.asarray(out.charges_per_step)
        assert per_step.shape == (len(z), config.num_layers + 1, config.q_dim)
        np.testing.assert_allclose(out.final_charges, per_step[:, -1, :], atol=1e-7)
        step_sums = np.sum(per_step, axis=0)
        np.testing.assert_allclose(step_sums, total_q, atol=1e-4)

    # Direct standalone primitive test including exact upstream eps=1e-6 behavior.
    q_raw = mx.array([[0.1, -0.2], [0.4, 0.3], [-0.2, 0.5]], dtype=mx.float32)
    f_raw = mx.array([[1.2, 0.5], [0.8, 1.4], [1.1, 0.9]], dtype=mx.float32)
    q_eq = charge_equilibrate(q_raw, f_raw, -1.0)
    np.testing.assert_allclose(np.sum(np.asarray(q_eq), axis=0), -1.0, atol=1e-5)

    f_small = mx.array([[0.002], [0.003]], dtype=mx.float32)
    q_small = mx.array([[0.1], [0.2]], dtype=mx.float32)
    q_eq_small = np.asarray(charge_equilibrate(q_small, f_small, 1.0, eps=1.0e-6))
    f_u = np.asarray(f_small) ** 2
    f_sum = float(np.sum(f_u))
    expected_small = np.asarray(q_small) + (f_u / (f_sum + 1.0e-6)) * (1.0 - 0.3)
    np.testing.assert_allclose(q_eq_small, expected_small, atol=1e-6)


@pytest.mark.parametrize("group", ["O(3)", "SO(3)"])
def test_translation_rotation_reflection_permutation_and_net_force(group: str):
    config = _make_config(equivariance_invariance_group=group)
    weights = TensorNet2Weights.from_state_dict(_make_state_dict(config, seed=19), config)
    z, pos = _sample_molecule()
    rng = np.random.default_rng(23)

    out0, f0 = tensornet2_energy_forces(weights, config, z, pos, total_charge=1.0)
    e0 = float(np.asarray(out0.energy_interaction))
    q0 = np.asarray(out0.charges)
    f0_np = np.asarray(f0)

    # Net force must cancel to ~0.
    np.testing.assert_allclose(np.sum(f0_np, axis=0), 0.0, atol=1e-5)

    # Translation invariance.
    shift = np.array([3.5, -2.1, 7.3], dtype=np.float32)
    out_t, f_t = tensornet2_energy_forces(weights, config, z, pos + shift, total_charge=1.0)
    np.testing.assert_allclose(float(np.asarray(out_t.energy_interaction)), e0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_t.charges), q0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_t), f0_np, atol=1e-4)

    # Proper SO(3) rotation.
    rot = _random_orthogonal(rng, improper=False)
    out_r, f_r = tensornet2_energy_forces(weights, config, z, pos @ rot.T, total_charge=1.0)
    np.testing.assert_allclose(float(np.asarray(out_r.energy_interaction)), e0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_r.charges), q0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_r), f0_np @ rot.T, atol=1e-4)

    # Improper O(3) reflection (guaranteed for O(3)).
    if group == "O(3)":
        refl = _random_orthogonal(rng, improper=True)
        out_m, f_m = tensornet2_energy_forces(weights, config, z, pos @ refl.T, total_charge=1.0)
        np.testing.assert_allclose(float(np.asarray(out_m.energy_interaction)), e0, atol=1e-4)
        np.testing.assert_allclose(np.asarray(out_m.charges), q0, atol=1e-4)
        np.testing.assert_allclose(np.asarray(f_m), f0_np @ refl.T, atol=1e-4)

    # Atom permutation equivariance.
    perm = np.array([3, 1, 4, 0, 2], dtype=np.int32)
    out_p, f_p = tensornet2_energy_forces(weights, config, z[perm], pos[perm], total_charge=1.0)
    np.testing.assert_allclose(float(np.asarray(out_p.energy_interaction)), e0, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_p.charges), q0[perm], atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_p), f0_np[perm], atol=1e-4)


def test_forces_and_parameter_gradients_match_central_fd():
    config = _make_config(
        embedding_dimension=8, num_layers=1, num_rbf=6, q_dim=2, q_weights=(0.4, 0.6)
    )
    state = _make_state_dict(config, seed=29, scale=0.35)
    weights = TensorNet2Weights.from_state_dict(state, config)
    z, pos = _sample_molecule()

    _, forces = tensornet2_energy_forces(weights, config, z, pos, total_charge=1.0)
    forces_np = np.asarray(forces)

    eps = 2.0e-3
    fd_forces = np.zeros_like(pos)
    for atom in range(pos.shape[0]):
        for axis in range(3):
            p_plus = pos.copy()
            p_minus = pos.copy()
            p_plus[atom, axis] += eps
            p_minus[atom, axis] -= eps
            e_plus = float(
                np.asarray(
                    tensornet2_energy(
                        weights, config, z, p_plus, total_charge=1.0
                    ).energy_interaction
                )
            )
            e_minus = float(
                np.asarray(
                    tensornet2_energy(
                        weights, config, z, p_minus, total_charge=1.0
                    ).energy_interaction
                )
            )
            fd_forces[atom, axis] = -(e_plus - e_minus) / (2.0 * eps)

    np.testing.assert_allclose(forces_np, fd_forces, rtol=2e-2, atol=5e-3)

    # Parameter-gradient FD through the charge_predict_0 path verifies dq/dtheta flows cleanly.
    pos_mx = mx.array(pos)
    z_mx = mx.array(z[None, :])
    q_mx = mx.array([1.0], dtype=mx.float32)
    mask_mx = mx.ones((1, len(z)), dtype=mx.bool_)

    def loss_fn(w_param: mx.array) -> mx.array:
        patched = dict(state)
        patched["representation_model.charge_predict_0.q_mlp.layers.4.weight"] = w_param
        w_bundle = TensorNet2Weights.from_state_dict(patched, config)
        e_mol, _ = _forward_interaction_and_charges(
            w_bundle, config, z_mx, pos_mx[None, ...], q_mx, mask_mx, None, 1.0
        )
        return e_mol[0]

    w0 = state["representation_model.charge_predict_0.q_mlp.layers.4.weight"]
    grad_w = np.asarray(mx.grad(loss_fn)(w0))
    p_eps = 2.0e-3
    w0_np = np.asarray(w0)
    idx = (0, 2)
    w_plus = w0_np.copy()
    w_minus = w0_np.copy()
    w_plus[idx] += p_eps
    w_minus[idx] -= p_eps
    fd_grad = (
        float(np.asarray(loss_fn(mx.array(w_plus))))
        - float(np.asarray(loss_fn(mx.array(w_minus))))
    ) / (2.0 * p_eps)
    assert abs(grad_w[idx]) > 1e-4
    np.testing.assert_allclose(grad_w[idx], fd_grad, rtol=2e-2, atol=2e-3)


def test_batch_1_and_batch_32_equivalence():
    config = _make_config(
        embedding_dimension=8, num_layers=1, num_rbf=6, q_dim=2, q_weights=(0.5, 0.5)
    )
    weights = TensorNet2Weights.from_state_dict(_make_state_dict(config, seed=31), config)
    z0, pos0 = _sample_molecule()
    rng = np.random.default_rng(37)

    batch_size = 32
    max_n = 7
    z_batch = np.zeros((batch_size, max_n), dtype=np.int32)
    pos_batch = np.zeros((batch_size, max_n, 3), dtype=np.float32)
    mask_batch = np.zeros((batch_size, max_n), dtype=bool)
    q_batch = np.zeros((batch_size,), dtype=np.float32)

    for b in range(batch_size):
        n_real = 3 + (b % 5)  # 3..7 atoms
        n_copy = min(n_real, len(z0))
        z_batch[b, :n_copy] = z0[:n_copy]
        pos_batch[b, :n_copy] = pos0[:n_copy] + rng.normal(
            scale=0.05, size=(n_copy, 3)
        ).astype(np.float32)
        if n_real > len(z0):
            z_batch[b, len(z0) : n_real] = 1
            pos_batch[b, len(z0) : n_real] = np.array(
                [[2.2, 0.3 * i, -0.4] for i in range(n_real - len(z0))], dtype=np.float32
            )
        mask_batch[b, :n_real] = True
        q_batch[b] = float((b % 5) - 2)

    out_b32, f_b32 = tensornet2_energy_forces(
        weights, config, z_batch, pos_batch, total_charge=q_batch, atom_mask=mask_batch
    )
    assert out_b32.energy_interaction.shape == (batch_size,)
    assert out_b32.energy_ref_f64.shape == (batch_size,)
    assert out_b32.charges.shape == (batch_size, max_n, (config.num_layers + 1) * config.q_dim)
    assert f_b32.shape == (batch_size, max_n, 3)

    # Compare several slices (including batch=1 wrapper) against single-molecule evaluations.
    for idx in (0, 1, 15, 31):
        n_real = int(np.sum(mask_batch[idx]))
        out_1, f_1 = tensornet2_energy_forces(
            weights,
            config,
            z_batch[idx : idx + 1],
            pos_batch[idx : idx + 1],
            total_charge=q_batch[idx : idx + 1],
            atom_mask=mask_batch[idx : idx + 1],
        )
        out_s, f_s = tensornet2_energy_forces(
            weights,
            config,
            z_batch[idx, :n_real],
            pos_batch[idx, :n_real],
            total_charge=float(q_batch[idx]),
        )
        np.testing.assert_allclose(
            float(np.asarray(out_b32.energy_interaction[idx])),
            float(np.asarray(out_1.energy_interaction[0])),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            float(np.asarray(out_b32.energy_interaction[idx])),
            float(np.asarray(out_s.energy_interaction)),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(f_b32[idx, :n_real]), np.asarray(f_s), atol=1e-4
        )
        np.testing.assert_allclose(np.asarray(f_b32[idx, n_real:]), 0.0, atol=1e-7)


def test_gas_phase_vs_reaction_field_coulomb():
    config_rf = _make_config(coulomb_cutoff=12.0, coulomb_epsilon_solvent=78.3)
    weights = TensorNet2Weights.from_state_dict(_make_state_dict(config_rf, seed=41), config_rf)

    # Two ions separated by 15 A (beyond 12 A RF cutoff and 5 A short-range cutoff).
    z = np.array([7, 8], dtype=np.int32)
    pos = np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]], dtype=np.float32)
    out_rf = tensornet2_energy(weights, config_rf, z, pos, total_charge=1.0)
    out_gas = tensornet2_energy(
        weights, config_rf, z, pos, total_charge=1.0, coulomb_cutoff=None
    )

    e_rf = float(np.asarray(out_rf.energy_interaction))
    e_gas = float(np.asarray(out_gas.energy_interaction))
    # Beyond 12 A RF contributes 0, while gas-phase Coulomb is nonzero.
    assert abs(e_gas - e_rf) > 1e-4

    # Verify exact analytical difference matches weighted k_e * q0 * q1 / r.
    q = np.asarray(out_gas.charges)
    q_w = np.asarray(weights.qweights)
    k_e = 27.211386024367243 * 0.5291772105638411
    expected_delta = float(np.sum((q[0] * q[1]) * q_w) / np.sum(q_w) * (k_e / 15.0))
    np.testing.assert_allclose(e_gas - e_rf, expected_delta, rtol=1e-4, atol=1e-5)


def test_validation_and_error_paths():
    config = _make_config(
        supported_elements=DEFAULT_SUPPORTED_ELEMENTS, supported_total_charges=(-1, 0, 1)
    )
    state = _make_state_dict(config, seed=43)
    weights = TensorNet2Weights.from_state_dict(state, config)
    z, pos = _sample_molecule()

    # Reject unsupported elements (Na=11, K=19, Ca=20).
    for bad_z in (11, 19, 20):
        with pytest.raises(ValueError, match="Unsupported atomic numbers"):
            tensornet2_energy(weights, config, np.array([bad_z, 6], dtype=np.int32), pos[:2])

    # Reject unsupported total charge when allowlist is set.
    with pytest.raises(ValueError, match="Unsupported total_charge"):
        tensornet2_energy(weights, config, z, pos, total_charge=2.0)

    # Reject cell != None for both gas-phase and RF configs.
    cell = Cell.orthorhombic((20.0, 20.0, 20.0))
    with pytest.raises(ValueError, match="PBC is not supported"):
        tensornet2_energy(weights, config, z, pos, coulomb_cutoff=None, cell=cell)
    with pytest.raises(ValueError, match="cell != None"):
        tensornet2_energy(weights, config, z, pos, coulomb_cutoff=12.0, cell=cell)

    # Missing key fails loudly.
    missing = dict(state)
    del missing["representation_model.linear.weight"]
    with pytest.raises(KeyError, match="representation_model.linear.weight"):
        TensorNet2Weights.from_state_dict(missing, config)

    # Unexpected key fails loudly.
    extra = dict(state)
    extra["unexpected.extra.weight"] = mx.zeros((1,))
    with pytest.raises(ValueError, match="Unexpected keys"):
        TensorNet2Weights.from_state_dict(extra, config)

    # Repulsion config and repulsion weights fail loudly.
    with pytest.raises(NotImplementedError, match="ZBL repulsion"):
        _make_config(repulsion=True)
    rep_state = dict(state)
    rep_state["representation_model.repulsion.z_pow"] = mx.ones((config.max_z,))
    with pytest.raises(NotImplementedError, match="ZBL repulsion"):
        TensorNet2Weights.from_state_dict(rep_state, config)

    # output_mlp_num_layers >= 1 works cleanly.
    cfg_deep = _make_config(output_mlp_num_layers=2)
    w_deep = TensorNet2Weights.from_state_dict(_make_state_dict(cfg_deep, seed=47), cfg_deep)
    out_deep = tensornet2_energy(w_deep, cfg_deep, z, pos)
    assert np.isfinite(float(np.asarray(out_deep.energy_interaction)))

    # initial_atomref-only and multiple prior tables combine in float64.
    multi = _make_state_dict(config, seed=53)
    t0 = np.zeros((config.max_z, 1), dtype=np.float32)
    t0[6, 0] = -10.5
    t1 = np.zeros((config.max_z,), dtype=np.float32)
    t1[6] = -1.25
    multi["prior_model.0.initial_atomref"] = mx.array(t0)
    multi["prior_model.1.atomref.weight"] = mx.array(t1)
    w_multi = TensorNet2Weights.from_state_dict(multi, config)
    out_multi = tensornet2_energy(w_multi, config, np.array([6, 6], dtype=np.int32), pos[:2])
    np.testing.assert_allclose(out_multi.energy_ref_f64, -23.5, atol=1e-6)


def test_aceff_force_term_and_minimization():
    config = _make_config(
        embedding_dimension=8,
        num_layers=1,
        num_rbf=6,
        q_dim=2,
        q_weights=(0.4, 0.6),
        standardize=True,
        mean=12.0,
        std=1.5,
    )
    state = _make_state_dict(
        config, seed=61, atomref={1: -13.6, 6: -1028.1, 7: -1480.3, 8: -2040.7}
    )
    weights = TensorNet2Weights.from_state_dict(state, config)
    z, pos = _sample_molecule()

    term = AceFFForceTerm(weights, config, z, total_charge=0.0)
    assert term.uses_neighbor_list is False
    assert term.supports_virial is False
    assert term.supports_npt is False
    assert term.name == "aceff"

    cell = Cell.orthorhombic((20.0, 20.0, 20.0))
    with pytest.raises(ValueError, match="PBC is not supported"):
        term.energy_forces(mx.array(pos), cell=cell)

    e_init, _ = term.energy_forces(mx.array(pos))
    total_init = term.total_energy_f64(pos)
    expected_out = tensornet2_energy(weights, config, z, pos, total_charge=0.0)
    np.testing.assert_allclose(total_init, expected_out.total_energy_f64(), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(term.charges(pos)), np.asarray(expected_out.charges), atol=1e-5
    )

    res_lbfgs = minimize_energy(
        pos,
        term,
        cell=None,
        neighbor_manager=None,
        method="l-bfgs",
        max_steps=15,
        force_tolerance=1e-3,
    )
    assert float(np.asarray(res_lbfgs.energy)) <= float(np.asarray(e_init)) + 1e-6

    res_sd = minimize_energy(
        pos,
        term,
        cell=None,
        neighbor_manager=None,
        method="steepest_descent",
        max_steps=10,
        step_size=1e-2,
        force_tolerance=1e-3,
    )
    assert float(np.asarray(res_sd.energy)) <= float(np.asarray(e_init)) + 1e-6


def test_energy_and_forces_trace_without_host_reads():
    src_path = Path(__file__).resolve().parent.parent / "src" / "mlx_atomistic" / "tensornet2.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    item_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "item"
    ]
    assert item_calls == [], f"Found .item() calls at lines {item_calls}"

    term, positions = _compile_case()
    # Tracing fails on any host read. MLX compiles kernels only when a result is
    # evaluated, so this check needs none of the 109 C++ kernels.
    energy, forces = mx.compile(term.energy_forces)(positions)
    assert energy.shape == ()
    assert forces.shape == positions.shape


def _compile_case() -> tuple[AceFFForceTerm, mx.array]:
    config = _make_config(
        embedding_dimension=8, num_layers=1, num_rbf=6, q_dim=2, q_weights=(0.5, 0.5)
    )
    weights = TensorNet2Weights.from_state_dict(_make_state_dict(config, seed=71), config)
    atomic_numbers, positions = _sample_molecule()
    term = AceFFForceTerm(weights, config, atomic_numbers, total_charge=1.0)
    return term, mx.array(positions)


def test_compiled_energy_and_forces_match_eager_evaluation():
    term, positions = _compile_case()
    # The expected values come from the functional interface with an explicit charge, so
    # the test also fails when the term does not pass its net charge to the model.
    expected, expected_forces = tensornet2_energy_forces(
        term.weights, term.config, term._z_mx[0], positions, total_charge=1.0
    )

    @mx.compile
    def evaluate(coordinates: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        return *term.energy_forces(coordinates), term.charges(coordinates)

    energy, forces, charges = evaluate(positions)
    np.testing.assert_allclose(
        np.asarray(energy), np.asarray(expected.energy_interaction), atol=1e-5
    )
    np.testing.assert_allclose(np.asarray(forces), np.asarray(expected_forces), atol=1e-5)
    np.testing.assert_allclose(np.asarray(charges), np.asarray(expected.charges), atol=1e-5)


def test_aceff_v2_checkpoint_schema_compatibility():
    raw_config = {
        "raw_model": "tensornetv2_alt",
        "model": "tensornet2",
        "embedding_dimension": 128,
        "num_layers": 2,
        "num_rbf": 32,
        "rbf_type": "expnorm",
        "trainable_rbf": False,
        "activation": "silu",
        "cutoff_lower": 0.0,
        "cutoff_upper": 5.0,
        "max_z": 128,
        "equivariance_invariance_group": "O(3)",
        "q_dim": 16,
        "output_model": "ScalarPlusWeightedCoulomb",
        "output_mlp_num_layers": 1,
        "reduce_op": "add",
        "q_weights": [0.1, 0.2, 1.0],
        "coulomb_cutoff": None,
        "coulomb_epsilon_solvent": None,
        "standardize": False,
        "mean": 0.0,
        "std": 1.0,
        "remove_ref_energy": True,
        "repulsion": False,
        "prior_model": ["Atomref", {"Atomref": {"enable": False}}],
        "prior_args": [
            {"enable": False, "max_z": 100, "trainable": False},
            {"enable": False, "max_z": 100, "trainable": False},
        ],
    }
    config = TensorNet2Config.from_mapping(raw_config)
    assert config.reduce_op == "sum"
    assert config.coulomb_cutoff is None
    assert config.coulomb_epsilon_solvent == 78.3
    assert config.output_mlp_num_layers == 1
    assert config.remove_ref_energy is True

    state = _make_state_dict(config, seed=79, scale=0.05)
    state["mean"] = mx.array(0.0, dtype=mx.float32)
    state["std"] = mx.array(1.0, dtype=mx.float32)
    state["representation_model.distance.box"] = mx.zeros((3, 3), dtype=mx.float32)
    for idx in (0, 1):
        table = np.zeros((100, 1), dtype=np.float32)
        table[6, 0] = -10.0 * (idx + 1)
        state[f"prior_model.{idx}.initial_atomref"] = mx.array(table)
        state[f"prior_model.{idx}.atomref.weight"] = mx.array(table)
    assert len(state) == 86

    weights = TensorNet2Weights.from_state_dict(state, config)
    z, pos = _sample_molecule()
    out = tensornet2_energy(weights, config, z, pos, total_charge=0.0)
    assert np.isfinite(float(np.asarray(out.energy_interaction)))
    assert float(out.energy_ref_f64) == 0.0
    assert out.charges.shape == (len(z), 48)
