"""Standalone pure-NumPy float64 reference oracles for AceFF-2.0 and AceFF-2-RESP-1.

Mirrors ``Acellera/tensornet@v2.0.0`` equations exactly without importing MLX
or PyTorch. Used to verify loader normalization, TensorNet2 forward parity,
central finite-difference forces (including dq/dR), charge equilibration,
symmetries, and prior/mean/std ordering.

The AceFF-2-RESP-1 oracle at the end of this file follows ``torchmd/torchmd-net@9b61971``
(branch ``resp_model``). It was written from the source text, before the MLX model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Exact unit conversion constants kept strictly separate.
EV_TO_KJ_MOL_OPENMM_UNIT = 96.48533212331002
OPENMM_ML_ADAPTER_EV_TO_KJ_MOL = 96.4916

# Exact Coulomb factor from Acellera/tensornet@v2.0.0 output_modules.py.
_HARTREE_EV = 27.211386024367243
_BOHR_ANGSTROM = 0.5291772105638411
COULOMB_HALF_FACTOR_EV_ANGSTROM = 0.5 * _HARTREE_EV * _BOHR_ANGSTROM
_EXP_CUTOFF_NORM = 0.36787944117144233  # exp(-1)


def _as_f64(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def _scalar_or_none(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _activate(x: np.ndarray, activation: str) -> np.ndarray:
    act = activation.lower()
    if act in ("silu", "swish"):
        return x * _sigmoid(x)
    if act == "tanh":
        return np.tanh(x)
    if act == "sigmoid":
        return _sigmoid(x)
    if act == "mish":
        # softplus(x) = log(1 + exp(x)), numerically stable
        softplus = np.where(x > 20.0, x, np.log1p(np.exp(np.where(x > 20.0, 0.0, x))))
        return x * np.tanh(softplus)
    raise ValueError(f"Unsupported activation: {activation!r}")


def _linear(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply PyTorch-layout Linear(out, in) along the last axis."""

    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def _layer_norm(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def _cosine_cutoff(distances: np.ndarray, cutoff_lower: float, cutoff_upper: float) -> np.ndarray:
    if cutoff_lower > 0.0:
        arg = math.pi * (2.0 * (distances - cutoff_lower) / (cutoff_upper - cutoff_lower) + 1.0)
        vals = 0.5 * (np.cos(arg) + 1.0)
        mask = (distances < cutoff_upper) & (distances > cutoff_lower)
        return np.where(mask, vals, 0.0)
    vals = 0.5 * (np.cos(distances * math.pi / cutoff_upper) + 1.0)
    return np.where(distances < cutoff_upper, vals, 0.0)


def _exp_normal_smearing(
    distances: np.ndarray,
    cutoff_lower: float,
    cutoff_upper: float,
    means: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    alpha = 5.0 / (cutoff_upper - cutoff_lower)
    d = distances[..., None]
    env = _cosine_cutoff(d, 0.0, cutoff_upper)
    return env * np.exp(-betas * (np.exp(alpha * (-d + cutoff_lower)) - means) ** 2)


def _gaussian_smearing(
    distances: np.ndarray,
    offset: np.ndarray,
    coeff: np.ndarray,
) -> np.ndarray:
    d = distances[..., None] - offset
    return np.exp(coeff * (d**2))


def _exp_cutoff(distances: np.ndarray, rc: float) -> np.ndarray:
    ratio = np.clip(distances / rc, 0.0, 1.0 - 1e-6)
    return np.exp(-1.0 / (1.0 - ratio**2)) / _EXP_CUTOFF_NORM


def _scalar_to_tensor(scalar: np.ndarray) -> np.ndarray:
    eye = np.eye(3, dtype=np.float64)[None, :, :, None]
    return scalar[:, None, None, :] * eye


def _decompose_tensor(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    skew = 0.5 * (tensor - np.swapaxes(tensor, 1, 2))
    sym = tensor - skew
    scalar = np.mean(np.diagonal(tensor, axis1=1, axis2=2), axis=-1)
    sym = sym - _scalar_to_tensor(scalar)
    return scalar, skew, sym


def _compose_tensor(scalar: np.ndarray, skew: np.ndarray, sym: np.ndarray) -> np.ndarray:
    return _scalar_to_tensor(scalar) + skew + sym


def _tensor_norm(tensor: np.ndarray) -> np.ndarray:
    return np.sum(tensor**2, axis=(1, 2))


def _vector_to_skewtensor(vector: np.ndarray) -> np.ndarray:
    n_atoms, _, hidden = vector.shape
    zero = np.zeros((n_atoms, hidden), dtype=np.float64)
    rows = np.stack(
        (
            zero,
            -vector[:, 2, :],
            vector[:, 1, :],
            vector[:, 2, :],
            zero,
            -vector[:, 0, :],
            -vector[:, 1, :],
            vector[:, 0, :],
            zero,
        ),
        axis=1,
    )
    return rows.reshape(n_atoms, 3, 3, hidden)


def _skewtensor_to_vector(tensor: np.ndarray) -> np.ndarray:
    flat = tensor.reshape(tensor.shape[0], 9, tensor.shape[3])
    return 0.5 * np.stack(
        (
            flat[:, 7, :] - flat[:, 5, :],
            flat[:, 2, :] - flat[:, 6, :],
            flat[:, 3, :] - flat[:, 1, :],
        ),
        axis=1,
    )


def _outer_to_symtensor(tensor: np.ndarray) -> np.ndarray:
    sym = 0.5 * (tensor + np.swapaxes(tensor, 1, 2))
    scalar = np.mean(np.diagonal(tensor, axis1=1, axis2=2), axis=-1)
    return sym - _scalar_to_tensor(scalar)


def _tensor_matmul_so3(Y: np.ndarray, msg: np.ndarray) -> np.ndarray:
    Y_p = np.transpose(Y, (0, 3, 1, 2))
    M_p = np.transpose(msg, (0, 3, 1, 2))
    return np.transpose(Y_p @ M_p, (0, 2, 3, 1))


def _tensor_matmul_o3(Y: np.ndarray, msg: np.ndarray) -> np.ndarray:
    return _tensor_matmul_so3(msg, Y) + _tensor_matmul_so3(Y, msg)


def _mlp(
    x: np.ndarray,
    state_dict: dict[str, np.ndarray],
    prefix: str,
    num_hidden_layers: int,
    activation: str,
) -> np.ndarray:
    h = x
    n_linear = num_hidden_layers + 2
    for idx in range(n_linear):
        layer_idx = 2 * idx
        w = _as_f64(state_dict[f"{prefix}.layers.{layer_idx}.weight"])
        b = _as_f64(state_dict[f"{prefix}.layers.{layer_idx}.bias"])
        h = _linear(h, w, b)
        if idx < n_linear - 1:
            h = _activate(h, activation)
    return h


def _mol_sum(x: np.ndarray, batch: np.ndarray, num_systems: int) -> np.ndarray:
    out = np.zeros((num_systems,) + x.shape[1:], dtype=np.float64)
    np.add.at(out, batch, x)
    return out


def _build_short_range_edges(
    pos: np.ndarray,
    batch: np.ndarray,
    cutoff_lower: float,
    cutoff_upper: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build directed edges matching OptimizedDistance(loop=True, include_transpose=True).

    Matches ``neighbors_brute.py``: for each directed edge ``(dst=i, src=j)``,
    ``edge_vec = pos[i] - pos[j]``. Self-loops ``(i, i)`` are included with
    zero distance and zero normalized vector.
    """

    n_atoms = pos.shape[0]
    src_list: list[int] = []
    dst_list: list[int] = []
    for i in range(n_atoms):
        for j in range(n_atoms):
            if batch[i] != batch[j]:
                continue
            diff = pos[i] - pos[j]
            dist = float(np.linalg.norm(diff))
            if i == j:
                if cutoff_lower <= 0.0:
                    dst_list.append(i)
                    src_list.append(j)
            elif cutoff_lower <= dist < cutoff_upper:
                dst_list.append(i)
                src_list.append(j)

    dst = np.asarray(dst_list, dtype=np.int64)
    src = np.asarray(src_list, dtype=np.int64)
    edge_vec = pos[dst] - pos[src]
    edge_weight = np.linalg.norm(edge_vec, axis=-1)
    safe_w = np.where(dst == src, 1.0, edge_weight)
    edge_vec_norm = edge_vec / safe_w[:, None]
    return dst, src, edge_weight, edge_vec_norm


def _charge_predict(
    X: np.ndarray,
    batch: np.ndarray,
    Q_atom: np.ndarray,
    num_systems: int,
    state_dict: dict[str, np.ndarray],
    prefix: str,
    q_dim: int,
    activation: str,
) -> np.ndarray:
    scalar_part, skew_part, sym_part = _decompose_tensor(X)
    feats = np.concatenate([scalar_part, _tensor_norm(skew_part), _tensor_norm(sym_part)], axis=-1)
    normed = _layer_norm(
        feats,
        _as_f64(state_dict[f"{prefix}.q_norm.weight"]),
        _as_f64(state_dict[f"{prefix}.q_norm.bias"]),
    )
    cf = _mlp(normed, state_dict, f"{prefix}.q_mlp", num_hidden_layers=1, activation=activation)
    old_q = cf[:, :q_dim]
    f = cf[:, q_dim:]
    f_u = f**2
    F_u = _mol_sum(f_u, batch, num_systems) + 1.0e-6
    Q_u = _mol_sum(old_q, batch, num_systems)
    dQ = Q_atom[:, None] - Q_u[batch]
    return old_q + (f_u / F_u[batch]) * dQ


def _resolve_qweights(config: dict[str, Any], state_dict: dict[str, np.ndarray]) -> np.ndarray:
    if "output_model.qweights" in state_dict:
        return _as_f64(state_dict["output_model.qweights"]).reshape(-1)
    num_layers = int(config["num_layers"])
    q_dim = int(config["q_dim"])
    raw = config["q_weights"]
    if len(raw) != num_layers + 1:
        raise ValueError(f"Expected {num_layers + 1} q_weights entries, got {len(raw)}")
    blocks = []
    for entry in raw:
        arr = np.asarray(entry, dtype=np.float64)
        if arr.ndim == 0:
            blocks.append(np.full((q_dim,), float(arr), dtype=np.float64))
        elif arr.shape == (q_dim,):
            blocks.append(arr)
        else:
            raise ValueError(f"Invalid q_weights entry shape {arr.shape} for q_dim={q_dim}")
    return np.concatenate(blocks, axis=0)


def _coulomb_per_atom(
    charges: np.ndarray,
    pos: np.ndarray,
    batch: np.ndarray,
    qweights: np.ndarray,
    coulomb_cutoff: float | None,
    epsilon_solvent: float,
    damping_cutoff: float,
) -> np.ndarray:
    n_atoms = pos.shape[0]
    i_idx, j_idx = np.triu_indices(n_atoms, k=1)
    same_mol = batch[i_idx] == batch[j_idx]
    i_idx = i_idx[same_mol]
    j_idx = j_idx[same_mol]

    e_i = np.zeros((n_atoms,), dtype=np.float64)
    if i_idx.size == 0:
        return e_i

    d_ij = np.linalg.norm(pos[i_idx] - pos[j_idx], axis=-1)
    if coulomb_cutoff is not None:
        keep = d_ij < float(coulomb_cutoff)
        i_idx = i_idx[keep]
        j_idx = j_idx[keep]
        d_ij = d_ij[keep]
        if i_idx.size == 0:
            return e_i

    q_ij = charges[i_idx] * charges[j_idx]
    fc = 1.0 - _exp_cutoff(d_ij, damping_cutoff)

    if coulomb_cutoff is None:
        radial = 1.0 / d_ij
    else:
        rc = float(coulomb_cutoff)
        eps = float(epsilon_solvent)
        k_rf = (1.0 / (rc**3)) * (eps - 1.0) / (2.0 * eps + 1.0)
        c_rf = (1.0 / rc) * (3.0 * eps) / (2.0 * eps + 1.0)
        radial = (1.0 / d_ij) + k_rf * (d_ij**2) - c_rf

    e_ij = COULOMB_HALF_FACTOR_EV_ANGSTROM * fc[:, None] * q_ij * radial[:, None]
    e_ij_scalar = np.sum(e_ij * qweights[None, :], axis=-1) / np.sum(qweights)
    np.add.at(e_i, i_idx, e_ij_scalar)
    np.add.at(e_i, j_idx, e_ij_scalar)
    return e_i


def make_synthetic_tensornet2_fixture(
    *,
    seed: int = 0,
    hidden_channels: int = 8,
    num_layers: int = 2,
    num_rbf: int = 8,
    q_dim: int = 4,
    max_z: int = 60,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
    activation: str = "silu",
    equivariance_invariance_group: str = "O(3)",
    output_mlp_num_layers: int = 0,
    q_weights: list[float] | None = None,
    coulomb_cutoff: float | None = None,
    coulomb_epsilon_solvent: float = 78.3,
    coulomb_damping_cutoff: float = 4.6,
    standardize: bool = True,
    mean: float | None = -12.5,
    std: float | None = 1.75,
    remove_ref_energy: bool = False,
    with_atomref: bool = True,
    scale: float | None = 0.2,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build deterministic small TensorNet2 config + normalized v2 state_dict.

    ``scale=None`` divides each weight matrix by the square root of its input width. The
    signal then keeps its size from layer to layer, so an error in a layer update reaches
    the energy. With the default scale the updates are close to the parity limits.
    """

    rng = np.random.default_rng(seed)
    H = hidden_channels
    R = num_rbf
    L = num_layers
    if q_weights is None:
        q_weights = [0.25 + 0.5 * i for i in range(L + 1)]

    def randn(*shape: int, s: float | None = scale) -> np.ndarray:
        if s is None:
            s = 1.0 / math.sqrt(shape[-1])
        return rng.normal(0.0, s, size=shape).astype(np.float64)

    def add_mlp(
        sd: dict[str, np.ndarray],
        prefix: str,
        in_c: int,
        hid_c: int,
        out_c: int,
        n_hid: int,
    ) -> None:
        dims = [in_c] + [hid_c] * (n_hid + 1) + [out_c]
        for idx in range(len(dims) - 1):
            sd[f"{prefix}.layers.{2 * idx}.weight"] = randn(dims[idx + 1], dims[idx])
            sd[f"{prefix}.layers.{2 * idx}.bias"] = randn(dims[idx + 1], s=0.05)

    def add_charge_head(sd: dict[str, np.ndarray], prefix: str) -> None:
        sd[f"{prefix}.q_norm.weight"] = 1.0 + randn(3 * H, s=0.05)
        sd[f"{prefix}.q_norm.bias"] = randn(3 * H, s=0.02)
        add_mlp(sd, f"{prefix}.q_mlp", 3 * H, H, 2 * q_dim, n_hid=1)

    start_value = math.exp(-cutoff_upper + cutoff_lower)
    means = np.linspace(start_value, 1.0, R, dtype=np.float64)
    betas = np.full((R,), (2.0 / R * (1.0 - start_value)) ** -2, dtype=np.float64)

    sd: dict[str, np.ndarray] = {
        "representation_model.distance_expansion.means": means,
        "representation_model.distance_expansion.betas": betas,
        "representation_model.tensor_embedding.emb.weight": randn(max_z, H, s=0.3),
        "representation_model.tensor_embedding.emb2.weight": randn(H, 2 * H),
        "representation_model.tensor_embedding.emb2.bias": randn(H, s=0.05),
        "representation_model.tensor_embedding.distance_proj1.weight": randn(H, R),
        "representation_model.tensor_embedding.distance_proj1.bias": randn(H, s=0.05),
        "representation_model.tensor_embedding.distance_proj2.weight": randn(H, R),
        "representation_model.tensor_embedding.distance_proj2.bias": randn(H, s=0.05),
        "representation_model.tensor_embedding.distance_proj3.weight": randn(H, R),
        "representation_model.tensor_embedding.distance_proj3.bias": randn(H, s=0.05),
        "representation_model.tensor_embedding.init_norm.weight": 1.0 + randn(H, s=0.05),
        "representation_model.tensor_embedding.init_norm.bias": randn(H, s=0.02),
        "representation_model.tensor_embedding.linears_scalar.0.weight": randn(2 * H, H),
        "representation_model.tensor_embedding.linears_scalar.0.bias": randn(2 * H, s=0.05),
        "representation_model.tensor_embedding.linears_scalar.1.weight": randn(3 * H, 2 * H),
        "representation_model.tensor_embedding.linears_scalar.1.bias": randn(3 * H, s=0.05),
        "representation_model.tensor_embedding.linears_tensor.0.weight": randn(H, H),
        "representation_model.tensor_embedding.linears_tensor.1.weight": randn(H, H),
        "representation_model.tensor_embedding.linears_tensor.2.weight": randn(H, H),
        "representation_model.out_norm.weight": 1.0 + randn(3 * H, s=0.05),
        "representation_model.out_norm.bias": randn(3 * H, s=0.02),
        "representation_model.linear.weight": randn(H, 3 * H),
        "representation_model.linear.bias": randn(H, s=0.05),
    }
    add_charge_head(sd, "representation_model.charge_predict_0")

    for l_idx in range(L):
        lp = f"representation_model.layers.{l_idx}"
        sd[f"{lp}.linears_scalar.0.weight"] = randn(H, R + 2 * q_dim)
        sd[f"{lp}.linears_scalar.0.bias"] = randn(H, s=0.05)
        sd[f"{lp}.linears_scalar.1.weight"] = randn(2 * H, H)
        sd[f"{lp}.linears_scalar.1.bias"] = randn(2 * H, s=0.05)
        sd[f"{lp}.linears_scalar.2.weight"] = randn(3 * H, 2 * H)
        sd[f"{lp}.linears_scalar.2.bias"] = randn(3 * H, s=0.05)
        for t_idx in range(6):
            sd[f"{lp}.linears_tensor.{t_idx}.weight"] = randn(H, H)
        add_charge_head(sd, f"representation_model.charge_predicts.{l_idx}")

    add_mlp(
        sd,
        "output_model.output_network",
        H,
        max(1, H // 2),
        1,
        n_hid=output_mlp_num_layers,
    )
    qweights = np.concatenate(
        [np.full((q_dim,), float(w), dtype=np.float64) for w in q_weights],
        axis=0,
    )
    sd["output_model.qweights"] = qweights

    if with_atomref:
        atomref = rng.uniform(-50.0, -1.0, size=(max_z, 1)).astype(np.float64)
        atomref[0, 0] = 0.0
        sd["prior_model.0.atomref.weight"] = atomref

    if standardize and mean is not None:
        sd["mean"] = np.array([mean], dtype=np.float64)
    if standardize and std is not None:
        sd["std"] = np.array([std], dtype=np.float64)

    config: dict[str, Any] = {
        "embedding_dimension": H,
        "num_layers": L,
        "num_rbf": R,
        "rbf_type": "expnorm",
        "trainable_rbf": False,
        "activation": activation,
        "cutoff_lower": cutoff_lower,
        "cutoff_upper": cutoff_upper,
        "max_z": max_z,
        "equivariance_invariance_group": equivariance_invariance_group,
        "q_dim": q_dim,
        "output_model": "ScalarPlusWeightedCoulomb",
        "output_mlp_num_layers": output_mlp_num_layers,
        "q_weights": list(q_weights),
        "coulomb_cutoff": coulomb_cutoff,
        "coulomb_epsilon_solvent": coulomb_epsilon_solvent,
        "coulomb_damping_cutoff": coulomb_damping_cutoff,
        "standardize": standardize,
        "mean": mean if standardize else None,
        "std": std if standardize else None,
        "remove_ref_energy": remove_ref_energy,
    }
    return config, sd


def tensornet2_numpy_forward(
    config: dict[str, Any],
    state_dict: dict[str, np.ndarray],
    z: np.ndarray,
    pos: np.ndarray,
    *,
    batch: np.ndarray | None = None,
    q: np.ndarray | None = None,
    coulomb_cutoff: float | None = ...,  # type: ignore[assignment]
    coulomb_epsilon_solvent: float | None = None,
    remove_ref_energy: bool | None = None,
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Run exact float64 TensorNet2 forward pass returning per-molecule energies in eV."""

    z_arr = np.asarray(z, dtype=np.int64).reshape(-1)
    pos_arr = np.asarray(pos, dtype=np.float64)
    n_atoms = z_arr.shape[0]
    if pos_arr.shape != (n_atoms, 3):
        raise ValueError(f"Expected positions shape {(n_atoms, 3)}, got {pos_arr.shape}")

    batch_arr = (
        np.zeros((n_atoms,), dtype=np.int64)
        if batch is None
        else np.asarray(batch, dtype=np.int64).reshape(-1)
    )
    if batch_arr.shape != (n_atoms,):
        raise ValueError(f"Expected batch shape {(n_atoms,)}, got {batch_arr.shape}")
    num_systems = int(batch_arr.max()) + 1 if n_atoms > 0 else 0

    if q is None:
        q_mol = np.zeros((num_systems,), dtype=np.float64)
    else:
        q_mol = np.asarray(q, dtype=np.float64).reshape(-1)
        if q_mol.shape != (num_systems,):
            raise ValueError(f"Expected q shape {(num_systems,)}, got {q_mol.shape}")
    Q_atom = q_mol[batch_arr]

    H = int(config["embedding_dimension"])
    L = int(config["num_layers"])
    q_dim = int(config["q_dim"])
    activation = str(config.get("activation", "silu"))
    cutoff_lower = float(config.get("cutoff_lower", 0.0))
    cutoff_upper = float(config.get("cutoff_upper", 5.0))
    rbf_type = str(config.get("rbf_type", "expnorm"))
    group = str(config.get("equivariance_invariance_group", "O(3)"))
    out_mlp_layers = int(config.get("output_mlp_num_layers", 0))
    damping_cutoff = float(config.get("coulomb_damping_cutoff", 4.6))
    eff_coulomb_cutoff = (
        config.get("coulomb_cutoff") if coulomb_cutoff is ... else coulomb_cutoff
    )
    raw_eps = config.get("coulomb_epsilon_solvent")
    eff_epsilon = (
        (78.3 if raw_eps is None else float(raw_eps))
        if coulomb_epsilon_solvent is None
        else float(coulomb_epsilon_solvent)
    )
    eff_remove_ref = (
        bool(config.get("remove_ref_energy", False))
        if remove_ref_energy is None
        else bool(remove_ref_energy)
    )

    dst, src, edge_weight, edge_vec_norm = _build_short_range_edges(
        pos_arr, batch_arr, cutoff_lower, cutoff_upper
    )

    if rbf_type == "expnorm":
        edge_attr = _exp_normal_smearing(
            edge_weight,
            cutoff_lower,
            cutoff_upper,
            _as_f64(state_dict["representation_model.distance_expansion.means"]),
            _as_f64(state_dict["representation_model.distance_expansion.betas"]),
        )
    elif rbf_type == "gauss":
        edge_attr = _gaussian_smearing(
            edge_weight,
            _as_f64(state_dict["representation_model.distance_expansion.offset"]),
            _as_f64(state_dict["representation_model.distance_expansion.coeff"]),
        )
    else:
        raise ValueError(f"Unsupported rbf_type: {rbf_type!r}")

    # TensorEmbedding
    ep = "representation_model.tensor_embedding"
    emb = _as_f64(state_dict[f"{ep}.emb.weight"])[z_arr]
    Zij = _linear(
        np.concatenate([emb[dst], emb[src]], axis=-1),
        _as_f64(state_dict[f"{ep}.emb2.weight"]),
        _as_f64(state_dict[f"{ep}.emb2.bias"]),
    )
    dp1 = _linear(
        edge_attr,
        _as_f64(state_dict[f"{ep}.distance_proj1.weight"]),
        _as_f64(state_dict[f"{ep}.distance_proj1.bias"]),
    )
    dp2 = _linear(
        edge_attr,
        _as_f64(state_dict[f"{ep}.distance_proj2.weight"]),
        _as_f64(state_dict[f"{ep}.distance_proj2.bias"]),
    )
    dp3 = _linear(
        edge_attr,
        _as_f64(state_dict[f"{ep}.distance_proj3.weight"]),
        _as_f64(state_dict[f"{ep}.distance_proj3.bias"]),
    )
    C_emb = _cosine_cutoff(edge_weight, cutoff_lower, cutoff_upper)[:, None] * Zij
    eap = C_emb[:, None, :] * np.stack([dp1, dp2, dp3], axis=1)

    I_e = np.zeros((n_atoms, H), dtype=np.float64)
    A_vec = np.zeros((n_atoms, 3, H), dtype=np.float64)
    S_raw = np.zeros((n_atoms, 3, 3, H), dtype=np.float64)
    np.add.at(I_e, dst, eap[:, 0, :])
    np.add.at(A_vec, dst, eap[:, 1, None, :] * edge_vec_norm[:, :, None])
    outer = edge_vec_norm[:, :, None] * edge_vec_norm[:, None, :]
    np.add.at(S_raw, dst, eap[:, 2, None, None, :] * outer[:, :, :, None])
    A_e = _vector_to_skewtensor(A_vec)
    S_e = _outer_to_symtensor(S_raw)

    X = _compose_tensor(I_e, A_e, S_e)
    norm = _layer_norm(
        _tensor_norm(X),
        _as_f64(state_dict[f"{ep}.init_norm.weight"]),
        _as_f64(state_dict[f"{ep}.init_norm.bias"]),
    )
    for idx in range(2):
        norm = _activate(
            _linear(
                norm,
                _as_f64(state_dict[f"{ep}.linears_scalar.{idx}.weight"]),
                _as_f64(state_dict[f"{ep}.linears_scalar.{idx}.bias"]),
            ),
            activation,
        )
    norm = norm.reshape(n_atoms, 3, H)
    I_e = _linear(I_e, _as_f64(state_dict[f"{ep}.linears_tensor.0.weight"])) * norm[:, 0, :]
    A_e = (
        _linear(A_e, _as_f64(state_dict[f"{ep}.linears_tensor.1.weight"]))
        * norm[:, 1, None, None, :]
    )
    S_e = (
        _linear(S_e, _as_f64(state_dict[f"{ep}.linears_tensor.2.weight"]))
        * norm[:, 2, None, None, :]
    )
    X = _compose_tensor(I_e, A_e, S_e)

    # Initial charge equilibration
    charges_0 = _charge_predict(
        X, batch_arr, Q_atom, num_systems, state_dict,
        "representation_model.charge_predict_0", q_dim, activation,
    )
    charge_list = [charges_0]
    old_charges = charges_0

    # Interaction layers
    C_int = _cosine_cutoff(edge_weight, cutoff_lower, cutoff_upper)
    for l_idx in range(L):
        lp = f"representation_model.layers.{l_idx}"
        xe = np.concatenate([edge_attr, old_charges[dst], old_charges[src]], axis=-1)
        for s_idx in range(3):
            xe = _activate(
                _linear(
                    xe,
                    _as_f64(state_dict[f"{lp}.linears_scalar.{s_idx}.weight"]),
                    _as_f64(state_dict[f"{lp}.linears_scalar.{s_idx}.bias"]),
                ),
                activation,
            )
        xe = (xe * C_int[:, None]).reshape(edge_weight.shape[0], 3, H)

        X_n = X / (_tensor_norm(X) + 1.0)[:, None, None, :]
        I_l, A_l, S_l = _decompose_tensor(X_n)
        I_l = _linear(I_l, _as_f64(state_dict[f"{lp}.linears_tensor.0.weight"]))
        A_l = _linear(A_l, _as_f64(state_dict[f"{lp}.linears_tensor.1.weight"]))
        S_l = _linear(S_l, _as_f64(state_dict[f"{lp}.linears_tensor.2.weight"]))
        Y = _compose_tensor(I_l, A_l, S_l)

        Im = np.zeros((n_atoms, H), dtype=np.float64)
        Am_vec = np.zeros((n_atoms, 3, H), dtype=np.float64)
        Sm = np.zeros((n_atoms, 3, 3, H), dtype=np.float64)
        A_vec_l = _skewtensor_to_vector(A_l)
        np.add.at(Im, dst, xe[:, 0, :] * I_l[src])
        np.add.at(Am_vec, dst, xe[:, 1, None, :] * A_vec_l[src])
        np.add.at(Sm, dst, xe[:, 2, None, None, :] * S_l[src])
        msg = _compose_tensor(Im, _vector_to_skewtensor(Am_vec), Sm)

        if group == "O(3)":
            C_mat = _tensor_matmul_o3(Y, msg)
        elif group == "SO(3)":
            C_mat = 2.0 * _tensor_matmul_so3(Y, msg)
        else:
            raise ValueError(f"Unsupported equivariance_invariance_group: {group!r}")

        I_c, A_c, S_c = _decompose_tensor(C_mat)
        np1 = _tensor_norm(C_mat) + 1.0
        I_c = I_c / np1
        A_c = A_c / np1[:, None, None, :]
        S_c = S_c / np1[:, None, None, :]

        I_c = _linear(I_c, _as_f64(state_dict[f"{lp}.linears_tensor.3.weight"]))
        A_c = _linear(A_c, _as_f64(state_dict[f"{lp}.linears_tensor.4.weight"]))
        S_c = _linear(S_c, _as_f64(state_dict[f"{lp}.linears_tensor.5.weight"]))
        dX = _compose_tensor(I_c, A_c, S_c)
        # Upstream overwrites X = X / (tensor_norm(X) + 1) before the residual update.
        X = X_n + dX + _tensor_matmul_so3(dX, dX)

        new_charges = _charge_predict(
            X, batch_arr, Q_atom, num_systems, state_dict,
            f"representation_model.charge_predicts.{l_idx}", q_dim, activation,
        )
        charge_list.append(new_charges)
        old_charges = new_charges

    charges = np.concatenate(charge_list, axis=-1)

    # Readout: note 3 * I**2 matches tensornet2.py:405
    I_f, A_f, S_f = _decompose_tensor(X)
    feats = np.concatenate([3.0 * (I_f**2), _tensor_norm(A_f), _tensor_norm(S_f)], axis=-1)
    feats = _layer_norm(
        feats,
        _as_f64(state_dict["representation_model.out_norm.weight"]),
        _as_f64(state_dict["representation_model.out_norm.bias"]),
    )
    feats = _activate(
        _linear(
            feats,
            _as_f64(state_dict["representation_model.linear.weight"]),
            _as_f64(state_dict["representation_model.linear.bias"]),
        ),
        activation,
    )

    # Output network (per-atom scalar)
    x_atom = _mlp(
        feats,
        state_dict,
        "output_model.output_network",
        num_hidden_layers=out_mlp_layers,
        activation=activation,
    ).reshape(n_atoms)

    # Weighted damped Coulomb term
    output_model_name = str(config.get("output_model", "ScalarPlusWeightedCoulomb"))
    e_coul = np.zeros((n_atoms,), dtype=np.float64)
    if output_model_name == "ScalarPlusWeightedCoulomb":
        qweights = _resolve_qweights(config, state_dict)
        e_coul = _coulomb_per_atom(
            charges,
            pos_arr,
            batch_arr,
            qweights,
            coulomb_cutoff=None if eff_coulomb_cutoff is None else float(eff_coulomb_cutoff),
            epsilon_solvent=eff_epsilon,
            damping_cutoff=damping_cutoff,
        )
        x_atom = x_atom + e_coul

    # Exact model.py:558-575 order: std -> prior -> reduce -> +mean (once per molecule)
    standardize = bool(config.get("standardize", True))
    std_val = _scalar_or_none(state_dict.get("std", config.get("std") if standardize else None))
    mean_val = _scalar_or_none(state_dict.get("mean", config.get("mean") if standardize else None))

    if std_val is not None:
        x_atom = x_atom * std_val

    atomref_applied = np.zeros((n_atoms,), dtype=np.float64)
    if not eff_remove_ref:
        atomref_key = (
            "prior_model.0.atomref.weight"
            if "prior_model.0.atomref.weight" in state_dict
            else "prior_model.0.initial_atomref"
            if "prior_model.0.initial_atomref" in state_dict
            else None
        )
        if atomref_key is not None:
            atomref_table = _as_f64(state_dict[atomref_key]).reshape(-1)
            atomref_applied = atomref_table[z_arr]
            x_atom = x_atom + atomref_applied

    y_mol = _mol_sum(x_atom, batch_arr, num_systems)
    if mean_val is not None:
        y_mol = y_mol + mean_val

    if return_details:
        return y_mol, {
            "charges": charges,
            "charge_list": charge_list,
            "coulomb_per_atom": e_coul,
            "atomref_per_atom": atomref_applied,
        }
    return y_mol


def tensornet2_numpy_forces_fd(
    config: dict[str, Any],
    state_dict: dict[str, np.ndarray],
    z: np.ndarray,
    pos: np.ndarray,
    *,
    batch: np.ndarray | None = None,
    q: np.ndarray | None = None,
    eps: float = 1e-6,
    coulomb_cutoff: float | None = ...,  # type: ignore[assignment]
    coulomb_epsilon_solvent: float | None = None,
    remove_ref_energy: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-molecule energies and central finite-difference forces ``-dE/dR``."""

    pos_arr = np.asarray(pos, dtype=np.float64)
    energies = tensornet2_numpy_forward(
        config,
        state_dict,
        z,
        pos_arr,
        batch=batch,
        q=q,
        coulomb_cutoff=coulomb_cutoff,
        coulomb_epsilon_solvent=coulomb_epsilon_solvent,
        remove_ref_energy=remove_ref_energy,
    )
    forces = np.zeros_like(pos_arr)
    for i in range(pos_arr.shape[0]):
        for d in range(3):
            p_plus = pos_arr.copy()
            p_minus = pos_arr.copy()
            p_plus[i, d] += eps
            p_minus[i, d] -= eps
            e_plus = tensornet2_numpy_forward(
                config,
                state_dict,
                z,
                p_plus,
                batch=batch,
                q=q,
                coulomb_cutoff=coulomb_cutoff,
                coulomb_epsilon_solvent=coulomb_epsilon_solvent,
                remove_ref_energy=remove_ref_energy,
            )
            e_minus = tensornet2_numpy_forward(
                config,
                state_dict,
                z,
                p_minus,
                batch=batch,
                q=q,
                coulomb_cutoff=coulomb_cutoff,
                coulomb_epsilon_solvent=coulomb_epsilon_solvent,
                remove_ref_energy=remove_ref_energy,
            )
            forces[i, d] = -float(np.sum(e_plus) - np.sum(e_minus)) / (2.0 * eps)
    return energies, forces


# --- AceFF-2-RESP-1 -------------------------------------------------------------------
#
# The released code sets OPT = True and runs NVIDIA Warp kernels. Those kernels keep a
# 3 x 3 tensor as 1 + 3 + 5 numbers, and this oracle does the same. The MLX model works
# with full 3 x 3 tensors, so the two implementations share no tensor algebra.

_RESP_ANGSTROM_TO_BOHR = 1.8897261258369282
_RESP_ZBL_COEFFICIENTS = (0.18175, 0.50986, 0.28022, 0.02817)
_RESP_ZBL_EXPONENTS = (3.19980, 0.94229, 0.40290, 0.20162)
_RESP_ZBL_CUTOFF = 5.0


def _resp_compose(iso: np.ndarray, skew: np.ndarray, sym: np.ndarray) -> np.ndarray:
    """Build ``(N, 3, 3, F)`` from 1 + 3 + 5 components, as in compose_tensor.py."""

    s00, s01, s02, s11, s12 = np.moveaxis(sym, 1, 0)
    a01, a02, a12 = np.moveaxis(skew, 1, 0)
    trace = iso[:, 0]
    rows = (
        (trace + s00, s01 + a01, s02 + a02),
        (s01 - a01, trace + s11, s12 + a12),
        (s02 - a02, s12 - a12, trace - s00 - s11),
    )
    return np.stack([np.stack(row, axis=1) for row in rows], axis=1)


def _resp_decompose(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split ``(N, 3, 3, F)`` into 1 + 3 + 5 components, as in decompose_tensor.py."""

    third = (tensor[:, 0, 0] + tensor[:, 1, 1] + tensor[:, 2, 2]) / 3.0
    skew = [(tensor[:, i, j] - tensor[:, j, i]) / 2.0 for i, j in ((0, 1), (0, 2), (1, 2))]
    s01, s02, s12 = ((tensor[:, i, j] + tensor[:, j, i]) / 2.0 for i, j in ((0, 1), (0, 2), (1, 2)))
    sym = [tensor[:, 0, 0] - third, s01, s02, tensor[:, 1, 1] - third, s12]
    return third[:, None], np.stack(skew, axis=1), np.stack(sym, axis=1)


def _resp_norm3(tensor: np.ndarray) -> np.ndarray:
    """Return the squared norms of the three parts, as in tensor_norm3.py."""

    trace = tensor[:, 0, 0] + tensor[:, 1, 1] + tensor[:, 2, 2]
    skew = np.zeros_like(trace)
    sym = np.zeros_like(trace)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        skew += 0.5 * (tensor[:, i, j] - tensor[:, j, i]) ** 2
        sym += 0.5 * (tensor[:, i, j] + tensor[:, j, i]) ** 2
    for i in range(3):
        sym += (tensor[:, i, i] - trace / 3.0) ** 2
    return np.concatenate([trace * trace / 3.0, skew, sym], axis=-1)


def _resp_layer(
    x: np.ndarray, state_dict: dict[str, np.ndarray], name: str, *, bias: bool = True
) -> np.ndarray:
    """Apply the linear layer ``name`` along the last axis."""

    b = _as_f64(state_dict[f"{name}.bias"]) if bias else None
    return _linear(x, _as_f64(state_dict[f"{name}.weight"]), b)


def _resp_norm_layer(x: np.ndarray, state_dict: dict[str, np.ndarray], name: str) -> np.ndarray:
    return _layer_norm(
        x, _as_f64(state_dict[f"{name}.weight"]), _as_f64(state_dict[f"{name}.bias"])
    )


def resp_zbl_pair_energy(z_i: np.ndarray, z_j: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Return the ZBL term of each atom pair, as in ``RepulsionZBL.pair_energies``.

    The distance is converted to Bohr and the cutoff of 5.0 is compared with it. The
    result is in Hartree. The released model adds it to an energy in eV without a
    conversion, so the caller must do the same.
    """

    d = _as_f64(distance) * _RESP_ANGSTROM_TO_BOHR
    z_i, z_j = _as_f64(z_i), _as_f64(z_j)
    reduced = d * (z_i**0.23 + z_j**0.23) / 0.8853
    screening = np.zeros_like(d)
    for coefficient, exponent in zip(_RESP_ZBL_COEFFICIENTS, _RESP_ZBL_EXPONENTS, strict=True):
        screening += coefficient * np.exp(-exponent * reduced)
    cutoff = 0.5 * (np.cos(d * math.pi / _RESP_ZBL_CUTOFF) + 1.0) * (d < _RESP_ZBL_CUTOFF)
    return z_i * z_j / d * cutoff * screening


def tensornet2_resp_numpy_forward(
    config: dict[str, Any],
    state_dict: dict[str, np.ndarray],
    z: np.ndarray,
    pos: np.ndarray,
    *,
    batch: np.ndarray | None = None,
    q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the AceFF-2-RESP-1 forward pass in float64.

    Args:
        config: Settings with the keys of the converted ``config.json``.
        state_dict: Weights with the names of the converted package.
        z: Atomic numbers, shape ``(N,)``.
        pos: Coordinates in Angstrom, shape ``(N, 3)``.
        batch: Molecule index of each atom. Defaults to one molecule.
        q: Total charge of each molecule. Defaults to zero.

    Returns:
        Energy of each molecule in eV without atomic reference energies, and the
        charges after each step with shape ``(N, num_layers + 1)``. The last column
        is the charge that the model reports.
    """

    z = np.asarray(z, dtype=np.int64)
    pos = _as_f64(pos)
    n_atoms = len(z)
    batch = np.zeros(n_atoms, dtype=np.int64) if batch is None else np.asarray(batch)
    n_molecules = int(batch.max()) + 1
    total = np.zeros(n_molecules) if q is None else _as_f64(q).reshape(n_molecules)
    hidden = int(config["embedding_dimension"])
    act = str(config["activation"])
    lower, upper = float(config["cutoff_lower"]), float(config["cutoff_upper"])
    rep = "representation_model"

    # Edge (i, j) points from j to i. Self edges are included with a zero vector.
    i, j, length, unit = _build_short_range_edges(pos, batch, lower, upper)
    radial = _exp_normal_smearing(
        length,
        lower,
        upper,
        _as_f64(state_dict[f"{rep}.distance_expansion.means"]),
        _as_f64(state_dict[f"{rep}.distance_expansion.betas"]),
    )
    envelope = _cosine_cutoff(length, lower, upper)[:, None]

    # TensorEmbedding, with the sums of tensornet_radial_mp.py.
    emb = f"{rep}.tensor_embedding"
    species = _as_f64(state_dict[f"{emb}.emb.weight"])[z]
    pair_species = _resp_layer(
        np.concatenate([species[i], species[j]], -1), state_dict, f"{emb}.emb2"
    )
    weight = [
        envelope * pair_species * _resp_layer(radial, state_dict, f"{emb}.distance_proj{k}")
        for k in (1, 2, 3)
    ]
    rx, ry, rz = unit.T
    mean_r2 = (rx * rx + ry * ry + rz * rz) / 3.0
    skew_edge = np.stack([rz, -ry, rx], axis=1)
    sym_edge = np.stack([rx * rx - mean_r2, rx * ry, rx * rz, ry * ry - mean_r2, ry * rz], axis=1)
    iso = np.zeros((n_atoms, 1, hidden))
    skew = np.zeros((n_atoms, 3, hidden))
    sym = np.zeros((n_atoms, 5, hidden))
    np.add.at(iso, i, weight[0][:, None])
    np.add.at(skew, i, skew_edge[:, :, None] * weight[1][:, None])
    np.add.at(sym, i, sym_edge[:, :, None] * weight[2][:, None])
    scale = _resp_norm_layer(
        _tensor_norm(_resp_compose(iso, skew, sym)), state_dict, f"{emb}.init_norm"
    )
    for k in (0, 1):
        scale = _activate(_resp_layer(scale, state_dict, f"{emb}.linears_scalar.{k}"), act)
    scale = scale.reshape(n_atoms, 3, hidden)
    x = _resp_compose(
        *(
            _resp_layer(part, state_dict, f"{emb}.linears_tensor.{k}", bias=False)
            * scale[:, k, None]
            for k, part in enumerate((iso, skew, sym))
        )
    )

    def charge_head(tensor: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        # ChargePredict: one squared norm of the whole tensor for each channel.
        features = _resp_norm_layer(_tensor_norm(tensor), state_dict, f"{name}.q_norm")
        out = _mlp(features, state_dict, f"{name}.q_mlp", 1, act)
        return out[:, :1], out[:, 1:]

    def equilibrate(old: np.ndarray, f: np.ndarray) -> np.ndarray:
        # Qeq: share the missing charge in proportion to f squared.
        share = f**2 / (_mol_sum(f**2, batch, n_molecules) + 1.0e-6)[batch]
        return old + share * (total[:, None] - _mol_sum(old, batch, n_molecules))[batch]

    charges = equilibrate(*charge_head(x, f"{rep}.charge_predict_0"))
    history = [charges]
    for layer, width in enumerate(config["mp_dim"]):
        name = f"{rep}.layers.{layer}"
        x = x / (_tensor_norm(x) + 1.0)[:, None, None]

        edge = np.concatenate([radial, charges[i], charges[j]], axis=-1)
        for k in range(3):
            edge = _activate(_resp_layer(edge, state_dict, f"{name}.linears_scalar.{k}"), act)
        edge = (edge * envelope).reshape(len(i), 3, width)
        parts = [
            _resp_layer(part, state_dict, f"{name}.linears_tensor.{k}", bias=False)
            for k, part in enumerate(_resp_decompose(x))
        ]
        messages = []
        for k, part in enumerate(parts):
            message = np.zeros_like(part)
            np.add.at(message, i, part[j] * edge[:, k, None])
            messages.append(message)
        y, msg = _resp_compose(*parts), _resp_compose(*messages)
        product = np.einsum("nabf,nbcf->nacf", y, msg) + np.einsum("nabf,nbcf->nacf", msg, y)

        damping = (_tensor_norm(product) + 1.0)[:, None]
        dx = _resp_compose(
            *(
                _resp_layer(
                    part / damping, state_dict, f"{name}.linears_tensor.{k + 3}", bias=False
                )
                for k, part in enumerate(_resp_decompose(product))
            )
        )
        dx = dx + np.einsum("nabf,nbcf->nacf", dx, dx)
        x = x + dx

        # The charge head reads the change dx, and its output is added to the old charges.
        change, f = charge_head(dx, f"{rep}.charge_predicts.{layer}")
        charges = equilibrate(charges + change, f)
        history.append(charges)

    features = _resp_norm_layer(_resp_norm3(x), state_dict, f"{rep}.out_norm")
    features = _activate(_resp_layer(features, state_dict, f"{rep}.linear"), act)
    atom_energy = _mlp(
        features, state_dict, "output_model.output_network", config["output_mlp_num_layers"], act
    )[:, 0]

    # ScalarPlusCoulombZBL: every pair of the same molecule, without a distance limit.
    a, b = np.triu_indices(n_atoms, k=1)
    same = batch[a] == batch[b]
    a, b = a[same], b[same]
    distance = np.linalg.norm(pos[a] - pos[b], axis=-1)
    q_final = charges[:, 0]
    coulomb = COULOMB_HALF_FACTOR_EV_ANGSTROM * (
        (1.0 - _exp_cutoff(distance, 4.6)) * q_final[a] * q_final[b] / distance
    )
    zbl = 0.5 * resp_zbl_pair_energy(z[a], z[b], distance)
    for end in (a, b):
        np.add.at(atom_energy, end, coulomb + zbl)

    # model.py scales by std, sums over the molecule and adds the mean. Both atomic
    # reference priors are disabled in the released checkpoint.
    atom_energy = atom_energy * float(state_dict["std"])
    energy = _mol_sum(atom_energy, batch, n_molecules) + float(state_dict["mean"])
    return energy, np.concatenate(history, axis=-1)


def tensornet2_resp_numpy_forces(
    config: dict[str, Any],
    state_dict: dict[str, np.ndarray],
    z: np.ndarray,
    pos: np.ndarray,
    *,
    batch: np.ndarray | None = None,
    q: np.ndarray | None = None,
    charge_cotangent: np.ndarray | None = None,
    eps: float = 1.0e-4,
) -> np.ndarray:
    """Return ``-d(sum E + sum_i phi_i q_i)/dR`` from central differences.

    ``charge_cotangent`` holds ``phi_i`` in V for the reported charges. It is held fixed.
    """

    pos = _as_f64(pos)
    forces = np.zeros_like(pos)
    for index in np.ndindex(pos.shape):
        values = []
        for step in (eps, -eps):
            moved = pos.copy()
            moved[index] += step
            energy, charges = tensornet2_resp_numpy_forward(
                config, state_dict, z, moved, batch=batch, q=q
            )
            value = float(np.sum(energy))
            if charge_cotangent is not None:
                value += float(np.dot(charge_cotangent, charges[:, -1]))
            values.append(value)
        forces[index] = -(values[0] - values[1]) / (2.0 * eps)
    return forces


def make_synthetic_resp_fixture(
    *, seed: int = 0, hidden: int = 8, mp_dim: tuple[int, ...] = (6, 3), num_rbf: int = 5
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Return RESP settings and random weights for a small model."""

    rng = np.random.default_rng(seed)
    state: dict[str, np.ndarray] = {
        "mean": np.array(0.0),
        "std": np.array(1.0),
        "representation_model.distance_expansion.means": np.linspace(math.exp(-5.0), 1.0, num_rbf),
        "representation_model.distance_expansion.betas": np.full(
            num_rbf, (2.0 / num_rbf * (1.0 - math.exp(-5.0))) ** -2
        ),
        "representation_model.tensor_embedding.emb.weight": rng.normal(0.0, 0.5, (60, hidden)),
    }

    def linear(name: str, inputs: int, outputs: int, *, bias: bool = True) -> None:
        state[f"{name}.weight"] = rng.normal(0.0, 1.0 / math.sqrt(inputs), (outputs, inputs))
        if bias:
            state[f"{name}.bias"] = rng.normal(0.0, 0.1, outputs)

    def norm(name: str, features: int) -> None:
        state[f"{name}.weight"] = rng.normal(1.0, 0.1, features)
        state[f"{name}.bias"] = rng.normal(0.0, 0.1, features)

    def charge_head(name: str) -> None:
        norm(f"{name}.q_norm", hidden)
        for k, outputs in ((0, hidden), (2, hidden), (4, 2)):
            linear(f"{name}.q_mlp.layers.{k}", hidden, outputs)

    rep = "representation_model"
    emb = f"{rep}.tensor_embedding"
    linear(f"{emb}.emb2", 2 * hidden, hidden)
    norm(f"{emb}.init_norm", hidden)
    linear(f"{emb}.linears_scalar.0", hidden, 2 * hidden)
    linear(f"{emb}.linears_scalar.1", 2 * hidden, 3 * hidden)
    for k in range(3):
        linear(f"{emb}.distance_proj{k + 1}", num_rbf, hidden)
        linear(f"{emb}.linears_tensor.{k}", hidden, hidden, bias=False)
    charge_head(f"{rep}.charge_predict_0")
    for layer, width in enumerate(mp_dim):
        name = f"{rep}.layers.{layer}"
        for k, sizes in enumerate(
            ((num_rbf + 2, width), (width, 2 * width), (2 * width, 3 * width))
        ):
            linear(f"{name}.linears_scalar.{k}", *sizes)
        for k in range(3):
            linear(f"{name}.linears_tensor.{k}", hidden, width, bias=False)
            linear(f"{name}.linears_tensor.{k + 3}", width, hidden, bias=False)
        charge_head(f"{rep}.charge_predicts.{layer}")
    norm(f"{rep}.out_norm", 3 * hidden)
    linear(f"{rep}.linear", 3 * hidden, hidden)
    for k, sizes in (
        (0, (hidden, hidden // 2)),
        (2, (hidden // 2, hidden // 2)),
        (4, (hidden // 2, 1)),
    ):
        linear(f"output_model.output_network.layers.{k}", *sizes)

    config: dict[str, Any] = {
        "model": "tensornet2_resp",
        "output_model": "ScalarPlusCoulombZBL",
        "embedding_dimension": hidden,
        "num_layers": len(mp_dim),
        "mp_dim": list(mp_dim),
        "num_rbf": num_rbf,
        "rbf_type": "expnorm",
        "activation": "silu",
        "cutoff_lower": 0.0,
        "cutoff_upper": 5.0,
        "max_z": 60,
        "equivariance_invariance_group": "O(3)",
        "q_dim": 1,
        "output_mlp_num_layers": 1,
        "reduce_op": "add",
        "standardize": False,
        "remove_ref_energy": True,
    }
    return config, state
