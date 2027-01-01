"""Pure-MLX TensorNet2 models for AceFF-2.0 and AceFF-2-RESP-1, and a nonperiodic force term."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic._tensornet_edges import LocalEdges, compact_edges
from mlx_atomistic.core import as_mx_array

EV_TO_KJ_MOL_CODATA = 96.48533212331002
OPENMM_ML_ADAPTER_EV_TO_KJ_MOL = 96.4916
DEFAULT_SUPPORTED_ELEMENTS: tuple[int, ...] = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)

_COULOMB_HALF_HARTREE_BOHR_EV_A = 0.5 * 27.211386024367243 * 0.5291772105638411
_INV_E = 0.36787944117144233
_UNSET = object()
_TENSORNET_ADMISSION = _admission.Workspace()
_NeuralPairs = Literal["dense", "local"]

# ZBL constants of the released RESP code. See _zbl_per_atom for the units.
_ANGSTROM_TO_BOHR = 1.8897261258369282
_ZBL_COEFFICIENTS = (0.18175, 0.50986, 0.28022, 0.02817)
_ZBL_EXPONENTS = (3.19980, 0.94229, 0.40290, 0.20162)
_ZBL_CUTOFF = 5.0

# Each architecture has exactly one output head.
_OUTPUT_MODELS = {
    "tensornet2": "ScalarPlusWeightedCoulomb",
    "tensornet2_resp": "ScalarPlusCoulombZBL",
}

_SYMBOL_TO_Z: dict[str, int] = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
    "I": 53,
}


def _parse_supported_elements(raw: Sequence[int | str] | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    parsed: list[int] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f"supported_elements entries must be int or symbol, got {item!r}")
        if isinstance(item, (int, np.integer)):
            z = int(item)
        elif isinstance(item, str):
            symbol = item.strip().capitalize()
            if symbol not in _SYMBOL_TO_Z:
                raise ValueError(f"Unknown element symbol {item!r} in supported_elements")
            z = _SYMBOL_TO_Z[symbol]
        else:
            raise ValueError(f"Unsupported element entry {item!r} in supported_elements")
        if z < 1 or z > 118:
            raise ValueError(f"Atomic number {z} out of range [1, 118]")
        parsed.append(z)
    return tuple(dict.fromkeys(parsed))


def _parse_supported_charges(raw: Sequence[int] | None) -> tuple[int, ...] | None:
    if raw is None:
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"supported_total_charges entries must be integers, got {item!r}")
        out.append(int(item))
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class TensorNet2Config:
    """Architecture and physical configuration for a TensorNet2 model.

    ``model`` selects the equations. ``"tensornet2"`` is AceFF-2.0. ``"tensornet2_resp"``
    is AceFF-2-RESP-1, which differs in five ways. Messages use the narrower widths in
    ``mp_dim``. The charge head reads one norm of the whole tensor. Each layer adds a
    charge change that it computes from the change of the features. Only the final
    charges enter the Coulomb energy. The energy also has a Ziegler-Biersack-Littmark
    (ZBL) repulsion.

    Attributes:
        embedding_dimension: Hidden feature width ``H``.
        num_layers: Number of equivariant interaction layers.
        num_rbf: Number of radial basis functions.
        rbf_type: Radial basis family. Only ``"expnorm"`` is supported.
        trainable_rbf: Whether RBF parameters were trainable during training.
        activation: Nonlinearity name (``"silu"``, ``"tanh"``, ``"sigmoid"``,
            ``"swish"``, or ``"mish"``).
        cutoff_lower: Lower short-range cutoff in Angstrom.
        cutoff_upper: Upper short-range cutoff in Angstrom.
        max_z: Size of the atomic-number embedding table.
        equivariance_invariance_group: Tensor symmetry group, ``"O(3)"`` or ``"SO(3)"``.
        q_dim: Number of charge channels predicted per step.
        output_model: Output head name. ``"ScalarPlusWeightedCoulomb"`` for AceFF-2.0 and
            ``"ScalarPlusCoulombZBL"`` for AceFF-2-RESP-1.
        output_mlp_num_layers: Number of extra hidden layers in the output MLP.
        reduce_op: Per-molecule reduction, ``"sum"`` or ``"mean"``. ``"add"`` means
            the same as ``"sum"``.
        q_weights: Per-step Coulomb weights of length ``num_layers + 1``. For
            AceFF-2-RESP-1 only the last weight is nonzero.
        coulomb_cutoff: Reaction-field cutoff in Angstrom, or ``None`` for gas-phase
            all-pairs Coulomb. AceFF-2-RESP-1 supports only ``None``.
        coulomb_epsilon_solvent: Solvent dielectric constant for reaction-field Coulomb.
        coulomb_damping_cutoff: Short-range damping radius in Angstrom.
        standardize: Whether ``mean`` and ``std`` are active.
        mean: Per-molecule energy shift applied once after reduction.
        std: Per-atom energy scale applied before priors and reduction.
        remove_ref_energy: If ``True``, omit atomic reference energies from the total.
        repulsion: Whether the optional ZBL module of AceFF-2.0 is enabled (unsupported).
            The ZBL term of AceFF-2-RESP-1 is part of its output head.
        supported_elements: Optional allowlist of atomic numbers.
        supported_total_charges: Optional allowlist of integer molecule charges.
        model: Architecture name, ``"tensornet2"`` or ``"tensornet2_resp"``.
        mp_dim: Message width of each layer for AceFF-2-RESP-1. Empty for AceFF-2.0,
            which uses ``embedding_dimension`` in every layer.
    """

    embedding_dimension: int = 128
    num_layers: int = 2
    num_rbf: int = 32
    rbf_type: str = "expnorm"
    trainable_rbf: bool = False
    activation: str = "silu"
    cutoff_lower: float = 0.0
    cutoff_upper: float = 5.0
    max_z: int = 128
    equivariance_invariance_group: str = "O(3)"
    q_dim: int = 16
    output_model: str = "ScalarPlusWeightedCoulomb"
    output_mlp_num_layers: int = 0
    reduce_op: str = "sum"
    q_weights: tuple[float, ...] = (1.0, 1.0, 1.0)
    coulomb_cutoff: float | None = None
    coulomb_epsilon_solvent: float = 78.3
    coulomb_damping_cutoff: float = 4.6
    standardize: bool = False
    mean: float = 0.0
    std: float = 1.0
    remove_ref_energy: bool = False
    repulsion: bool = False
    supported_elements: tuple[int, ...] | None = None
    supported_total_charges: tuple[int, ...] | None = None
    model: str = "tensornet2"
    mp_dim: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Validate configuration invariants immediately after construction."""

        if self.embedding_dimension <= 0 or self.embedding_dimension % 2 != 0:
            raise ValueError("embedding_dimension must be a positive even integer")
        if self.num_layers < 0:
            raise ValueError("num_layers must be non-negative")
        if self.num_rbf <= 0:
            raise ValueError("num_rbf must be positive")
        if self.rbf_type != "expnorm":
            raise ValueError(f"Unsupported rbf_type {self.rbf_type!r}; expected 'expnorm'")
        if self.activation not in _ACTIVATIONS:
            expected = sorted(_ACTIVATIONS)
            raise ValueError(f"Unsupported activation {self.activation!r}; expected {expected}")
        lower, upper = self.cutoff_lower, self.cutoff_upper
        max_fp32 = float(np.finfo(np.float32).max)
        if (
            not 0.0 <= lower < upper <= max_fp32
            or (lower > 0 and np.float32(lower) == 0)
            or np.float32(lower) >= np.float32(upper)
            or upper - lower < 5.0 / max_fp32
        ):
            raise ValueError(
                "cutoffs must satisfy 0 <= cutoff_lower < cutoff_upper and "
                "remain distinct with a finite radial scale in FP32"
            )
        if self.max_z <= 1:
            raise ValueError("max_z must be greater than 1")
        if self.equivariance_invariance_group not in ("O(3)", "SO(3)"):
            raise ValueError(
                f"Unsupported group {self.equivariance_invariance_group!r}; "
                "expected 'O(3)' or 'SO(3)'"
            )
        if self.q_dim <= 0:
            raise ValueError("q_dim must be positive")
        if self.model not in _OUTPUT_MODELS:
            raise ValueError(
                f"Unsupported model {self.model!r}; expected one of {sorted(_OUTPUT_MODELS)}"
            )
        if self.output_model != _OUTPUT_MODELS[self.model]:
            raise ValueError(
                f"Unsupported output_model {self.output_model!r} for model {self.model!r}; "
                f"expected {_OUTPUT_MODELS[self.model]!r}"
            )
        if self.output_mlp_num_layers < 0:
            raise ValueError("output_mlp_num_layers must be non-negative")
        if self.reduce_op not in ("sum", "add", "mean"):
            raise ValueError(
                f"Unsupported reduce_op {self.reduce_op!r}; expected 'sum', 'add', or 'mean'"
            )
        if len(self.q_weights) != self.num_layers + 1:
            raise ValueError(
                f"q_weights must have length num_layers + 1 ({self.num_layers + 1}), "
                f"got {len(self.q_weights)}"
            )
        if not np.isfinite(self.q_weights).all() or float(np.sum(self.q_weights)) == 0.0:
            raise ValueError("q_weights must be finite with nonzero sum")
        if self.coulomb_cutoff is not None and (
            not np.isfinite(self.coulomb_cutoff) or self.coulomb_cutoff <= 0.0
        ):
            raise ValueError("coulomb_cutoff must be None or a finite positive float")
        if not np.isfinite(self.coulomb_epsilon_solvent) or self.coulomb_epsilon_solvent <= 0.0:
            raise ValueError("coulomb_epsilon_solvent must be finite and positive")
        if not np.isfinite(self.coulomb_damping_cutoff) or self.coulomb_damping_cutoff <= 0.0:
            raise ValueError("coulomb_damping_cutoff must be finite and positive")
        if not np.isfinite(self.mean) or not np.isfinite(self.std):
            raise ValueError("mean and std must be finite")
        if self.repulsion:
            raise NotImplementedError("ZBL repulsion=True checkpoints are not implemented")
        if not self.is_resp:
            if self.mp_dim:
                raise ValueError("mp_dim is supported only for model 'tensornet2_resp'")
            return
        if len(self.mp_dim) != self.num_layers or any(
            not 0 < width <= self.embedding_dimension for width in self.mp_dim
        ):
            raise ValueError(
                f"mp_dim must give one width from 1 to {self.embedding_dimension} for each of "
                f"{self.num_layers} layers, got {self.mp_dim}"
            )
        if self.q_dim != 1 or any(self.q_weights[:-1]):
            raise ValueError("AceFF-2-RESP-1 uses one charge channel and only the final charges")
        if self.coulomb_cutoff is not None:
            raise ValueError("AceFF-2-RESP-1 supports only coulomb_cutoff=None")
        if self.equivariance_invariance_group != "O(3)" or self.coulomb_damping_cutoff != 4.6:
            raise ValueError("AceFF-2-RESP-1 uses the group O(3) and coulomb_damping_cutoff=4.6")

    @property
    def is_resp(self) -> bool:
        """Return whether the AceFF-2-RESP-1 equations apply."""

        return self.model == "tensornet2_resp"

    @property
    def effective_mean(self) -> float:
        """Return the per-molecule shift applied after reduction."""

        return float(self.mean) if self.standardize else 0.0

    @property
    def effective_std(self) -> float:
        """Return the per-atom scale applied before priors and reduction."""

        return float(self.std) if self.standardize else 1.0

    @classmethod
    def from_mapping(cls, config: Mapping[str, object]) -> TensorNet2Config:
        """Build a validated config from a normalized checkpoint metadata mapping.

        Args:
            config: Mapping using canonical keys matching ``config.json``.

        Returns:
            A validated ``TensorNet2Config`` instance.
        """

        num_layers = int(config.get("num_layers", 2))
        model = str(config.get("model", "tensornet2"))
        raw_q_weights = config.get("q_weights")
        if raw_q_weights is None and model == "tensornet2_resp":
            q_weights = (0.0,) * num_layers + (1.0,)
        elif raw_q_weights is None:
            q_weights = tuple(1.0 for _ in range(num_layers + 1))
        else:
            q_weights = tuple(float(w) for w in raw_q_weights)  # type: ignore[attr-defined]

        raw_mean = config.get("mean")
        raw_std = config.get("std")
        if "standardize" in config:
            standardize = bool(config["standardize"])
        else:
            standardize = raw_mean is not None or raw_std is not None

        raw_coulomb_cutoff = config.get("coulomb_cutoff")
        coulomb_cutoff = None if raw_coulomb_cutoff is None else float(raw_coulomb_cutoff)
        raw_eps = config.get("coulomb_epsilon_solvent")
        coulomb_epsilon_solvent = 78.3 if raw_eps is None else float(raw_eps)
        raw_damping = config.get("coulomb_damping_cutoff")
        coulomb_damping_cutoff = 4.6 if raw_damping is None else float(raw_damping)
        raw_reduce_op = str(config.get("reduce_op", "sum"))
        reduce_op = "sum" if raw_reduce_op == "add" else raw_reduce_op

        return cls(
            embedding_dimension=int(config.get("embedding_dimension", 128)),
            num_layers=num_layers,
            num_rbf=int(config.get("num_rbf", 32)),
            rbf_type=str(config.get("rbf_type", "expnorm")),
            trainable_rbf=bool(config.get("trainable_rbf", False)),
            activation=str(config.get("activation", "silu")),
            cutoff_lower=float(config.get("cutoff_lower", 0.0)),
            cutoff_upper=float(config.get("cutoff_upper", 5.0)),
            max_z=int(config.get("max_z", 128)),
            equivariance_invariance_group=str(config.get("equivariance_invariance_group", "O(3)")),
            q_dim=int(config.get("q_dim", 16)),
            output_model=str(config.get("output_model", "ScalarPlusWeightedCoulomb")),
            output_mlp_num_layers=int(config.get("output_mlp_num_layers", 0)),
            reduce_op=reduce_op,
            q_weights=q_weights,
            coulomb_cutoff=coulomb_cutoff,
            coulomb_epsilon_solvent=coulomb_epsilon_solvent,
            coulomb_damping_cutoff=coulomb_damping_cutoff,
            standardize=standardize,
            mean=0.0 if raw_mean is None else float(raw_mean),
            std=1.0 if raw_std is None else float(raw_std),
            remove_ref_energy=bool(config.get("remove_ref_energy", False)),
            repulsion=bool(config.get("repulsion", False)),
            supported_elements=_parse_supported_elements(
                config.get("supported_elements")  # type: ignore[arg-type]
            ),
            supported_total_charges=_parse_supported_charges(
                config.get("supported_total_charges")  # type: ignore[arg-type]
            ),
            model=model,
            mp_dim=tuple(int(width) for width in config.get("mp_dim", ())),  # type: ignore[attr-defined]
        )


@dataclass(frozen=True)
class _LinearWeights:
    weight: mx.array
    bias: mx.array | None = None


@dataclass(frozen=True)
class _LayerNormWeights:
    weight: mx.array
    bias: mx.array


@dataclass(frozen=True)
class _ChargePredictWeights:
    q_norm: _LayerNormWeights
    q_mlp: tuple[_LinearWeights, ...]


@dataclass(frozen=True)
class _EmbeddingWeights:
    emb: mx.array
    emb2: _LinearWeights
    distance_proj1: _LinearWeights
    distance_proj2: _LinearWeights
    distance_proj3: _LinearWeights
    init_norm: _LayerNormWeights
    linears_scalar: tuple[_LinearWeights, ...]
    linears_tensor: tuple[_LinearWeights, ...]


@dataclass(frozen=True)
class _InteractionWeights:
    linears_scalar: tuple[_LinearWeights, ...]
    linears_tensor: tuple[_LinearWeights, ...]


def _expect_tensor(
    state: Mapping[str, mx.array],
    consumed: set[str],
    key: str,
    expected_shape: tuple[int, ...],
) -> mx.array:
    if key not in state:
        raise KeyError(f"Missing required weight tensor {key!r}")
    arr = state[key]
    if not isinstance(arr, mx.array):
        raise TypeError(f"Weight tensor {key!r} must be an mx.array, got {type(arr).__name__}")
    if tuple(arr.shape) != expected_shape:
        raise ValueError(
            f"Weight tensor {key!r} has shape {tuple(arr.shape)}, expected {expected_shape}"
        )
    consumed.add(key)
    return arr


def _expect_linear(
    state: Mapping[str, mx.array],
    consumed: set[str],
    prefix: str,
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
) -> _LinearWeights:
    weight = _expect_tensor(state, consumed, f"{prefix}.weight", (out_features, in_features))
    bias_arr = (
        _expect_tensor(state, consumed, f"{prefix}.bias", (out_features,)) if bias else None
    )
    return _LinearWeights(weight=weight, bias=bias_arr)


def _expect_layernorm(
    state: Mapping[str, mx.array],
    consumed: set[str],
    prefix: str,
    features: int,
) -> _LayerNormWeights:
    weight = _expect_tensor(state, consumed, f"{prefix}.weight", (features,))
    bias = _expect_tensor(state, consumed, f"{prefix}.bias", (features,))
    return _LayerNormWeights(weight=weight, bias=bias)


def _expect_mlp(
    state: Mapping[str, mx.array],
    consumed: set[str],
    prefix: str,
    in_channels: int,
    hidden_channels: int,
    out_channels: int,
    num_hidden_layers: int,
) -> tuple[_LinearWeights, ...]:
    layers: list[_LinearWeights] = []
    layers.append(
        _expect_linear(state, consumed, f"{prefix}.layers.0", in_channels, hidden_channels)
    )
    for i in range(num_hidden_layers):
        idx = 2 * (i + 1)
        layers.append(
            _expect_linear(
                state, consumed, f"{prefix}.layers.{idx}", hidden_channels, hidden_channels
            )
        )
    out_idx = 2 * (num_hidden_layers + 1)
    layers.append(
        _expect_linear(state, consumed, f"{prefix}.layers.{out_idx}", hidden_channels, out_channels)
    )
    return tuple(layers)


def _expect_charge_predict(
    state: Mapping[str, mx.array],
    consumed: set[str],
    prefix: str,
    config: TensorNet2Config,
) -> _ChargePredictWeights:
    hidden = config.embedding_dimension
    features = hidden if config.is_resp else 3 * hidden
    return _ChargePredictWeights(
        q_norm=_expect_layernorm(state, consumed, f"{prefix}.q_norm", features),
        q_mlp=_expect_mlp(
            state, consumed, f"{prefix}.q_mlp", features, hidden, 2 * config.q_dim, 1
        ),
    )


def _parse_atomref_priors(
    state: Mapping[str, mx.array],
    consumed: set[str],
) -> np.ndarray | None:
    grouped: dict[int, dict[str, mx.array]] = {}
    for key, arr in state.items():
        if not key.startswith("prior_model."):
            continue
        parts = key.split(".", 2)
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError(f"Unexpected prior weight key {key!r}")
        idx = int(parts[1])
        subkey = parts[2]
        if subkey not in ("atomref.weight", "initial_atomref"):
            raise ValueError(f"Unsupported prior weight key {key!r}")
        grouped.setdefault(idx, {})[subkey] = arr
        consumed.add(key)

    if not grouped:
        return None

    tables: list[np.ndarray] = []
    for idx in sorted(grouped):
        entry = grouped[idx]
        raw = entry.get("atomref.weight")
        if raw is None:
            raw = entry["initial_atomref"]
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.ndim != 1:
            raise ValueError(
                f"prior_model.{idx} atomref table must have shape (Z,) or (Z, 1), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"prior_model.{idx} atomref table contains non-finite values")
        tables.append(arr)

    max_len = max(table.shape[0] for table in tables)
    combined = np.zeros(max_len, dtype=np.float64)
    for table in tables:
        combined[: table.shape[0]] += table
    return combined


@dataclass(frozen=True)
class TensorNet2Weights:
    """Validated weight bundle for pure-MLX TensorNet2 inference.

    Linear weights retain PyTorch ``(out_features, in_features)`` layout.
    Atomic reference prior tables are stored in ``float64`` NumPy arrays so
    reference shifts never suffer FP32 cancellation against interaction energies.
    """

    rbf_means: mx.array
    rbf_betas: mx.array
    embedding: _EmbeddingWeights
    charge_predict_0: _ChargePredictWeights
    layers: tuple[_InteractionWeights, ...]
    charge_predicts: tuple[_ChargePredictWeights, ...]
    out_norm: _LayerNormWeights
    linear: _LinearWeights
    output_network: tuple[_LinearWeights, ...]
    qweights: mx.array
    atomref_f64: np.ndarray | None = None

    @classmethod
    def from_state_dict(
        cls,
        weights: Mapping[str, mx.array],
        config: TensorNet2Config,
    ) -> TensorNet2Weights:
        """Load and strictly validate a normalized TensorNet2 state dict.

        Args:
            weights: Mapping of ``model.safetensors`` keys to ``mx.array`` tensors
                with linear weights in PyTorch ``(out_features, in_features)`` layout.
            config: Validated model configuration.

        Returns:
            A validated ``TensorNet2Weights`` instance.
        """

        if any(k.startswith("representation_model.repulsion.") for k in weights):
            raise NotImplementedError(
                "ZBL repulsion tensors detected in state dict, which are not implemented"
            )

        hidden = config.embedding_dimension
        num_rbf = config.num_rbf
        q_dim = config.q_dim
        num_layers = config.num_layers
        max_z = config.max_z
        consumed: set[str] = set()

        rbf_means = _expect_tensor(
            weights, consumed, "representation_model.distance_expansion.means", (num_rbf,)
        )
        rbf_betas = _expect_tensor(
            weights, consumed, "representation_model.distance_expansion.betas", (num_rbf,)
        )

        emb_prefix = "representation_model.tensor_embedding"
        embedding = _EmbeddingWeights(
            emb=_expect_tensor(weights, consumed, f"{emb_prefix}.emb.weight", (max_z, hidden)),
            emb2=_expect_linear(weights, consumed, f"{emb_prefix}.emb2", 2 * hidden, hidden),
            distance_proj1=_expect_linear(
                weights, consumed, f"{emb_prefix}.distance_proj1", num_rbf, hidden
            ),
            distance_proj2=_expect_linear(
                weights, consumed, f"{emb_prefix}.distance_proj2", num_rbf, hidden
            ),
            distance_proj3=_expect_linear(
                weights, consumed, f"{emb_prefix}.distance_proj3", num_rbf, hidden
            ),
            init_norm=_expect_layernorm(weights, consumed, f"{emb_prefix}.init_norm", hidden),
            linears_scalar=(
                _expect_linear(
                    weights, consumed, f"{emb_prefix}.linears_scalar.0", hidden, 2 * hidden
                ),
                _expect_linear(
                    weights, consumed, f"{emb_prefix}.linears_scalar.1", 2 * hidden, 3 * hidden
                ),
            ),
            linears_tensor=tuple(
                _expect_linear(
                    weights,
                    consumed,
                    f"{emb_prefix}.linears_tensor.{i}",
                    hidden,
                    hidden,
                    bias=False,
                )
                for i in range(3)
            ),
        )

        charge_predict_0 = _expect_charge_predict(
            weights, consumed, "representation_model.charge_predict_0", config
        )

        layers: list[_InteractionWeights] = []
        charge_predicts: list[_ChargePredictWeights] = []
        for idx in range(num_layers):
            lp = f"representation_model.layers.{idx}"
            width = config.mp_dim[idx] if config.is_resp else hidden
            layers.append(
                _InteractionWeights(
                    linears_scalar=(
                        _expect_linear(
                            weights, consumed, f"{lp}.linears_scalar.0", num_rbf + 2 * q_dim, width
                        ),
                        _expect_linear(
                            weights, consumed, f"{lp}.linears_scalar.1", width, 2 * width
                        ),
                        _expect_linear(
                            weights, consumed, f"{lp}.linears_scalar.2", 2 * width, 3 * width
                        ),
                    ),
                    # Layers 0 to 2 lead to the message width, layers 3 to 5 lead back.
                    linears_tensor=tuple(
                        _expect_linear(
                            weights,
                            consumed,
                            f"{lp}.linears_tensor.{i}",
                            hidden if i < 3 else width,
                            width if i < 3 else hidden,
                            bias=False,
                        )
                        for i in range(6)
                    ),
                )
            )
            charge_predicts.append(
                _expect_charge_predict(
                    weights, consumed, f"representation_model.charge_predicts.{idx}", config
                )
            )

        out_norm = _expect_layernorm(weights, consumed, "representation_model.out_norm", 3 * hidden)
        linear = _expect_linear(
            weights, consumed, "representation_model.linear", 3 * hidden, hidden
        )
        output_network = _expect_mlp(
            weights,
            consumed,
            "output_model.output_network",
            hidden,
            hidden // 2,
            1,
            config.output_mlp_num_layers,
        )

        expected_q_len = (num_layers + 1) * q_dim
        cfg_qweights = np.repeat(np.asarray(config.q_weights, dtype=np.float32), q_dim)
        if "output_model.qweights" in weights:
            qweights = _expect_tensor(weights, consumed, "output_model.qweights", (expected_q_len,))
            qweights_np = np.asarray(qweights, dtype=np.float32)
            if not np.all(np.isfinite(qweights_np)) or float(np.sum(qweights_np)) == 0.0:
                raise ValueError("output_model.qweights must be finite with nonzero sum")
            if not np.allclose(qweights_np, cfg_qweights, rtol=1e-5, atol=1e-6):
                raise ValueError(
                    "output_model.qweights in state dict disagrees with config.q_weights"
                )
        else:
            qweights = as_mx_array(cfg_qweights, dtype=mx.float32)

        atomref_f64 = _parse_atomref_priors(weights, consumed)

        # Allow nonperiodic/export metadata buffers if present in model.safetensors.
        for optional_key in ("mean", "std"):
            if optional_key in weights:
                consumed.add(optional_key)
        if "representation_model.distance.box" in weights:
            _expect_tensor(weights, consumed, "representation_model.distance.box", (3, 3))

        unexpected = sorted(set(weights) - consumed)
        if unexpected:
            raise ValueError(f"Unexpected keys in TensorNet2 state dict: {unexpected}")

        return cls(
            rbf_means=rbf_means,
            rbf_betas=rbf_betas,
            embedding=embedding,
            charge_predict_0=charge_predict_0,
            layers=tuple(layers),
            charge_predicts=tuple(charge_predicts),
            out_norm=out_norm,
            linear=linear,
            output_network=output_network,
            qweights=qweights,
            atomref_f64=atomref_f64,
        )


@dataclass(frozen=True)
class TensorNet2Output:
    """Split TensorNet2 prediction preserving FP64 reference precision.

    Attributes:
        energy_interaction: FP32 scaled interaction energy per molecule without
            atomic references or ``mean``. Shape ``()`` for single input or
            ``(B,)`` for batched input.
        energy_ref_f64: NumPy ``float64`` scaled reference energy per molecule
            (``reduce(atomref[Z]) + mean``, or ``mean`` when
            ``remove_ref_energy=True``). Shape ``()`` or ``(B,)``.
        charges: Concatenated equilibrated partial charges across all steps.
            Shape ``(N, (num_layers + 1) * q_dim)`` or
            ``(B, N, (num_layers + 1) * q_dim)``.
        q_dim: Number of charge channels per step.
    """

    energy_interaction: mx.array
    energy_ref_f64: np.ndarray
    charges: mx.array
    q_dim: int = 16

    @property
    def charges_per_step(self) -> mx.array:
        """Reshape charges to ``(..., num_layers + 1, q_dim)``."""

        steps = self.charges.shape[-1] // self.q_dim
        return mx.reshape(self.charges, (*self.charges.shape[:-1], steps, self.q_dim))

    @property
    def final_charges(self) -> mx.array:
        """Return equilibrated charges from the final interaction layer."""

        return self.charges[..., -self.q_dim :]

    def total_energy_f64(self) -> np.ndarray:
        """Return total energy in ``float64`` as interaction plus reference."""

        return np.asarray(self.energy_interaction, dtype=np.float64) + self.energy_ref_f64


def _i_to_tensor(scalar: mx.array) -> mx.array:
    """Expand scalar channels ``(..., F)`` to isotropic ``(..., 3, 3, F)`` tensors."""

    eye = mx.eye(3, dtype=scalar.dtype).reshape((1,) * (scalar.ndim - 1) + (3, 3, 1))
    return scalar[..., None, None, :] * eye


def decompose_tensor(tensor: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Decompose ``(..., 3, 3, F)`` Cartesian tensors into ``(I, A, S)`` irreps.

    Args:
        tensor: Array of shape ``(..., 3, 3, F)``.

    Returns:
        Tuple ``(I, A, S)`` where ``I`` has shape ``(..., F)`` (isotropic trace
        mean) and ``A``, ``S`` have shape ``(..., 3, 3, F)`` (skew-symmetric and
        symmetric traceless parts).
    """

    skew = 0.5 * (tensor - mx.swapaxes(tensor, -3, -2))
    sym = tensor - skew
    iso = (tensor[..., 0, 0, :] + tensor[..., 1, 1, :] + tensor[..., 2, 2, :]) / 3.0
    sym_traceless = sym - _i_to_tensor(iso)
    return iso, skew, sym_traceless


def compose_tensor(iso: mx.array, skew: mx.array, sym: mx.array) -> mx.array:
    """Compose ``(..., 3, 3, F)`` tensors from irreducible components.

    Args:
        iso: Scalar trace-mean component of shape ``(..., F)``.
        skew: Skew-symmetric component of shape ``(..., 3, 3, F)``.
        sym: Symmetric traceless component of shape ``(..., 3, 3, F)``.

    Returns:
        Recomposed Cartesian tensor of shape ``(..., 3, 3, F)``.
    """

    return _i_to_tensor(iso) + skew + sym


def vector_to_skewtensor(vector: mx.array) -> mx.array:
    """Map vector features ``(..., 3, F)`` to skew-symmetric ``(..., 3, 3, F)`` tensors.

    Args:
        vector: Array of shape ``(..., 3, F)``.

    Returns:
        Skew-symmetric tensor of shape ``(..., 3, 3, F)``.
    """

    vx = vector[..., 0, :]
    vy = vector[..., 1, :]
    vz = vector[..., 2, :]
    zero = mx.zeros_like(vx)
    row0 = mx.stack((zero, -vz, vy), axis=-2)
    row1 = mx.stack((vz, zero, -vx), axis=-2)
    row2 = mx.stack((-vy, vx, zero), axis=-2)
    return mx.stack((row0, row1, row2), axis=-3)


def skewtensor_to_vector(tensor: mx.array) -> mx.array:
    """Extract vector features ``(..., 3, F)`` from skew-symmetric tensors.

    Args:
        tensor: Array of shape ``(..., 3, 3, F)``.

    Returns:
        Vector array of shape ``(..., 3, F)``.
    """

    return 0.5 * mx.stack(
        (
            tensor[..., 2, 1, :] - tensor[..., 1, 2, :],
            tensor[..., 0, 2, :] - tensor[..., 2, 0, :],
            tensor[..., 1, 0, :] - tensor[..., 0, 1, :],
        ),
        axis=-2,
    )


def outer_to_symtensor(tensor: mx.array) -> mx.array:
    """Project ``(..., 3, 3, F)`` tensors onto the symmetric traceless subspace.

    Args:
        tensor: Array of shape ``(..., 3, 3, F)``.

    Returns:
        Symmetric traceless tensor of shape ``(..., 3, 3, F)``.
    """

    sym = 0.5 * (tensor + mx.swapaxes(tensor, -3, -2))
    iso = (tensor[..., 0, 0, :] + tensor[..., 1, 1, :] + tensor[..., 2, 2, :]) / 3.0
    return sym - _i_to_tensor(iso)


def tensor_norm(tensor: mx.array) -> mx.array:
    """Compute squared Frobenius norm over the ``3 x 3`` axes.

    Args:
        tensor: Array of shape ``(..., 3, 3, F)``.

    Returns:
        Squared Frobenius norm of shape ``(..., F)``.
    """

    return mx.sum(tensor * tensor, axis=(-3, -2))


def tensor_matmul_so3(y: mx.array, msg: mx.array) -> mx.array:
    """Contract two ``(..., 3, 3, F)`` tensors along their ``3 x 3`` axes.

    Unrolls the length-3 inner product elementwise directly on ``(..., 3, 3, F)``
    to avoid layout permutes and lower-precision matrix-multiply kernels.

    Args:
        y: Left tensor of shape ``(..., 3, 3, F)``.
        msg: Right tensor of shape ``(..., 3, 3, F)``.

    Returns:
        Elementwise per-channel product ``y @ msg`` of shape ``(..., 3, 3, F)``.
    """

    return (
        y[..., :, 0:1, :] * msg[..., 0:1, :, :]
        + y[..., :, 1:2, :] * msg[..., 1:2, :, :]
        + y[..., :, 2:3, :] * msg[..., 2:3, :, :]
    )


def tensor_matmul_o3(y: mx.array, msg: mx.array) -> mx.array:
    """Compute symmetric ``O(3)`` tensor contraction ``msg @ y + y @ msg``.

    Args:
        y: Left tensor of shape ``(..., 3, 3, F)``.
        msg: Right tensor of shape ``(..., 3, 3, F)``.

    Returns:
        Symmetric product of shape ``(..., 3, 3, F)``.
    """

    return tensor_matmul_so3(msg, y) + tensor_matmul_so3(y, msg)


def cosine_cutoff(
    distances: mx.array,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
) -> mx.array:
    """Evaluate the smooth TensorNet cosine cutoff envelope.

    Args:
        distances: Pairwise distances of arbitrary shape.
        cutoff_lower: Lower cutoff radius. Defaults to ``0.0``.
        cutoff_upper: Upper cutoff radius. Defaults to ``5.0``.

    Returns:
        Envelope values matching ``distances.shape``.
    """

    if cutoff_lower > 0.0:
        phase = math.pi * (2.0 * (distances - cutoff_lower) / (cutoff_upper - cutoff_lower) + 1.0)
        envelope = 0.5 * (mx.cos(phase) + 1.0)
        mask = (distances < cutoff_upper) & (distances > cutoff_lower)
        return envelope * mask.astype(distances.dtype)
    envelope = 0.5 * (mx.cos(distances * (math.pi / cutoff_upper)) + 1.0)
    mask = distances < cutoff_upper
    return envelope * mask.astype(distances.dtype)


def exp_normal_smearing(
    distances: mx.array,
    means: mx.array,
    betas: mx.array,
    cutoff_lower: float = 0.0,
    cutoff_upper: float = 5.0,
) -> mx.array:
    """Evaluate PhysNet/TensorNet exponential-normal radial basis functions.

    Matches upstream ``ExpNormalSmearing`` by always applying
    ``cosine_cutoff(distances, 0.0, cutoff_upper)`` as the envelope.

    Args:
        distances: Pairwise distances of shape ``(...)``.
        means: Basis center positions of shape ``(num_rbf,)``.
        betas: Basis inverse-width coefficients of shape ``(num_rbf,)``.
        cutoff_lower: Lower cutoff parameter used in ``alpha`` and exponent shift.
        cutoff_upper: Upper cutoff radius.

    Returns:
        Radial basis expansion of shape ``(*distances.shape, num_rbf)``.
    """

    alpha = 5.0 / (cutoff_upper - cutoff_lower)
    env = cosine_cutoff(distances, 0.0, cutoff_upper)[..., None]
    diff = mx.exp(alpha * (-distances[..., None] + cutoff_lower)) - means
    return env * mx.exp(-betas * (diff * diff))


def coulomb_damping(distances: mx.array, rc: float = 4.6) -> mx.array:
    """Evaluate the AIMNet2 short-range Coulomb damping factor ``1 - fc(r)``.

    Args:
        distances: Pairwise distances of arbitrary shape.
        rc: Damping cutoff radius in Angstrom. Defaults to ``4.6``.

    Returns:
        Damping values in ``[0, 1]`` matching ``distances.shape``.
    """

    inside = distances < rc
    scaled = mx.where(inside, distances / rc, mx.zeros_like(distances))
    # Clamp strictly below 1 so exp(-1 / (1 - u^2)) underflows cleanly to 0 in FP32
    # without producing infinite backward derivatives at r >= rc.
    u = mx.clip(scaled, 0.0, 1.0 - 1.0e-4)
    fc = mx.exp(-1.0 / (1.0 - u * u)) / _INV_E
    return 1.0 - mx.where(inside, fc, mx.zeros_like(distances))


def charge_equilibrate(
    old_charges: mx.array,
    f: mx.array,
    total_charge: mx.array | float = 0.0,
    *,
    atom_mask: mx.array | None = None,
    eps: float = 1.0e-6,
) -> mx.array:
    """Apply AIMNet2-style neutral charge equilibration per molecule.

    Args:
        old_charges: Raw predicted charges of shape ``(N, Q)`` or ``(B, N, Q)``.
        f: Raw charge-redistribution weights of matching shape.
        total_charge: Target total charge per molecule. Scalar for single input
            or shape ``(B,)`` (or broadcastable scalar) for batched input.
        atom_mask: Optional boolean mask of valid atoms, shape ``(N,)`` or ``(B, N)``.
        eps: Denominator stabilizer matching upstream ``1.0e-6``.

    Returns:
        Equilibrated charges matching ``old_charges.shape``.
    """

    single = old_charges.ndim == 2
    if not single and old_charges.ndim != 3:
        raise ValueError("old_charges must have shape (N, Q) or (B, N, Q)")
    if f.shape != old_charges.shape:
        raise ValueError("f must have the same shape as old_charges")

    q_in = old_charges[None, ...] if single else old_charges
    f_in = f[None, ...] if single else f
    batch_size = q_in.shape[0]
    dtype = q_in.dtype

    if atom_mask is not None:
        mask_arr = atom_mask[None, ...] if single else atom_mask
        mask_f = mask_arr.astype(dtype)[..., None]
        q_in = q_in * mask_f
        f_in = f_in * mask_f
    else:
        mask_f = None

    if isinstance(total_charge, mx.array):
        q_target = total_charge.astype(dtype)
    else:
        q_target = mx.array(total_charge, dtype=dtype)
    if q_target.ndim == 0:
        q_target = mx.broadcast_to(q_target, (batch_size,))
    elif q_target.shape != (batch_size,):
        raise ValueError(f"total_charge must be scalar or shape ({batch_size},)")

    f_u = f_in * f_in
    f_sum = mx.sum(f_u, axis=1, keepdims=True) + eps
    q_sum = mx.sum(q_in, axis=1, keepdims=True)
    dq = q_target[:, None, None] - q_sum
    out = q_in + (f_u / f_sum) * dq
    if mask_f is not None:
        out = out * mask_f
    return out[0] if single else out


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _mish(x: mx.array) -> mx.array:
    return x * mx.tanh(mx.logaddexp(0.0, x))


_ACTIVATIONS = {
    "silu": _silu,
    "swish": _silu,
    "tanh": mx.tanh,
    "sigmoid": mx.sigmoid,
    "mish": _mish,
}


def _layer_norm(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps: float = 1.0e-5,
) -> mx.array:
    mean = mx.mean(x, axis=-1, keepdims=True)
    diff = x - mean
    var = mx.mean(diff * diff, axis=-1, keepdims=True)
    return diff * mx.rsqrt(var + eps) * weight + bias


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    y = linear_fp32(x, weight)
    return y if bias is None else y + bias


def _mlp(x: mx.array, layers: tuple[_LinearWeights, ...], activation: str) -> mx.array:
    act = _ACTIVATIONS[activation]
    h = x
    for idx, layer in enumerate(layers):
        h = _linear(h, layer.weight, layer.bias)
        if idx < len(layers) - 1:
            h = act(h)
    return h


def _pairwise_geometry(
    positions: mx.array,
    atom_mask: mx.array,
    cutoff_lower: float,
    cutoff_upper: float,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Build NaN-safe dense pairwise vectors, distances, inverses, and masks.

    Uses upstream sign convention ``edge_vec[b, i, j] = pos[b, i] - pos[b, j]``
    where axis 1 is the receiving node ``src = i`` and axis 2 is ``dst = j``.
    """

    n_atoms = positions.shape[1]
    pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
    eye = mx.eye(n_atoms, dtype=mx.bool_)[None, :, :]
    nonzero_mask = pair_mask & ~eye

    edge_vec = positions[:, :, None, :] - positions[:, None, :, :]
    safe_vec = mx.where(nonzero_mask[..., None], edge_vec, 0.0)
    sq_dist = mx.sum(safe_vec * safe_vec, axis=-1)

    # Mask non-positive entries before sqrt and 1/r so padded or coincident pairs
    # have zero gradient and never emit NaN in forward or backward passes.
    positive_mask = nonzero_mask & (sq_dist > 0.0)
    safe_sq = mx.where(positive_mask, sq_dist, 1.0)
    dist_nz = mx.sqrt(safe_sq)
    edge_weight = mx.where(positive_mask, dist_nz, 0.0)
    inv_dist = mx.where(positive_mask, 1.0 / dist_nz, 0.0)
    edge_vec_norm = safe_vec * inv_dist[..., None]

    # Self-loops (i, i) for real atoms remain active when cutoff_lower == 0.
    is_self = eye & pair_mask
    edge_mask = pair_mask & (is_self | (edge_weight >= cutoff_lower)) & (edge_weight < cutoff_upper)
    return edge_weight, inv_dist, edge_vec_norm, edge_mask, positive_mask


def _endpoints(features: mx.array, edges: LocalEdges | None) -> tuple[mx.array, mx.array]:
    """Return receiver and sender channels in the same order as the radial features."""
    if edges is not None:
        return edges.gather(features, receiver=True), edges.gather(features)
    batch, atoms, width = features.shape
    shape = (batch, atoms, atoms, width)
    return (
        mx.broadcast_to(features[:, :, None, :], shape),
        mx.broadcast_to(features[:, None, :, :], shape),
    )


def _receiver_sum(values: mx.array, edges: LocalEdges | None) -> mx.array:
    return mx.sum(values, axis=2) if edges is None else edges.reduce(values)


def _tensor_embedding(
    weights: TensorNet2Weights,
    config: TensorNet2Config,
    atomic_numbers: mx.array,
    atom_mask: mx.array,
    edge_weight: mx.array,
    edge_vec_norm: mx.array,
    edge_attr: mx.array,
    edge_mask: mx.array,
    edges: LocalEdges | None = None,
) -> mx.array:
    emb_w = weights.embedding
    act = _ACTIVATIONS[config.activation]
    dtype = edge_attr.dtype
    batch_size, n_atoms = atomic_numbers.shape
    hidden = config.embedding_dimension

    z_safe = mx.where(atom_mask, atomic_numbers, 0)
    emb_z = emb_w.emb[z_safe]
    emb_src, emb_dst = _endpoints(emb_z, edges)
    zij = _linear(mx.concatenate((emb_src, emb_dst), axis=-1), emb_w.emb2.weight, emb_w.emb2.bias)

    dp1 = _linear(edge_attr, emb_w.distance_proj1.weight, emb_w.distance_proj1.bias)
    dp2 = _linear(edge_attr, emb_w.distance_proj2.weight, emb_w.distance_proj2.bias)
    dp3 = _linear(edge_attr, emb_w.distance_proj3.weight, emb_w.distance_proj3.bias)
    edge_env = cosine_cutoff(edge_weight, config.cutoff_lower, config.cutoff_upper)
    edge_env = edge_env * edge_mask.astype(dtype)
    czij = edge_env[..., None] * zij

    edge_processed = czij[..., None, :] * mx.stack((dp1, dp2, dp3), axis=-2)

    i_ij = edge_processed[..., 0, :]
    a_ij = edge_processed[..., 1, None, :] * edge_vec_norm[..., None]
    outer = edge_vec_norm[..., :, None] * edge_vec_norm[..., None, :]
    s_ij = edge_processed[..., 2, None, None, :] * outer[..., None]

    iso = _receiver_sum(i_ij, edges)
    a_vec = _receiver_sum(a_ij, edges)
    s_raw = _receiver_sum(s_ij, edges)
    skew = vector_to_skewtensor(a_vec)
    sym = outer_to_symtensor(s_raw)

    x = compose_tensor(iso, skew, sym)
    norm = _layer_norm(tensor_norm(x), emb_w.init_norm.weight, emb_w.init_norm.bias)
    for lin in emb_w.linears_scalar:
        norm = act(_linear(norm, lin.weight, lin.bias))
    norm = mx.reshape(norm, (batch_size, n_atoms, 3, hidden))

    iso = _linear(iso, emb_w.linears_tensor[0].weight) * norm[..., 0, :]
    skew = _linear(skew, emb_w.linears_tensor[1].weight) * norm[..., 1, None, None, :]
    sym = _linear(sym, emb_w.linears_tensor[2].weight) * norm[..., 2, None, None, :]
    x = compose_tensor(iso, skew, sym)
    return x * atom_mask[..., None, None, None].astype(dtype)


def _charge_predict(
    cp_w: _ChargePredictWeights,
    config: TensorNet2Config,
    x: mx.array,
    total_charge: mx.array,
    atom_mask: mx.array,
    previous: mx.array | None = None,
) -> mx.array:
    """Predict equilibrated charges, or a change that is added to ``previous`` first."""

    if config.is_resp:
        feat = tensor_norm(x)
    else:
        # ChargePredict uses raw isotropic I (not 3 * I^2 as in the final energy readout).
        iso, skew, sym = decompose_tensor(x)
        feat = mx.concatenate((iso, tensor_norm(skew), tensor_norm(sym)), axis=-1)
    normed = _layer_norm(feat, cp_w.q_norm.weight, cp_w.q_norm.bias)
    raw = _mlp(normed, cp_w.q_mlp, config.activation)
    q_dim = config.q_dim
    predicted = raw[..., :q_dim]
    return charge_equilibrate(
        predicted if previous is None else previous + predicted,
        raw[..., q_dim:],
        total_charge,
        atom_mask=atom_mask,
    )


def _interaction_layer(
    layer_w: _InteractionWeights,
    config: TensorNet2Config,
    x: mx.array,
    charges: mx.array,
    edge_weight: mx.array,
    edge_attr: mx.array,
    edge_mask: mx.array,
    atom_mask: mx.array,
    edges: LocalEdges | None = None,
) -> tuple[mx.array, mx.array]:
    """Return the updated features and the charge head input for the next charges."""

    act = _ACTIVATIONS[config.activation]
    dtype = x.dtype
    width = layer_w.linears_tensor[0].weight.shape[0]

    c_env = cosine_cutoff(edge_weight, config.cutoff_lower, config.cutoff_upper)
    c_env = c_env * edge_mask.astype(dtype)

    q_src, q_dst = _endpoints(charges, edges)
    x_edge = mx.concatenate((edge_attr, q_src, q_dst), axis=-1)
    # Upstream Interaction applies activation after every linear, including the final one.
    for lin in layer_w.linears_scalar:
        x_edge = act(_linear(x_edge, lin.weight, lin.bias))
    x_edge = mx.reshape(x_edge * c_env[..., None], (*edge_weight.shape, 3, width))

    x_norm = x / (tensor_norm(x) + 1.0)[..., None, None, :]
    iso, skew, sym = decompose_tensor(x_norm)
    iso = _linear(iso, layer_w.linears_tensor[0].weight)
    skew = _linear(skew, layer_w.linears_tensor[1].weight)
    sym = _linear(sym, layer_w.linears_tensor[2].weight)
    y = compose_tensor(iso, skew, sym)

    a_vec = skewtensor_to_vector(skew)
    f0 = x_edge[..., 0, :]
    f1 = x_edge[..., 1, None, :]
    f2 = x_edge[..., 2, None, None, :]

    def message(factor: mx.array, features: mx.array) -> mx.array:
        source = features[:, None] if edges is None else edges.gather(features)
        return _receiver_sum(factor * source, edges)

    i_m = message(f0, iso)
    a_vec_m = message(f1, a_vec)
    s_m = message(f2, sym)
    a_m = vector_to_skewtensor(a_vec_m)
    msg = compose_tensor(i_m, a_m, s_m)

    if config.equivariance_invariance_group == "O(3)":
        contracted = tensor_matmul_o3(y, msg)
    else:
        contracted = 2.0 * tensor_matmul_so3(y, msg)

    iso, skew, sym = decompose_tensor(contracted)
    norm_p1 = tensor_norm(contracted) + 1.0
    iso = _linear(iso / norm_p1, layer_w.linears_tensor[3].weight)
    skew = _linear(skew / norm_p1[..., None, None, :], layer_w.linears_tensor[4].weight)
    sym = _linear(sym / norm_p1[..., None, None, :], layer_w.linears_tensor[5].weight)
    dx = compose_tensor(iso, skew, sym)
    mask_f = atom_mask[..., None, None, None].astype(dtype)
    # Upstream overwrites X = X / (tensor_norm(X) + 1) before the residual update.
    if config.is_resp:
        change = (dx + tensor_matmul_so3(dx, dx)) * mask_f
        return x_norm * mask_f + change, change
    x_out = (x_norm + dx + tensor_matmul_so3(dx, dx)) * mask_f
    return x_out, x_out


def _coulomb_per_atom(
    qweights: mx.array,
    config: TensorNet2Config,
    charges: mx.array,
    edge_weight: mx.array,
    inv_dist: mx.array,
    positive_mask: mx.array,
    coulomb_cutoff: float | None,
) -> mx.array:
    """Compute per-atom weighted damped Coulomb energy in eV.

    Sums over all ordered pairs ``i != j`` using ``_factor = 0.5 * k_e``, which
    matches upstream adding ``_factor * e_ij`` to both endpoints of each unique
    pair ``i < j``.

    The distance kernel does not depend on the charge channel. The channels are therefore
    contracted first, and every pair array has the shape ``(B, N, N)``.
    """

    fc = coulomb_damping(edge_weight, config.coulomb_damping_cutoff)
    if coulomb_cutoff is None:
        coul_mask = positive_mask
        pair_kernel = inv_dist
    else:
        rc = float(coulomb_cutoff)
        eps = float(config.coulomb_epsilon_solvent)
        k_rf = (1.0 / (rc * rc * rc)) * (eps - 1.0) / (2.0 * eps + 1.0)
        c_rf = (1.0 / rc) * (3.0 * eps) / (2.0 * eps + 1.0)
        coul_mask = positive_mask & (edge_weight < rc)
        pair_kernel = inv_dist + k_rf * (edge_weight * edge_weight) - c_rf

    weighted = charges * (qweights / mx.sum(qweights))
    q_pair = matmul_fp32(weighted, charges.swapaxes(1, 2))
    scale = (fc * pair_kernel) * coul_mask.astype(charges.dtype)
    return mx.sum((_COULOMB_HALF_HARTREE_BOHR_EV_A * scale) * q_pair, axis=2)


def _zbl_per_atom(
    atomic_numbers: mx.array,
    edge_weight: mx.array,
    inv_dist: mx.array,
    positive_mask: mx.array,
) -> mx.array:
    """Compute the per-atom ZBL repulsion exactly as the released RESP code does.

    The formula works in atomic units, so the result is in Hartree and the cutoff of 5.0
    applies to a distance in Bohr. The term ends at 2.646 Angstrom. The released code adds
    the result to an energy in eV without a conversion, and the model was trained that way.
    A conversion here would break the model.
    """

    z = atomic_numbers.astype(edge_weight.dtype)
    z_power = mx.power(z, 0.23)
    bohr = edge_weight * _ANGSTROM_TO_BOHR
    reduced = bohr * ((z_power[:, :, None] + z_power[:, None, :]) / 0.8853)
    screening = sum(
        coefficient * mx.exp(-exponent * reduced)
        for coefficient, exponent in zip(_ZBL_COEFFICIENTS, _ZBL_EXPONENTS, strict=True)
    )
    cutoff = 0.5 * (mx.cos(bohr * (math.pi / _ZBL_CUTOFF)) + 1.0)
    active = (positive_mask & (bohr < _ZBL_CUTOFF)).astype(edge_weight.dtype)
    pair = z[:, :, None] * z[:, None, :] * (inv_dist / _ANGSTROM_TO_BOHR) * cutoff * screening
    return 0.5 * mx.sum(pair * active, axis=2)


def _forward_interaction_and_charges(
    weights: TensorNet2Weights,
    config: TensorNet2Config,
    atomic_numbers: mx.array,
    positions: mx.array,
    total_charge: mx.array,
    atom_mask: mx.array,
    coulomb_cutoff: float | None,
    energy_scale: float,
    *,
    local: bool = False,
    forces: bool = False,
) -> tuple[mx.array, mx.array]:
    """Keep physical pairs complete and optionally pack the learned interactions."""

    edge_weight, inv_dist, edge_vec_norm, edge_mask, positive_mask = _pairwise_geometry(
        positions, atom_mask, config.cutoff_lower, config.cutoff_upper
    )
    edges = None
    neural_distances = edge_weight
    if local:
        edges = compact_edges(edge_mask)
        count = edge_mask.size if edges is None else edges.pairs.size
        _admit_inference(config, positions.shape, forces=forces, local_count=count)
        if edges is not None:
            if count == 0:
                # Every real atom has a self loop, so every site is padding.
                channels = config.q_dim * (config.num_layers + 1)
                return mx.zeros(positions.shape[:1]), mx.zeros((*positions.shape[:2], channels))
            neural_distances = edges.select(edge_weight)
            edge_vec_norm = edges.select(edge_vec_norm)
            edge_mask = edges.select(edge_mask)
    edge_attr = exp_normal_smearing(
        neural_distances,
        weights.rbf_means,
        weights.rbf_betas,
        cutoff_lower=config.cutoff_lower,
        cutoff_upper=config.cutoff_upper,
    )
    edge_attr = edge_attr * edge_mask[..., None].astype(edge_attr.dtype)

    x = _tensor_embedding(
        weights, config, atomic_numbers, atom_mask, neural_distances, edge_vec_norm,
        edge_attr, edge_mask, edges,
    )

    charges_0 = _charge_predict(weights.charge_predict_0, config, x, total_charge, atom_mask)
    charge_list = [charges_0]
    old_charges = charges_0

    for layer_w, cp_w in zip(weights.layers, weights.charge_predicts, strict=True):
        x, charge_input = _interaction_layer(
            layer_w, config, x, old_charges, neural_distances, edge_attr,
            edge_mask, atom_mask, edges,
        )
        new_charges = _charge_predict(
            cp_w,
            config,
            charge_input,
            total_charge,
            atom_mask,
            previous=old_charges if config.is_resp else None,
        )
        charge_list.append(new_charges)
        old_charges = new_charges

    charges = mx.concatenate(charge_list, axis=-1)

    iso, skew, sym = decompose_tensor(x)
    feat = mx.concatenate((3.0 * (iso * iso), tensor_norm(skew), tensor_norm(sym)), axis=-1)
    feat = _layer_norm(feat, weights.out_norm.weight, weights.out_norm.bias)
    feat = _ACTIVATIONS[config.activation](
        _linear(feat, weights.linear.weight, weights.linear.bias)
    )
    e_short = _mlp(feat, weights.output_network, config.activation)[..., 0]
    e_pair = _coulomb_per_atom(
        weights.qweights, config, charges, edge_weight, inv_dist, positive_mask, coulomb_cutoff
    )

    if config.is_resp:
        z_safe = mx.where(atom_mask, atomic_numbers, 0)
        e_pair = e_pair + _zbl_per_atom(z_safe, edge_weight, inv_dist, positive_mask)

    mask_f = atom_mask.astype(e_short.dtype)
    # Upstream order: scale per atom by std, apply atomwise priors, reduce, then add mean once.
    e_atom = (e_short + e_pair) * config.effective_std * mask_f
    if config.reduce_op in ("sum", "add"):
        e_mol = mx.sum(e_atom, axis=1)
    else:
        n_valid = mx.maximum(mx.sum(mask_f, axis=1), 1.0)
        e_mol = mx.sum(e_atom, axis=1) / n_valid
    return e_mol * energy_scale, charges


def _compute_energy_ref_f64(
    weights: TensorNet2Weights,
    config: TensorNet2Config,
    z_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    remove_ref_energy: bool,
    energy_scale: float,
    batched: bool,
) -> np.ndarray:
    """Compute per-molecule reference energy in ``float64`` NumPy."""

    batch_size = z_np.shape[0]
    if remove_ref_energy or weights.atomref_f64 is None:
        atom_ref_sum = np.zeros(batch_size, dtype=np.float64)
    else:
        table = weights.atomref_f64
        safe_z = np.where(mask_np, z_np, 0)
        if np.any(safe_z >= table.shape[0]):
            bad = sorted(set(int(v) for v in safe_z[mask_np & (safe_z >= table.shape[0])]))
            raise ValueError(
                f"Atomic numbers {bad} exceed atomref table size {table.shape[0]}"
            )
        per_atom = np.where(mask_np, table[safe_z], 0.0)
        if config.reduce_op in ("sum", "add"):
            atom_ref_sum = np.sum(per_atom, axis=1, dtype=np.float64)
        else:
            n_valid = np.maximum(np.sum(mask_np, axis=1, dtype=np.float64), 1.0)
            atom_ref_sum = np.sum(per_atom, axis=1, dtype=np.float64) / n_valid

    ref = (atom_ref_sum + config.effective_mean) * float(energy_scale)
    return ref if batched else np.asarray(ref[0], dtype=np.float64)


def _resolve_coulomb_cutoff(
    config: TensorNet2Config,
    coulomb_cutoff: float | None | object,
) -> float | None:
    if coulomb_cutoff is _UNSET:
        return config.coulomb_cutoff
    if coulomb_cutoff is None:
        return None
    if isinstance(coulomb_cutoff, (bool, np.bool_)):
        raise ValueError("coulomb_cutoff must be None or a finite positive float")
    value = float(coulomb_cutoff)  # type: ignore[arg-type]
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("coulomb_cutoff must be None or a finite positive float")
    if config.is_resp:
        raise ValueError("AceFF-2-RESP-1 supports only coulomb_cutoff=None")
    return value


def _resolve_remove_ref_energy(
    config: TensorNet2Config,
    remove_ref_energy: bool | object,
) -> bool:
    if remove_ref_energy is _UNSET:
        return config.remove_ref_energy
    return bool(remove_ref_energy)


def _validate_energy_scale(energy_scale: float) -> float:
    if isinstance(energy_scale, (bool, np.bool_)):
        raise ValueError("energy_scale must be a finite positive float")
    value = float(energy_scale)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("energy_scale must be a finite positive float")
    return value


def _validate_nonperiodic_cell(cell: object | None, coulomb_cutoff: float | None) -> None:
    if cell is None:
        return
    if coulomb_cutoff is None:
        raise ValueError("PBC is not supported with coulomb_cutoff=None")
    raise ValueError("Nonperiodic TensorNet2 evaluation does not support cell != None")


def _validate_elements(
    config: TensorNet2Config,
    z_np: np.ndarray,
    mask_np: np.ndarray,
) -> None:
    active_z = z_np[mask_np]
    if active_z.size == 0:
        return
    if np.any((active_z < 1) | (active_z >= config.max_z)):
        bad = sorted(set(int(v) for v in active_z[(active_z < 1) | (active_z >= config.max_z)]))
        raise ValueError(f"Atomic numbers {bad} out of valid range [1, {config.max_z - 1}]")
    if config.supported_elements is not None:
        allowed = set(config.supported_elements)
        unsupported = sorted(set(int(v) for v in active_z) - allowed)
        if unsupported:
            raise ValueError(
                f"Unsupported atomic numbers {unsupported}; "
                f"model supports {list(config.supported_elements)}"
            )


def _validate_total_charges(config: TensorNet2Config, q_np: np.ndarray) -> None:
    if not np.all(np.isfinite(q_np)):
        raise ValueError("total_charge must be finite")
    if config.supported_total_charges is None:
        return
    allowed = set(config.supported_total_charges)
    for val in q_np.reshape(-1):
        rounded = int(round(float(val)))
        if abs(float(val) - rounded) > 1.0e-6 or rounded not in allowed:
            raise ValueError(
                f"Unsupported total_charge {float(val)!r}; "
                f"model supports {list(config.supported_total_charges)}"
            )


def _prepare_inputs(
    config: TensorNet2Config,
    atomic_numbers: mx.array | np.ndarray | Sequence[int],
    positions: mx.array | np.ndarray,
    total_charge: float | int | mx.array | np.ndarray | Sequence[float] | None,
    atom_mask: mx.array | np.ndarray | None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, np.ndarray, np.ndarray, bool]:
    pos_mx = as_mx_array(positions, dtype=mx.float32)
    if pos_mx.ndim == 2 and pos_mx.shape[1] == 3:
        batched = False
        pos_b = pos_mx[None, ...]
    elif pos_mx.ndim == 3 and pos_mx.shape[2] == 3:
        batched = True
        pos_b = pos_mx
    else:
        raise ValueError("positions must have shape (N, 3) or (B, N, 3)")
    batch_size, n_atoms, _ = pos_b.shape
    if n_atoms == 0 or batch_size == 0:
        raise ValueError("positions must be non-empty")

    z_np = np.asarray(atomic_numbers)
    if not np.issubdtype(z_np.dtype, np.integer):
        raise ValueError("atomic_numbers must contain integers")
    if not batched:
        if z_np.shape != (n_atoms,):
            raise ValueError(f"atomic_numbers must have shape ({n_atoms},), got {z_np.shape}")
        z_np_b = z_np[None, :]
    else:
        if z_np.shape != (batch_size, n_atoms):
            raise ValueError(
                f"atomic_numbers must have shape ({batch_size}, {n_atoms}), got {z_np.shape}"
            )
        z_np_b = z_np

    if atom_mask is None:
        mask_np_b = np.ones((batch_size, n_atoms), dtype=bool)
    else:
        mask_np_b = np.asarray(atom_mask, dtype=bool)
        if not batched:
            if mask_np_b.shape != (n_atoms,):
                raise ValueError(f"atom_mask must have shape ({n_atoms},), got {mask_np_b.shape}")
            mask_np_b = mask_np_b[None, :]
        elif mask_np_b.shape != (batch_size, n_atoms):
            raise ValueError(
                f"atom_mask must have shape ({batch_size}, {n_atoms}), got {mask_np_b.shape}"
            )

    # Validate active values at their original width. An invalid 64-bit
    # atomic number must not wrap to a supported species on the device.
    _validate_elements(config, z_np_b, mask_np_b)
    z_np_b = np.where(mask_np_b, z_np_b, 0).astype(np.int32, copy=False)

    if total_charge is None:
        q_np_b = np.zeros((batch_size,), dtype=np.float32)
    else:
        q_np = np.asarray(total_charge, dtype=np.float32)
        if q_np.ndim == 0:
            q_np_b = np.full((batch_size,), float(q_np), dtype=np.float32)
        elif q_np.shape == (batch_size,):
            q_np_b = q_np
        else:
            raise ValueError(f"total_charge must be scalar or shape ({batch_size},)")
    _validate_total_charges(config, q_np_b)

    z_mx = as_mx_array(z_np_b, dtype=mx.int32)
    mask_mx = as_mx_array(mask_np_b, dtype=mx.bool_)
    q_mx = as_mx_array(q_np_b, dtype=mx.float32)
    return z_mx, pos_b, q_mx, mask_mx, z_np_b, mask_np_b, batched


# In units of FP32 values per padded directed pair. Count pair vectors,
# distances, masks and their safe intermediates, then prefix, permutation,
# batch offsets and both endpoint indices for eager compaction.
_PAIR_GEOMETRY = 24
_PAIR_COMPACTION = 16


def _admit_inference(
    config: TensorNet2Config,
    shape: tuple[int, ...],
    *,
    forces: bool = False,
    local_count: int | None = None,
) -> None:
    """Reserve dense physics, per-atom tensors and the actual neural pair workspace."""
    batch, atoms = shape[:2]
    pairs = batch * atoms * atoms
    edges = pairs if local_count is None else local_count
    hidden = config.embedding_dimension
    steps = config.num_layers + 1
    charges = config.q_dim * steps
    # Compaction never shrinks physical arrays. Include damping, reaction
    # field and ZBL. Four more arrays hold the charge products summed over
    # all channels, their contiguous form, the scaled kernel and the energies.
    setup = _PAIR_GEOMETRY + (_PAIR_COMPACTION if local_count is not None else 0)
    physical = pairs * (setup + 16 + (24 if config.is_resp else 0) + 4)

    # Allow concurrently queued layers, even for inference without a tape.
    # The RESP message widths can differ, including from the atom width.
    widths = sum(config.mp_dim) if config.is_resp else hidden * config.num_layers
    atom_work = batch * atoms * (
        9 * (16 * hidden * steps + 12 * widths)  # Cartesian tensors and contractions
        # Charge prediction, then the weighted and transposed Coulomb operands.
        + (8 + 4) * charges + hidden * (config.output_mlp_num_layers + 2)
    )
    # Embedding: endpoint concatenation and projection, three radial
    # projections with bias, envelope, stacked and scaled features, vector
    # and outer product. Local gathers materialize two additional endpoints.
    packed = edges < pairs
    embedding = (2 + 2 + 6 + 1 + 3 + 3 + 3 + 9 + (2 if packed else 0)) * hidden
    # Each message MLP has widths w, 2w, 3w. Include matmul, bias, and up
    # to three activation arrays (Mish), then the gated features and the
    # 1 + 3 + 9 products. Packed senders also need gathered copies.
    components = 1 + 3 + 9
    messages = (5 * (1 + 2 + 3) + 3 + components * (2 if packed else 1)) * widths
    radial = 8 * config.num_rbf + config.num_layers * (config.num_rbf + 4 * config.q_dim)
    total = physical + atom_work + edges * (radial + embedding + messages)
    if forces:
        # Adjoint arrays can overlap their primals. Both operands of each
        # Cartesian product receive a gradient before the reduced scatter.
        total = 2 * total + edges * components * (hidden + widths)
    _TENSORNET_ADMISSION.check(4 * total)


def _validate_neural_pairs(neural_pairs: _NeuralPairs) -> None:
    if not isinstance(neural_pairs, str) or neural_pairs not in ("dense", "local"):
        raise ValueError("neural_pairs must be 'dense' or 'local'")


def _prepare_forward(
    config: TensorNet2Config, shape: tuple[int, ...], neural_pairs: _NeuralPairs, *, forces: bool
) -> Callable[..., tuple[mx.array, mx.array]]:
    """Preflight before any pair allocation, including the local count probe."""
    _validate_neural_pairs(neural_pairs)
    if neural_pairs == "dense":
        _admit_inference(config, shape, forces=forces)
        return _forward_interaction_and_charges
    batch, atoms = shape[:2]
    pairs = batch * atoms * atoms
    if pairs > np.iinfo(np.int32).max:
        raise ValueError("local TensorNet2 pair indices exceed int32 capacity")
    # The scan runs before we know the active count. Its geometry, predicates
    # and index scratch are also covered by the joint check in the forward pass.
    _TENSORNET_ADMISSION.check(4 * (_PAIR_GEOMETRY + _PAIR_COMPACTION) * pairs)
    return partial(_forward_interaction_and_charges, local=True, forces=forces)


def tensornet2_energy(
    weights: TensorNet2Weights,
    config: TensorNet2Config,
    atomic_numbers: mx.array | np.ndarray | Sequence[int],
    positions: mx.array | np.ndarray,
    *,
    total_charge: float | int | mx.array | np.ndarray | Sequence[float] | None = None,
    atom_mask: mx.array | np.ndarray | None = None,
    coulomb_cutoff: float | None | object = _UNSET,
    remove_ref_energy: bool | object = _UNSET,
    energy_scale: float = 1.0,
    cell: object | None = None,
    neural_pairs: _NeuralPairs = "dense",
) -> TensorNet2Output:
    """Evaluate TensorNet2 energy and equilibrated partial charges.

    Args:
        weights: Validated ``TensorNet2Weights`` bundle.
        config: Validated ``TensorNet2Config``.
        atomic_numbers: Integer atomic numbers of shape ``(N,)`` or ``(B, N)``.
        positions: Cartesian coordinates in Angstrom, shape ``(N, 3)`` or ``(B, N, 3)``.
        total_charge: Optional net molecular charge (scalar or shape ``(B,)``).
            Defaults to zero.
        atom_mask: Optional boolean mask of real atoms, shape ``(N,)`` or ``(B, N)``.
        coulomb_cutoff: Optional override for reaction-field cutoff. Pass ``None``
            explicitly for gas-phase all-pairs Coulomb. Defaults to ``config.coulomb_cutoff``.
        remove_ref_energy: Optional override controlling whether ``atomref[Z]`` is
            omitted from ``energy_ref_f64``. Defaults to ``config.remove_ref_energy``.
        energy_scale: Positive multiplicative unit scale. Defaults to ``1.0`` (eV).
        cell: Periodic cell placeholder. Nonperiodic evaluation rejects non-``None``.
        neural_pairs: Use ``"local"`` to project only active directed edges in eager
            evaluation. This reads one count per call. The default ``"dense"``
            keeps fixed shapes. Both use the same physical pair interactions.

    Returns:
        ``TensorNet2Output`` containing FP32 interaction energy, FP64 reference
        energy, and concatenated equilibrated charges.
    """

    eff_cutoff = _resolve_coulomb_cutoff(config, coulomb_cutoff)
    eff_remove_ref = _resolve_remove_ref_energy(config, remove_ref_energy)
    eff_scale = _validate_energy_scale(energy_scale)
    _validate_nonperiodic_cell(cell, eff_cutoff)

    z_mx, pos_b, q_mx, mask_mx, z_np_b, mask_np_b, batched = _prepare_inputs(
        config, atomic_numbers, positions, total_charge, atom_mask
    )
    forward = _prepare_forward(config, pos_b.shape, neural_pairs, forces=False)
    e_int_b, charges_b = forward(
        weights, config, z_mx, pos_b, q_mx, mask_mx, eff_cutoff, eff_scale
    )
    e_ref_f64 = _compute_energy_ref_f64(
        weights,
        config,
        z_np_b,
        mask_np_b,
        remove_ref_energy=eff_remove_ref,
        energy_scale=eff_scale,
        batched=batched,
    )
    if batched:
        return TensorNet2Output(
            energy_interaction=e_int_b,
            energy_ref_f64=e_ref_f64,
            charges=charges_b,
            q_dim=config.q_dim,
        )
    return TensorNet2Output(
        energy_interaction=e_int_b[0],
        energy_ref_f64=e_ref_f64,
        charges=charges_b[0],
        q_dim=config.q_dim,
    )


def tensornet2_energy_forces(
    weights: TensorNet2Weights,
    config: TensorNet2Config,
    atomic_numbers: mx.array | np.ndarray | Sequence[int],
    positions: mx.array | np.ndarray,
    *,
    total_charge: float | int | mx.array | np.ndarray | Sequence[float] | None = None,
    atom_mask: mx.array | np.ndarray | None = None,
    coulomb_cutoff: float | None | object = _UNSET,
    remove_ref_energy: bool | object = _UNSET,
    energy_scale: float = 1.0,
    cell: object | None = None,
    charge_cotangent: mx.array | np.ndarray | None = None,
    neural_pairs: _NeuralPairs = "dense",
) -> tuple[TensorNet2Output, mx.array]:
    """Evaluate TensorNet2 energy, charges, and conservative forces.

    Differentiates ``sum(energy_interaction)`` with respect to coordinates via
    ``mx.value_and_grad`` so the full charge-equilibration chain rule
    ``-(dq/dR)^T (dE/dq)`` is included automatically.

    An external energy that depends on the final charges adds a force through ``dq/dR``.
    Pass its derivative as ``charge_cotangent`` to get both forces from one backward pass.

    Args:
        weights: Validated ``TensorNet2Weights`` bundle.
        config: Validated ``TensorNet2Config``.
        atomic_numbers: Integer atomic numbers of shape ``(N,)`` or ``(B, N)``.
        positions: Cartesian coordinates in Angstrom, shape ``(N, 3)`` or ``(B, N, 3)``.
        total_charge: Optional net molecular charge (scalar or shape ``(B,)``).
            Defaults to zero.
        atom_mask: Optional boolean mask of real atoms, shape ``(N,)`` or ``(B, N)``.
        coulomb_cutoff: Optional override for reaction-field cutoff. Pass ``None``
            explicitly for gas-phase all-pairs Coulomb. Defaults to ``config.coulomb_cutoff``.
        remove_ref_energy: Optional override controlling whether ``atomref[Z]`` is
            omitted from ``energy_ref_f64``. Defaults to ``config.remove_ref_energy``.
        energy_scale: Positive multiplicative unit scale. Defaults to ``1.0`` (eV).
        cell: Periodic cell placeholder. Nonperiodic evaluation rejects non-``None``.
        charge_cotangent: Optional derivative ``phi`` of an external energy with respect
            to the final charges, shape ``(N,)`` or ``(B, N)``. It uses the energy unit
            after ``energy_scale`` and is held constant. The forces then include
            ``-(dq/dR)^T phi``, while the returned energy does not include the external
            energy. This needs a model with one charge channel.
        neural_pairs: Use ``"local"`` to project only active directed edges in eager
            evaluation. This reads one count per call. The default ``"dense"``
            keeps fixed shapes. Both differentiate the complete charge response.

    Returns:
        Tuple ``(output, forces)`` where ``forces`` matches ``positions.shape``.
    """

    eff_cutoff = _resolve_coulomb_cutoff(config, coulomb_cutoff)
    eff_remove_ref = _resolve_remove_ref_energy(config, remove_ref_energy)
    eff_scale = _validate_energy_scale(energy_scale)
    _validate_nonperiodic_cell(cell, eff_cutoff)

    z_mx, pos_b, q_mx, mask_mx, z_np_b, mask_np_b, batched = _prepare_inputs(
        config, atomic_numbers, positions, total_charge, atom_mask
    )

    phi = None
    if charge_cotangent is not None:
        if config.q_dim != 1:
            raise ValueError("charge_cotangent needs a model with one charge channel")
        phi = as_mx_array(charge_cotangent, dtype=mx.float32)
        if phi.shape != (pos_b.shape[:2] if batched else (pos_b.shape[1],)):
            raise ValueError(
                f"charge_cotangent must have one value for each atom, got {tuple(phi.shape)}"
            )
        phi = mx.stop_gradient(mx.where(mask_mx, phi if batched else phi[None], 0.0))

    forward = _prepare_forward(config, pos_b.shape, neural_pairs, forces=True)

    def _energy_sum_and_aux(pos: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        e_mol, charges = forward(
            weights, config, z_mx, pos, q_mx, mask_mx, eff_cutoff, eff_scale
        )
        total = mx.sum(e_mol)
        if phi is not None:
            total = total + mx.sum(phi * charges[..., -1])
        return total, (e_mol, charges)

    (_, (e_int_b, charges_b)), grad_pos = mx.value_and_grad(_energy_sum_and_aux, argnums=0)(pos_b)
    forces_b = -grad_pos * mask_mx[..., None].astype(grad_pos.dtype)

    e_ref_f64 = _compute_energy_ref_f64(
        weights,
        config,
        z_np_b,
        mask_np_b,
        remove_ref_energy=eff_remove_ref,
        energy_scale=eff_scale,
        batched=batched,
    )
    if batched:
        output = TensorNet2Output(
            energy_interaction=e_int_b,
            energy_ref_f64=e_ref_f64,
            charges=charges_b,
            q_dim=config.q_dim,
        )
        return output, forces_b

    output = TensorNet2Output(
        energy_interaction=e_int_b[0],
        energy_ref_f64=e_ref_f64,
        charges=charges_b[0],
        q_dim=config.q_dim,
    )
    return output, forces_b[0]


class AceFFForceTerm:
    """Nonperiodic ``ForceTerm`` for AceFF-2.0 and AceFF-2-RESP-1.

    Virials, periodic cells, and NPT integration are intentionally unsupported
    for this milestone.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False

    def __init__(
        self,
        weights: TensorNet2Weights,
        config: TensorNet2Config,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        *,
        total_charge: float | int = 0.0,
        coulomb_cutoff: float | None | object = _UNSET,
        remove_ref_energy: bool | object = _UNSET,
        energy_scale: float = 1.0,
        name: str = "aceff",
        neural_pairs: _NeuralPairs = "dense",
    ) -> None:
        """Bind a TensorNet2 model to a fixed nonperiodic molecular composition.

        Args:
            weights: Validated ``TensorNet2Weights`` bundle.
            config: Validated ``TensorNet2Config``.
            atomic_numbers: 1D integer atomic numbers for the molecule.
            total_charge: Net scalar molecular charge. Defaults to ``0.0``.
            coulomb_cutoff: Optional override for reaction-field cutoff. Pass ``None``
                for gas-phase direct Coulomb. Defaults to ``config.coulomb_cutoff``.
            remove_ref_energy: Optional override omitting ``atomref[Z]`` from
                ``total_energy_f64``. Defaults to ``config.remove_ref_energy``.
            energy_scale: Positive multiplicative unit scale. Defaults to ``1.0`` (eV).
            name: Component label for diagnostics. Defaults to ``"aceff"``.
            neural_pairs: The default ``"dense"`` supports compilation. The eager
                ``"local"`` route rebuilds directed neural edges for each geometry
                and reads one count. Long-range Coulomb is unchanged.
        """

        _validate_neural_pairs(neural_pairs)
        z_np = np.asarray(atomic_numbers)
        if z_np.ndim != 1 or z_np.size == 0 or not np.issubdtype(z_np.dtype, np.integer):
            raise ValueError("atomic_numbers must be a nonempty 1D integer sequence")
        if isinstance(total_charge, (bool, np.bool_)):
            raise ValueError("total_charge must be a finite numeric scalar")

        eff_cutoff = _resolve_coulomb_cutoff(config, coulomb_cutoff)
        eff_remove_ref = _resolve_remove_ref_energy(config, remove_ref_energy)
        eff_scale = _validate_energy_scale(energy_scale)

        z_np_b = z_np[None, :]
        mask_np_b = np.ones((1, z_np.size), dtype=bool)
        _validate_elements(config, z_np_b, mask_np_b)
        z_np_b = z_np_b.astype(np.int32)

        q_np_b = np.asarray([float(total_charge)], dtype=np.float32)
        _validate_total_charges(config, q_np_b)

        self.weights = weights
        self.config = config
        self.name = name
        self._neural_pairs = neural_pairs
        self.total_charge = float(total_charge)
        self.coulomb_cutoff = eff_cutoff
        self.remove_ref_energy = eff_remove_ref
        self.energy_scale = eff_scale
        self._n_atoms = int(z_np.size)
        self._z_mx = as_mx_array(z_np_b, dtype=mx.int32)
        self._mask_mx = as_mx_array(mask_np_b, dtype=mx.bool_)
        self._q_mx = as_mx_array(q_np_b, dtype=mx.float32)
        self._energy_ref_f64 = _compute_energy_ref_f64(
            weights,
            config,
            z_np_b,
            mask_np_b,
            remove_ref_energy=eff_remove_ref,
            energy_scale=eff_scale,
            batched=False,
        )

    @property
    def supports_compile(self) -> bool:
        """Return whether the selected neural pairs have a fixed shape."""
        return self._neural_pairs == "dense"

    def _validate_positions(
        self, positions: mx.array | np.ndarray, cell: object | None
    ) -> mx.array:
        _validate_nonperiodic_cell(cell, self.coulomb_cutoff)
        pos = as_mx_array(positions, dtype=mx.float32)
        if pos.shape != (self._n_atoms, 3):
            raise ValueError(
                f"positions must have shape ({self._n_atoms}, 3), got {tuple(pos.shape)}"
            )
        return pos

    def energy_forces(
        self,
        positions: mx.array,
        cell: object | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return FP32 scalar interaction energy and ``(N, 3)`` conservative forces.

        Args:
            positions: Cartesian coordinates of shape ``(N, 3)`` in Angstrom.
            cell: Must be ``None`` (nonperiodic milestone only).
            pairs: Unused placeholder matching the ``ForceTerm`` protocol.

        Returns:
            Tuple ``(energy_interaction, forces)``.
        """

        _ = pairs
        pos = self._validate_positions(positions, cell)

        forward = _prepare_forward(self.config, (1, self._n_atoms), self._neural_pairs, forces=True)

        def _energy_scalar(coords: mx.array) -> mx.array:
            e_mol, _ = forward(
                self.weights,
                self.config,
                self._z_mx,
                coords[None, ...],
                self._q_mx,
                self._mask_mx,
                self.coulomb_cutoff,
                self.energy_scale,
            )
            return e_mol[0]

        energy, grad = mx.value_and_grad(_energy_scalar)(pos)
        return energy, -grad

    def total_energy_f64(
        self,
        positions: mx.array | np.ndarray,
        cell: object | None = None,
    ) -> np.ndarray:
        """Return total energy in ``float64`` (interaction plus reference shift).

        Args:
            positions: Cartesian coordinates of shape ``(N, 3)`` in Angstrom.
            cell: Must be ``None`` (nonperiodic milestone only).

        Returns:
            0-d NumPy ``float64`` total energy scaled by ``energy_scale``.
        """

        pos = self._validate_positions(positions, cell)
        forward = _prepare_forward(
            self.config, (1, self._n_atoms), self._neural_pairs, forces=False
        )
        e_mol, _ = forward(
            self.weights,
            self.config,
            self._z_mx,
            pos[None, ...],
            self._q_mx,
            self._mask_mx,
            self.coulomb_cutoff,
            self.energy_scale,
        )
        return np.asarray(e_mol[0], dtype=np.float64) + self._energy_ref_f64

    def charges(
        self,
        positions: mx.array | np.ndarray,
        cell: object | None = None,
    ) -> mx.array:
        """Return concatenated equilibrated charges of shape ``(N, (L+1)*q_dim)``.

        Args:
            positions: Cartesian coordinates of shape ``(N, 3)`` in Angstrom.
            cell: Must be ``None`` (nonperiodic milestone only).

        Returns:
            Equilibrated partial charges across embedding and interaction steps.
        """

        pos = self._validate_positions(positions, cell)
        forward = _prepare_forward(
            self.config, (1, self._n_atoms), self._neural_pairs, forces=False
        )
        _, charges = forward(
            self.weights,
            self.config,
            self._z_mx,
            pos[None, ...],
            self._q_mx,
            self._mask_mx,
            self.coulomb_cutoff,
            self.energy_scale,
        )
        return charges[0]


__all__ = [
    "AceFFForceTerm",
    "DEFAULT_SUPPORTED_ELEMENTS",
    "EV_TO_KJ_MOL_CODATA",
    "OPENMM_ML_ADAPTER_EV_TO_KJ_MOL",
    "TensorNet2Config",
    "TensorNet2Output",
    "TensorNet2Weights",
    "charge_equilibrate",
    "compose_tensor",
    "cosine_cutoff",
    "coulomb_damping",
    "decompose_tensor",
    "exp_normal_smearing",
    "outer_to_symtensor",
    "skewtensor_to_vector",
    "tensor_matmul_o3",
    "tensor_matmul_so3",
    "tensor_norm",
    "tensornet2_energy",
    "tensornet2_energy_forces",
    "vector_to_skewtensor",
]
