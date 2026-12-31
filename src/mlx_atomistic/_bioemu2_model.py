"""Pure-MLX implementation of the BioEmu-2 BioMoaC score model and EDM sampler.

This module implements the trunk sequence embedder, dual-stream diffusion module,
rigid alignment, and unsteered EDM sampler matching upstream
``microsoft/bioemu2`` (commit ``c87387a640c2a63d4a187f24c55e93552429903e``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._bioemu2_weights import _OPM_HIDDEN_DIM
from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic.core import _stricter_limit

if TYPE_CHECKING:
    from mlx_atomistic._bioemu2_features import BioEmu2Features
    from mlx_atomistic._bioemu2_weights import BioEmu2Config

__all__ = [
    "BIOEMU2_MODE_METHOD_IDS",
    "BIOEMU2_MODE_STEP_SCALES",
    "DEFAULT_EDM_GAMMA_0",
    "DEFAULT_EDM_GAMMA_MIN",
    "DEFAULT_EDM_NOISE_SCALE",
    "DEFAULT_EDM_RHO",
    "DEFAULT_ENSEMBLE_CACHE_LIMIT_BYTES",
    "DEFAULT_PAIR_BIAS_CACHE_BYTES",
    "DenoiseOutput",
    "EnsembleSamplingDiagnostics",
    "SamplingDiagnostics",
    "StaticContext",
    "TrunkEmbeddings",
    "augment_coordinates",
    "compute_random_augmentation_from_noise",
    "compute_static_context",
    "compute_trunk_embeddings",
    "denoise_step",
    "edm_sample_schedule",
    "release_mlx_memory",
    "run_edm_sampler",
    "sample_bioemu2_ensemble",
    "weighted_rigid_align",
]

BIOEMU2_MODE_METHOD_IDS: Mapping[str, int] = MappingProxyType(
    {"structure": 7, "equilibrium": 4}
)
BIOEMU2_MODE_STEP_SCALES: Mapping[str, float] = MappingProxyType(
    {"structure": 1.5, "equilibrium": 1.0}
)
DEFAULT_EDM_NOISE_SCALE: float = 1.0
DEFAULT_EDM_GAMMA_0: float = 0.8
DEFAULT_EDM_GAMMA_MIN: float = 1.0
DEFAULT_EDM_RHO: int = 7
DEFAULT_ENSEMBLE_CACHE_LIMIT_BYTES: int = 512 * 1024 * 1024
DEFAULT_PAIR_BIAS_CACHE_BYTES: int = 64 << 20

_LAYER_NORM_EPS = 1e-5
_ATTENTION_MASK_VALUE = -1e6
_SCATTER_MEAN_EPS = 1e-6
_CONTACT_CUTOFF_MIN = 4.0
_CONTACT_CUTOFF_MAX = 20.0
_PAIRMIXER_EVAL_INTERVAL = 8
_TRUNK_ADMISSION = _admission.Workspace()
_STATIC_ADMISSION = _admission.Workspace()
_DENOISE_ADMISSION = _admission.Workspace()


@dataclass(frozen=True)
class TrunkEmbeddings:
    """Trunk representations computed once per sequence before sampling.

    Attributes:
        s_inputs: Input token features with shape ``(B, T, s_input_dim)``.
        s_trunk: Recycled single trunk representation with shape ``(B, T, token_s)``.
        z_trunk: Recycled pair trunk representation with shape ``(B, T, T, token_z)``.
        relative_position_encoding: Top-level relative position encoding with
            shape ``(B, T, T, token_z)``.
        distogram: Symmetrized distogram logits with shape
            ``(B, T, T, num_bins_distogram)``.
        method_feature: Optional read-only int32 copy of ``features.method_feature``
            used to build this trunk, enabling downstream mode-consistency checks.
    """

    s_inputs: mx.array
    s_trunk: mx.array
    z_trunk: mx.array
    relative_position_encoding: mx.array
    distogram: mx.array
    method_feature: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.method_feature is not None:
            object.__setattr__(
                self,
                "method_feature",
                _freeze_ro(np.asarray(self.method_feature, dtype=np.int32), dtype=np.int32),
            )


@dataclass(frozen=True)
class StaticContext:
    """Noise-independent diffusion context reused across all denoising steps.

    Attributes:
        z_cond: Conditioned token pair representation with shape ``(B, T, T, token_z)``.
        c_atom: Static atom conditioning representation with shape ``(B, N_pad, atom_s)``.
        q_init: Initial static atom stream before dynamic coordinate injection,
            with shape ``(B, N_pad, atom_s)``.
        p_atom: Static windowed atom pair representation with shape
            ``(B, NW, W, H, atom_z)``.
    """

    z_cond: mx.array
    c_atom: mx.array
    q_init: mx.array
    p_atom: mx.array


@dataclass
class _PairBiasCache:
    """Own unmasked FP32 projections for one sampler call, including its chunks."""

    features: BioEmu2Features
    context: StaticContext
    weights: Mapping[str, mx.array]
    config: BioEmu2Config
    capacity: int
    values: dict[str, tuple[mx.array, mx.array, mx.array, mx.array]] = field(default_factory=dict)
    retained: int = 0

    def check_inputs(
        self,
        features: BioEmu2Features,
        context: StaticContext,
        weights: Mapping[str, mx.array],
        config: BioEmu2Config,
    ) -> None:
        if (
            self.features is not features or self.context is not context
            or self.weights is not weights or self.config is not config
        ):
            raise ValueError("pair bias cache belongs to another sampling context")


@dataclass(frozen=True)
class _DenoiseStaticFeatures:
    """Pre-converted MLX static conditioning tensors for repeated denoising steps."""

    atom_pad_mask: mx.array
    is_padded_atom: mx.array
    atom_mask_exp: mx.array
    token_pad_mask: mx.array
    token_idx_at_atom: mx.array
    token_center_atom_index: mx.array
    cond_coords_exp: mx.array
    is_dyn_exp: mx.array
    dt_exp: mx.array
    multiplicity: int
    batch_base: int
    num_atoms: int
    num_tokens: int
    pair_bias_cache: _PairBiasCache | None = None


def _prepare_denoise_static_features(
    features: BioEmu2Features,
    multiplicity: int,
    pair_bias_cache: _PairBiasCache | None = None,
) -> _DenoiseStaticFeatures:
    """Convert and expand static denoising feature tensors onto MLX once."""
    atom_pad_mask = _as_mlx(features.atom_pad_mask, mx.bool_)
    atom_mask = _as_mlx(features.atom_mask, mx.bool_)
    token_pad_mask = _as_mlx(features.token_pad_mask, mx.bool_)
    token_idx_at_atom = _as_mlx(features.token_idx_at_atom, mx.int32)
    token_center_atom_index = _as_mlx(features.token_center_atom_index, mx.int32)
    coords_cond = _as_mlx(features.coords_cond, mx.float32)
    is_dyn = _as_mlx(features.is_dynamics_conditioned, mx.bool_)
    dt = _as_mlx(features.dt, mx.float32)

    is_padded_atom = ~atom_pad_mask
    atom_mask_exp = mx.repeat(atom_mask, multiplicity, axis=0) if multiplicity > 1 else atom_mask
    is_dyn_exp = mx.repeat(is_dyn, multiplicity, axis=0) if multiplicity > 1 else is_dyn
    dt_exp = mx.repeat(dt, multiplicity, axis=0) if multiplicity > 1 else dt
    cond_coords_exp = (
        mx.repeat(coords_cond, multiplicity, axis=0) if multiplicity > 1 else coords_cond
    )
    return _DenoiseStaticFeatures(
        atom_pad_mask=atom_pad_mask,
        is_padded_atom=is_padded_atom,
        atom_mask_exp=atom_mask_exp,
        token_pad_mask=token_pad_mask,
        token_idx_at_atom=token_idx_at_atom,
        token_center_atom_index=token_center_atom_index,
        cond_coords_exp=cond_coords_exp,
        is_dyn_exp=is_dyn_exp,
        dt_exp=dt_exp,
        multiplicity=multiplicity,
        batch_base=int(atom_pad_mask.shape[0]),
        num_atoms=int(atom_pad_mask.shape[1]),
        num_tokens=int(token_pad_mask.shape[1]),
        pair_bias_cache=pair_bias_cache,
    )


@dataclass(frozen=True)
class DenoiseOutput:
    """Output of a single preconditioned BioMoaC denoising step.

    Attributes:
        denoised_coords: Preconditioned denoised coordinates with shape
            ``(B * M, N_pad, 3)``.
        raw_score: Raw score network output before EDM preconditioning, with
            shape ``(B * M, N_pad, 3)``.
    """

    denoised_coords: mx.array
    raw_score: mx.array


@dataclass(frozen=True)
class SamplingDiagnostics:
    """Sampled coordinates and MLX memory telemetry from an EDM rollout.

    Attributes:
        coords: Final denoised atom coordinates with shape ``(B * M, N_pad, 3)``.
        num_steps: Number of EDM reverse diffusion steps executed.
        step_active_memory_bytes: Active MLX memory recorded after each step.
        peak_mlx_memory_bytes: Peak MLX memory observed by the end of sampling.
        trajectory_coords: Optional recorded coordinates at ``record_steps`` with
            shape ``(len(record_steps), B * M, N_pad, 3)``.
        trajectory_denoised: Optional recorded denoised predictions at
            ``record_steps`` with shape ``(len(record_steps), B * M, N_pad, 3)``.
        trajectory_sigmas: Optional recorded target noise levels at
            ``record_steps`` with shape ``(len(record_steps),)``.
    """

    coords: mx.array
    num_steps: int
    step_active_memory_bytes: list[int]
    peak_mlx_memory_bytes: int
    trajectory_coords: np.ndarray | None = None
    trajectory_denoised: np.ndarray | None = None
    trajectory_sigmas: np.ndarray | None = None


@dataclass(frozen=True)
class EnsembleSamplingDiagnostics:
    """Concatenated ensemble coordinates and telemetry from chunked EDM sampling.

    Attributes:
        coords: Concatenated final denoised coordinates with shape
            ``(B * total_samples, N_pad, 3)`` as a read-only float32 NumPy array.
        mode: Verified BioEmu-2 inference mode (``"equilibrium"`` or ``"structure"``).
        method_feature: Integer method conditioning ID applied to the trunk.
        total_samples: Total number of independent samples generated per trunk item.
        batch_size: Maximum samples generated per chunk.
        chunk_sizes: Tuple of per-chunk sample counts summing to ``total_samples``.
        num_steps: Number of EDM denoising steps executed per chunk.
        step_scale: Reverse-step multiplier used during sampling.
        noise_scale: Stochastic noise multiplier used during sampling.
        rho: Karras schedule curvature exponent.
        gamma_0: Stochastic churn factor above ``gamma_min``.
        gamma_min: Minimum noise level for stochastic churn.
        chunk_peak_mlx_memory_bytes: Peak MLX memory recorded after each chunk.
        chunk_post_release_cache_bytes: Remaining MLX cache bytes after
            ``release_mlx_memory()`` following each chunk.
        step_active_memory_bytes: Active MLX memory recorded across all chunk steps.
        peak_mlx_memory_bytes: Overall peak MLX memory observed across all chunks.
        trajectory_coords: Optional concatenated recorded coordinates with shape
            ``(len(record_steps), B * total_samples, N_pad, 3)``.
        trajectory_denoised: Optional concatenated recorded denoised predictions
            with shape ``(len(record_steps), B * total_samples, N_pad, 3)``.
        trajectory_sigmas: Optional recorded target noise levels with shape
            ``(len(record_steps),)``.
    """

    coords: np.ndarray
    mode: str
    method_feature: int
    total_samples: int
    batch_size: int
    chunk_sizes: tuple[int, ...]
    num_steps: int
    step_scale: float
    noise_scale: float
    rho: int
    gamma_0: float
    gamma_min: float
    chunk_peak_mlx_memory_bytes: tuple[int, ...]
    chunk_post_release_cache_bytes: tuple[int, ...]
    step_active_memory_bytes: list[int]
    peak_mlx_memory_bytes: int
    trajectory_coords: np.ndarray | None = None
    trajectory_denoised: np.ndarray | None = None
    trajectory_sigmas: np.ndarray | None = None


def _as_mlx(value: mx.array | np.ndarray, dtype: mx.Dtype) -> mx.array:
    """Convert a NumPy or MLX array to an MLX array of the requested dtype."""
    if isinstance(value, mx.array):
        return value.astype(dtype) if value.dtype != dtype else value
    return mx.array(np.asarray(value), dtype=dtype)


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    """Apply an affine map matching PyTorch ``nn.Linear`` weight layout in FP32."""
    out = linear_fp32(x, weight)
    if bias is not None:
        out = out + bias
    return out


def _layer_norm(
    x: mx.array,
    weight: mx.array | None = None,
    bias: mx.array | None = None,
    eps: float = _LAYER_NORM_EPS,
) -> mx.array:
    """Apply MLX fast layer normalization with optional affine parameters."""
    return mx.fast.layer_norm(x, weight, bias, eps)


def _silu(x: mx.array) -> mx.array:
    """Apply the SiLU activation."""
    return x * mx.sigmoid(x)


def _softplus(x: mx.array) -> mx.array:
    """Apply the numerically stable softplus activation."""
    return mx.logaddexp(x, 0.0)


def _relu(x: mx.array) -> mx.array:
    """Apply the ReLU activation."""
    return mx.maximum(x, 0.0)


def _ada_ln(x: mx.array, alpha: mx.array, beta: mx.array) -> mx.array:
    """Apply adaptive layer normalization without learned affine weights."""
    return _layer_norm(x, None, None, _LAYER_NORM_EPS) * (1.0 + alpha) + beta


def _one_hot(indices: mx.array, num_classes: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    """One-hot encode integer indices, producing all zeros for negative entries."""
    classes = mx.arange(num_classes, dtype=indices.dtype)
    return (indices[..., None] == classes).astype(dtype)


def _lns_scale(layer_index: int, use_lns: bool) -> float:
    """Return the layer-norm scaling factor for a diffusion transformer layer."""
    return 1.0 / math.sqrt(layer_index + 1) if use_lns else 1.0


def _c_skip(sigma: mx.array, sigma_data: float) -> mx.array:
    """Compute the EDM skip preconditioning coefficient."""
    sd2 = sigma_data * sigma_data
    return sd2 / (sigma * sigma + sd2)


def _c_out(sigma: mx.array, sigma_data: float) -> mx.array:
    """Compute the EDM output preconditioning coefficient."""
    sd2 = sigma_data * sigma_data
    return (sigma * sigma_data) / mx.sqrt(sd2 + sigma * sigma)


def _c_in(sigma: mx.array, sigma_data: float) -> mx.array:
    """Compute the EDM input preconditioning coefficient."""
    return 1.0 / mx.sqrt(sigma * sigma + sigma_data * sigma_data)


def _c_noise(sigma: mx.array, sigma_data: float) -> mx.array:
    """Compute the EDM log-noise embedding input."""
    return mx.log(sigma / sigma_data) * 0.25


def _fourier_embedding(times: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Compute cosine Fourier embeddings matching upstream ``FourierEmbedding``."""
    return mx.cos(2.0 * math.pi * (times[..., None] * weight.T + bias))


def _damped_harmonic_time_embedding(
    times: mx.array,
    taus: mx.array,
    quality_factors: mx.array,
) -> mx.array:
    """Compute damped harmonic time embeddings for dynamics conditioning."""
    batch = times.shape[0]
    t = times.reshape(batch, 1)
    scaled = t / taus[None, :]
    env = mx.exp(-scaled)
    phase = 2.0 * math.pi * quality_factors[None, :, None] * scaled[:, None, :]
    sin_f = (env[:, None, :] * mx.sin(phase)).transpose(0, 2, 1).reshape(batch, -1)
    cos_f = (env[:, None, :] * mx.cos(phase)).transpose(0, 2, 1).reshape(batch, -1)
    return mx.concatenate([env, sin_f, cos_f], axis=-1)


def _multi_exponential_gate(
    times: mx.array,
    taus: mx.array,
    log_weights: mx.array,
) -> mx.array:
    """Compute the positive multi-exponential scalar gate for conditioning coords."""
    decay = mx.exp(-times.reshape(-1, 1) / taus[None, :])
    return mx.sum(decay * _softplus(log_weights)[None, :], axis=-1, keepdims=True)


def _swiglu_transition(
    x: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    *,
    use_norm: bool,
) -> mx.array:
    """Evaluate a SwiGLU transition MLP with optional pre-layer normalization."""
    h = (
        _layer_norm(x, weights[f"{prefix}.norm.weight"], weights[f"{prefix}.norm.bias"])
        if use_norm
        else x
    )
    gated = _silu(_linear(h, weights[f"{prefix}.fc1.weight"])) * _linear(
        h, weights[f"{prefix}.fc2.weight"]
    )
    return _linear(gated, weights[f"{prefix}.fc3.weight"])


def _rel_pos_encoder(
    asym_id: mx.array,
    entity_id: mx.array,
    residue_index: mx.array,
    sym_id: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    r_max: int,
    s_max: int,
) -> mx.array:
    """Compute fused relative position pair embeddings."""
    num_tokens = residue_index.shape[1]
    token_index = mx.arange(num_tokens, dtype=mx.int32)[None, :]

    same_chain = asym_id[:, :, None] == asym_id[:, None, :]
    same_residue = residue_index[:, :, None] == residue_index[:, None, :]
    same_entity = entity_id[:, :, None] == entity_id[:, None, :]

    d_res = mx.clip(residue_index[:, :, None] - residue_index[:, None, :] + r_max, 0, 2 * r_max)
    d_res = mx.where(same_chain, d_res, 2 * r_max + 1)

    d_tok = mx.clip(token_index[:, :, None] - token_index[:, None, :] + r_max, 0, 2 * r_max)
    d_tok = mx.where(same_chain & same_residue, d_tok, 2 * r_max + 1)

    d_chain = mx.clip(sym_id[:, :, None] - sym_id[:, None, :] + s_max, 0, 2 * s_max)
    d_chain = mx.where(same_entity, d_chain, 2 * s_max + 1)

    rel_pos = weights[f"{prefix}.embed_rel_pos.weight"][d_res]
    rel_tok = weights[f"{prefix}.embed_rel_token.weight"][d_tok]
    rel_ent = _linear(
        same_entity[..., None].astype(mx.float32),
        weights[f"{prefix}.embed_same_entity.weight"],
    )
    rel_chain = weights[f"{prefix}.embed_rel_chain.weight"][d_chain]
    return rel_pos + rel_tok + rel_ent + rel_chain


def _contact_conditioning(
    contact_conditioning: mx.array,
    contact_threshold: mx.array,
    pair_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
) -> mx.array:
    """Embed pairwise contact conditioning features and distance thresholds."""
    cc_features = contact_conditioning[..., 2:]
    norm_thresh = (contact_threshold - _CONTACT_CUTOFF_MIN) / (
        _CONTACT_CUTOFF_MAX - _CONTACT_CUTOFF_MIN
    )
    fourier = _fourier_embedding(
        norm_thresh,
        weights[f"{prefix}.fourier_embedding.proj.weight"],
        weights[f"{prefix}.fourier_embedding.proj.bias"],
    )
    encoder_in = mx.concatenate([cc_features, norm_thresh[..., None], fourier], axis=-1)
    enc = _linear(
        encoder_in,
        weights[f"{prefix}.encoder.weight"],
        weights[f"{prefix}.encoder.bias"],
    )
    unspecified = contact_conditioning[..., 0:1]
    unselected = contact_conditioning[..., 1:2]
    out = (
        enc * (1.0 - (unspecified + unselected))
        + weights[f"{prefix}.encoding_unspecified"] * unspecified
        + weights[f"{prefix}.encoding_unselected"] * unselected
    )
    return mx.where(pair_mask[..., None], out, 0.0)


def _triangle_multiplication(
    x: mx.array,
    pair_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    *,
    outgoing: bool,
) -> mx.array:
    """Compute outgoing or incoming triangle multiplicative update."""
    x_norm = _layer_norm(x, weights[f"{prefix}.norm_in.weight"], weights[f"{prefix}.norm_in.bias"])
    proj = _linear(x_norm, weights[f"{prefix}.p_in.weight"]) * mx.sigmoid(
        _linear(x_norm, weights[f"{prefix}.g_in.weight"])
    )
    proj = mx.where(pair_mask[..., None], proj, 0.0)
    a, b = mx.split(proj, 2, axis=-1)
    if outgoing:
        # out[b, i, j, d] = sum_k a[b, i, k, d] * b[b, j, k, d]
        out = matmul_fp32(a.transpose(0, 3, 1, 2), b.transpose(0, 3, 2, 1)).transpose(0, 2, 3, 1)
    else:
        # out[b, i, j, d] = sum_k a[b, k, i, d] * b[b, k, j, d]
        out = matmul_fp32(a.transpose(0, 3, 2, 1), b.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
    out = _layer_norm(
        out,
        weights[f"{prefix}.norm_out.weight"],
        weights[f"{prefix}.norm_out.bias"],
    )
    return _linear(out, weights[f"{prefix}.p_out.weight"]) * mx.sigmoid(
        _linear(x_norm, weights[f"{prefix}.g_out.weight"])
    )


def _pair_weighted_averaging(
    m: mx.array,
    z: mx.array,
    pair_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
) -> mx.array:
    """Compute pair-weighted averaging over token columns of the MSA."""
    batch, num_seqs, num_tokens, _ = m.shape
    proj_z_w = weights[f"{prefix}.proj_z.weight"]
    proj_m_w = weights[f"{prefix}.proj_m.weight"]
    num_heads = proj_z_w.shape[0]
    head_dim = proj_m_w.shape[0] // num_heads

    m_norm = _layer_norm(m, weights[f"{prefix}.norm_m.weight"], weights[f"{prefix}.norm_m.bias"])
    z_norm = _layer_norm(z, weights[f"{prefix}.norm_z.weight"], weights[f"{prefix}.norm_z.bias"])

    v = _linear(m_norm, proj_m_w).reshape(batch, num_seqs, num_tokens, num_heads, head_dim)
    v = v.transpose(0, 3, 1, 2, 4)
    bias = _linear(z_norm, proj_z_w).transpose(0, 3, 1, 2)
    bias = mx.where(pair_mask[:, None, :, :], bias, _ATTENTION_MASK_VALUE)
    attn = mx.softmax(bias.astype(mx.float32), axis=-1).astype(m.dtype)

    out = matmul_fp32(attn[:, :, None, :, :], v)
    out = out.transpose(0, 2, 3, 1, 4).reshape(batch, num_seqs, num_tokens, num_heads * head_dim)
    gate = mx.sigmoid(_linear(m_norm, weights[f"{prefix}.proj_g.weight"]))
    return _linear(gate * out, weights[f"{prefix}.proj_o.weight"])


def _outer_product_mean(
    m: mx.array,
    msa_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
) -> mx.array:
    """Compute the outer product mean from MSA features into pair features."""
    batch, _, num_tokens, _ = m.shape
    m_norm = _layer_norm(m, weights[f"{prefix}.norm.weight"], weights[f"{prefix}.norm.bias"])
    ab = _linear(m_norm, weights[f"{prefix}.proj_ab.weight"])
    ab = mx.where(msa_mask[..., None], ab, 0.0)
    a, b = mx.split(ab, 2, axis=-1)
    num_valid = mx.maximum(mx.sum(mx.any(msa_mask, axis=-1).astype(mx.float32), axis=1), 1.0)
    a_f = a.astype(mx.float32)
    b_f = b.astype(mx.float32)
    num_seqs = a_f.shape[1]
    c_dim = a_f.shape[3]
    d_dim = b_f.shape[3]
    a_mat = a_f.transpose(0, 2, 3, 1).reshape(batch, num_tokens * c_dim, num_seqs)
    b_mat = b_f.reshape(batch, num_seqs, num_tokens * d_dim)
    outer = matmul_fp32(a_mat, b_mat).reshape(batch, num_tokens, c_dim, num_tokens, d_dim)
    outer = outer.transpose(0, 1, 3, 2, 4).reshape(batch, num_tokens, num_tokens, c_dim * d_dim)
    outer = outer / num_valid[:, None, None, None]
    return _linear(
        outer.astype(m.dtype),
        weights[f"{prefix}.proj_o.weight"],
        weights[f"{prefix}.proj_o.bias"],
    )


def _unfold_1d_windows(
    x: mx.array,
    window_queries: int,
    window_keys: int,
    pad_value: float | int | bool,
) -> mx.array:
    """Extract overlapping 1D key windows along axis 1 of ``x``."""
    num_items = x.shape[1]
    if num_items % window_queries != 0:
        msg = f"Atom count {num_items} must be divisible by window_queries {window_queries}."
        raise ValueError(msg)
    if window_keys < window_queries or (window_keys - window_queries) % 2 != 0:
        msg = (
            f"window_keys ({window_keys}) must exceed window_queries ({window_queries}) "
            "by a non-negative even margin."
        )
        raise ValueError(msg)
    context = (window_keys - window_queries) // 2
    num_windows = num_items // window_queries
    pad_width = [(0, 0)] * x.ndim
    pad_width[1] = (context, context)
    padded = mx.pad(x, pad_width, constant_values=pad_value)
    indices = mx.arange(num_windows, dtype=mx.int32)[:, None] * window_queries + mx.arange(
        window_keys, dtype=mx.int32
    )[None, :]
    return mx.take(padded, indices, axis=1)


def _broadcast_tokens_to_atoms(
    token_features: mx.array,
    token_idx_at_atom: mx.array,
    is_padded_atom: mx.array,
    multiplicity: int,
) -> mx.array:
    """Broadcast per-token features to atoms, zeroing padded atom slots."""
    safe_idx = mx.where(is_padded_atom, 0, token_idx_at_atom)
    if multiplicity > 1:
        safe_idx = mx.repeat(safe_idx, multiplicity, axis=0)
        pad_mask = mx.repeat(is_padded_atom, multiplicity, axis=0)
    else:
        pad_mask = is_padded_atom
    batch_idx = mx.arange(token_features.shape[0], dtype=mx.int32)[:, None]
    gathered = token_features[batch_idx, safe_idx]
    return mx.where(pad_mask[..., None], 0.0, gathered)


def _broadcast_token_pair_to_atom_window(
    z: mx.array,
    token_idx_at_atom: mx.array,
    is_padded_atom: mx.array,
    window_queries: int,
    window_keys: int,
) -> mx.array:
    """Gather token pair features into sliding atom query-key windows."""
    batch, num_atoms = token_idx_at_atom.shape
    num_windows = num_atoms // window_queries
    valid_atom = ~is_padded_atom
    safe_idx = mx.where(is_padded_atom, 0, token_idx_at_atom)

    q_tok = safe_idx.reshape(batch, num_windows, window_queries)
    q_valid = valid_atom.reshape(batch, num_windows, window_queries)
    k_tok = _unfold_1d_windows(safe_idx, window_queries, window_keys, pad_value=0)
    k_valid = _unfold_1d_windows(valid_atom, window_queries, window_keys, pad_value=False)

    b_idx = mx.arange(batch, dtype=mx.int32)[:, None, None, None]
    gathered = z[b_idx, q_tok[:, :, :, None], k_tok[:, :, None, :]]
    pair_valid = q_valid[:, :, :, None] & k_valid[:, :, None, :]
    return mx.where(pair_valid[..., None], gathered, 0.0)


def _scatter_mean_atoms_to_tokens(
    atom_features: mx.array,
    token_idx_at_atom: mx.array,
    is_padded_atom: mx.array,
    num_tokens: int,
    multiplicity: int,
) -> mx.array:
    """Average atom features per token in FP32, routing pad atoms to a dump slot."""
    batch_mult, _, dim = atom_features.shape
    idx = mx.where(is_padded_atom, num_tokens, token_idx_at_atom)
    if multiplicity > 1:
        idx = mx.repeat(idx, multiplicity, axis=0)
    b_idx = mx.arange(batch_mult, dtype=mx.int32)[:, None]

    sums = mx.zeros((batch_mult, num_tokens + 1, dim), dtype=mx.float32)
    counts = mx.zeros((batch_mult, num_tokens + 1), dtype=mx.float32)
    sums = sums.at[b_idx, idx].add(atom_features.astype(mx.float32))
    counts = counts.at[b_idx, idx].add(mx.ones(idx.shape, dtype=mx.float32))
    out = sums[:, :num_tokens, :] / (counts[:, :num_tokens, None] + _SCATTER_MEAN_EPS)
    return out.astype(atom_features.dtype)


def _gather_center_tokens_from_atomic(
    atom_features: mx.array,
    token_center_atom_index: mx.array,
    token_pad_mask: mx.array,
    multiplicity: int,
) -> mx.array:
    """Gather atom features at each token's center atom, zeroing padded tokens."""
    safe_idx = mx.where(token_pad_mask, token_center_atom_index, 0)
    if multiplicity > 1:
        safe_idx = mx.repeat(safe_idx, multiplicity, axis=0)
        tok_mask = mx.repeat(token_pad_mask, multiplicity, axis=0)
    else:
        tok_mask = token_pad_mask
    b_idx = mx.arange(atom_features.shape[0], dtype=mx.int32)[:, None]
    gathered = atom_features[b_idx, safe_idx]
    return mx.where(tok_mask[..., None], gathered, 0.0)


def _pair_bias(
    pair: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    cache: _PairBiasCache | None,
) -> mx.array:
    """Project only the base batch. Masks and sample-specific logits stay in attention."""
    scale = weights[f"{prefix}.norm_z.weight"]
    projection = weights[f"{prefix}.proj_z.weight"]
    if cache is not None and prefix in cache.values:
        source, old_scale, old_projection, bias = cache.values[prefix]
        if source is not pair or old_scale is not scale or old_projection is not projection:
            raise ValueError(f"pair bias inputs changed during sampling for {prefix}")
        return bias

    normalized = _layer_norm(pair, scale, None)
    bias = mx.moveaxis(_linear(normalized, projection), -1, -3)[:, None]
    if cache is not None:
        if bias.dtype != mx.float32 or bias.nbytes > cache.capacity - cache.retained:
            raise ValueError(f"pair bias for {prefix} exceeds the planned FP32 storage")
        # The first step's mx.eval materializes these views along with its output.
        cache.values[prefix] = (pair, scale, projection, bias)
        cache.retained += bias.nbytes
    return bias


def _attention_pair_bias_full(
    x: mx.array,
    z: mx.array,
    token_pad_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    multiplicity: int,
    pair_bias_cache: _PairBiasCache | None = None,
) -> mx.array:
    """Compute full token-level attention with pair bias and output gating."""
    batch_mult, num_tokens, dim = x.shape
    batch = batch_mult // multiplicity
    bias = _pair_bias(z, weights, prefix, pair_bias_cache)
    num_heads = bias.shape[-3]
    head_dim = dim // num_heads
    scale = 1.0 / math.sqrt(head_dim)

    qkv = _linear(x, weights[f"{prefix}.proj_qkv.weight"])
    q, k, v = mx.split(qkv, 3, axis=-1)
    q = q + weights[f"{prefix}.proj_q_bias"]

    q = q.reshape(batch, multiplicity, num_tokens, num_heads, head_dim).transpose(0, 1, 3, 2, 4)
    k = k.reshape(batch, multiplicity, num_tokens, num_heads, head_dim).transpose(0, 1, 3, 2, 4)
    v = v.reshape(batch, multiplicity, num_tokens, num_heads, head_dim).transpose(0, 1, 3, 2, 4)

    logits = matmul_fp32(q * scale, mx.swapaxes(k, -1, -2)) + bias
    logits = mx.where(token_pad_mask[:, None, None, None, :], logits, _ATTENTION_MASK_VALUE)
    attn = mx.softmax(logits.astype(mx.float32), axis=-1).astype(x.dtype)

    out = matmul_fp32(attn, v).transpose(0, 1, 3, 2, 4).reshape(batch_mult, num_tokens, dim)
    gate = mx.sigmoid(_linear(x, weights[f"{prefix}.proj_g.weight"]))
    return _linear(gate * out, weights[f"{prefix}.proj_o.weight"])


def _attention_pair_bias_windowed(
    x: mx.array,
    p: mx.array,
    atom_pad_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    window_queries: int,
    window_keys: int,
    multiplicity: int,
    pair_bias_cache: _PairBiasCache | None = None,
) -> mx.array:
    """Compute sliding-window atom attention with pair bias and output gating."""
    batch_mult, num_atoms, dim = x.shape
    batch = batch_mult // multiplicity
    num_windows = num_atoms // window_queries
    bias = _pair_bias(p, weights, prefix, pair_bias_cache)
    num_heads = bias.shape[-3]
    head_dim = dim // num_heads
    scale = 1.0 / math.sqrt(head_dim)

    qkv = _linear(x, weights[f"{prefix}.proj_qkv.weight"])
    q, k, v = mx.split(qkv, 3, axis=-1)
    q = q + weights[f"{prefix}.proj_q_bias"]

    q = q.reshape(batch, multiplicity, num_windows, window_queries, num_heads, head_dim).transpose(
        0, 1, 2, 4, 3, 5
    )
    k_win = _unfold_1d_windows(k, window_queries, window_keys, pad_value=0.0)
    k_win = k_win.reshape(
        batch, multiplicity, num_windows, window_keys, num_heads, head_dim
    ).transpose(0, 1, 2, 4, 3, 5)
    v_win = _unfold_1d_windows(v, window_queries, window_keys, pad_value=0.0)
    v_win = v_win.reshape(
        batch, multiplicity, num_windows, window_keys, num_heads, head_dim
    ).transpose(0, 1, 2, 4, 3, 5)

    mask_win = _unfold_1d_windows(atom_pad_mask, window_queries, window_keys, pad_value=False)

    logits = matmul_fp32(q * scale, mx.swapaxes(k_win, -1, -2)) + bias
    logits = mx.where(mask_win[:, None, :, None, None, :], logits, _ATTENTION_MASK_VALUE)
    attn = mx.softmax(logits.astype(mx.float32), axis=-1).astype(x.dtype)

    out = matmul_fp32(attn, v_win)
    out = out.transpose(0, 1, 2, 4, 3, 5).reshape(batch_mult, num_atoms, dim)
    gate = mx.sigmoid(_linear(x, weights[f"{prefix}.proj_g.weight"]))
    return _linear(gate * out, weights[f"{prefix}.proj_o.weight"])


def _conditioned_transformer_layer(
    x: mx.array,
    pair: mx.array,
    cond: mx.array,
    mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    *,
    layer_index: int,
    use_lns: bool,
    multiplicity: int,
    windowed: bool,
    window_queries: int = 0,
    window_keys: int = 0,
    pair_bias_cache: _PairBiasCache | None = None,
) -> mx.array:
    """Evaluate one AdaLN-conditioned transformer block with raw gamma gating."""
    c_norm = _layer_norm(cond, weights[f"{prefix}.cond.0.weight"], weights[f"{prefix}.cond.0.bias"])
    cond_params = _linear(
        _silu(c_norm),
        weights[f"{prefix}.cond.2.weight"],
        weights[f"{prefix}.cond.2.bias"],
    )
    attn_alpha, attn_beta, attn_gamma, mlp_alpha, mlp_beta, mlp_gamma = mx.split(
        cond_params, 6, axis=-1
    )
    scale = _lns_scale(layer_index, use_lns)

    h = scale * _ada_ln(x, attn_alpha, attn_beta)
    if windowed:
        attn_prefix = f"{prefix}.attention.attention_layer.pair_bias_attn"
        attn_out = _attention_pair_bias_windowed(
            h, pair, mask, weights, attn_prefix, window_queries, window_keys, multiplicity,
            pair_bias_cache,
        )
    else:
        attn_prefix = f"{prefix}.attention.pair_bias_attn"
        attn_out = _attention_pair_bias_full(
            h, pair, mask, weights, attn_prefix, multiplicity, pair_bias_cache
        )
    x = x + attn_gamma * attn_out

    h_mlp = scale * _ada_ln(x, mlp_alpha, mlp_beta)
    x = x + mlp_gamma * _swiglu_transition(h_mlp, weights, f"{prefix}.transition", use_norm=False)
    return x


def _atom_encoder_static(
    template_coords: mx.array,
    charge: mx.array,
    element: mx.array,
    name_encoding: mx.array,
    ref_space_uid: mx.array,
    atom_pad_mask: mx.array,
    token_idx_at_atom: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    config: BioEmu2Config,
    *,
    structure_prediction: bool,
    s_trunk: mx.array | None = None,
    z_trunk: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute static ``(c, q, p)`` tensors for an ``AtomAttentionEncoder``."""
    batch, num_atoms, _ = template_coords.shape
    w_q = config.atoms_per_window_queries
    w_k = config.atoms_per_window_keys
    num_windows = num_atoms // w_q
    is_padded_atom = ~atom_pad_mask

    continuous = mx.concatenate([template_coords, charge[..., None]], axis=-1)
    safe_elem = mx.maximum(element, 0)
    c = _linear(continuous, weights[f"{prefix}.proj_atom_continuous.weight"])
    c = c + weights[f"{prefix}.embed_element.weight"][safe_elem]
    for char_idx in range(4):
        safe_char = mx.maximum(name_encoding[:, :, char_idx], 0)
        c = c + weights[f"{prefix}.embed_atom_name_chars.{char_idx}.weight"][safe_char]
    c = mx.where(is_padded_atom[..., None], 0.0, c)

    keys = _unfold_1d_windows(template_coords, w_q, w_k, pad_value=0.0).reshape(
        batch, num_windows, 1, w_k, 3
    )
    queries = template_coords.reshape(batch, num_windows, w_q, 1, 3)
    disp = keys - queries
    inv_dist = 1.0 / (1.0 + mx.sum(disp * disp, axis=-1, keepdims=True))

    masked_uid = mx.where(atom_pad_mask, ref_space_uid, -1)
    uid_keys = _unfold_1d_windows(masked_uid, w_q, w_k, pad_value=-1).reshape(
        batch, num_windows, 1, w_k
    )
    q_mask = atom_pad_mask.reshape(batch, num_windows, w_q, 1)
    q_uid = ref_space_uid.reshape(batch, num_windows, w_q, 1)
    same_ref = (q_mask & (q_uid == uid_keys))[..., None].astype(mx.float32)

    p = (
        _linear(disp, weights[f"{prefix}.embed_atompair_ref_pos.weight"])
        + _linear(inv_dist, weights[f"{prefix}.embed_atompair_ref_dist.weight"])
        + _linear(same_ref, weights[f"{prefix}.embed_atompair_mask.weight"])
    )
    p = mx.where(same_ref > 0.5, p, 0.0)
    q = c

    if structure_prediction:
        if s_trunk is None or z_trunk is None:
            msg = "s_trunk and z_trunk are required when structure_prediction is True."
            raise ValueError(msg)
        s_norm = _layer_norm(
            s_trunk,
            weights[f"{prefix}.s_to_c_trans.0.weight"],
            weights[f"{prefix}.s_to_c_trans.0.bias"],
        )
        s_to_c = _linear(s_norm, weights[f"{prefix}.s_to_c_trans.1.weight"])
        c = c + _broadcast_tokens_to_atoms(s_to_c, token_idx_at_atom, is_padded_atom, 1)

        z_norm = _layer_norm(
            z_trunk,
            weights[f"{prefix}.z_to_p_trans.0.weight"],
            weights[f"{prefix}.z_to_p_trans.0.bias"],
        )
        z_to_p = _linear(z_norm, weights[f"{prefix}.z_to_p_trans.1.weight"])
        p = p + _broadcast_token_pair_to_atom_window(
            z_to_p, token_idx_at_atom, is_padded_atom, w_q, w_k
        )

    c_q = c.reshape(batch, num_windows, w_q, 1, config.atom_s)
    c_k = _unfold_1d_windows(c, w_q, w_k, pad_value=0.0).reshape(
        batch, num_windows, 1, w_k, config.atom_s
    )
    p = p + _linear(_relu(c_q), weights[f"{prefix}.c_to_p_trans_q.1.weight"])
    p = p + _linear(_relu(c_k), weights[f"{prefix}.c_to_p_trans_k.1.weight"])

    h = _linear(_relu(p), weights[f"{prefix}.p_mlp.1.weight"])
    h = _linear(_relu(h), weights[f"{prefix}.p_mlp.3.weight"])
    p = p + _linear(_relu(h), weights[f"{prefix}.p_mlp.5.weight"])
    return c, q, p


def _single_conditioner(
    s_trunk: mx.array,
    s_inputs: mx.array,
    times: mx.array,
    dt: mx.array,
    is_dynamics_conditioned: mx.array,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
    multiplicity: int,
) -> mx.array:
    """Compute token-level diffusion conditioning vector ``c``."""
    prefix = "structure_module.single_conditioner"
    s_cat = mx.concatenate([s_trunk, s_inputs], axis=-1)
    if multiplicity > 1:
        s_cat = mx.repeat(s_cat, multiplicity, axis=0)
    s_norm = _layer_norm(
        s_cat,
        weights[f"{prefix}.norm_single.weight"],
        weights[f"{prefix}.norm_single.bias"],
    )
    s = _linear(
        s_norm,
        weights[f"{prefix}.single_embed.weight"],
        weights[f"{prefix}.single_embed.bias"],
    )

    fe = _fourier_embedding(
        times,
        weights[f"{prefix}.fourier_embed.proj.weight"],
        weights[f"{prefix}.fourier_embed.proj.bias"],
    )
    nf = _layer_norm(
        fe,
        weights[f"{prefix}.norm_fourier.weight"],
        weights[f"{prefix}.norm_fourier.bias"],
    )
    s = s + _linear(nf, weights[f"{prefix}.fourier_to_single.weight"])[:, None, :]

    if config.use_dynamics_conditioning:
        dt_emb = _damped_harmonic_time_embedding(
            dt,
            weights[f"{prefix}.dt_embed.taus"],
            weights[f"{prefix}.dt_embed.quality_factors"],
        )
        dt_proj = _linear(dt_emb, weights[f"{prefix}.dt_embed_to_single.weight"])
        dt_proj = mx.where(is_dynamics_conditioned, dt_proj, 0.0)
        s = s + dt_proj[:, None, :]

    for idx in range(config.conditioning_transition_layers):
        s = s + _swiglu_transition(s, weights, f"{prefix}.transitions.{idx}", use_norm=True)
    return s


def _pairwise_conditioner(
    z_trunk: mx.array,
    relative_position_encoding: mx.array,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
) -> mx.array:
    """Compute noise-independent conditioned pair features ``z_cond``."""
    prefix = "structure_module.pairwise_conditioner"
    z_cat = mx.concatenate([z_trunk, relative_position_encoding], axis=-1)
    z_norm = _layer_norm(
        z_cat,
        weights[f"{prefix}.dim_pairwise_init_proj.0.weight"],
        weights[f"{prefix}.dim_pairwise_init_proj.0.bias"],
    )
    z = _linear(z_norm, weights[f"{prefix}.dim_pairwise_init_proj.1.weight"])
    for idx in range(config.conditioning_transition_layers):
        z = z + _swiglu_transition(z, weights, f"{prefix}.transitions.{idx}", use_norm=True)
    return z


def _dual_stream_coupling(
    q: mx.array,
    a: mx.array,
    c: mx.array,
    c_to_q: mx.array,
    token_idx_at_atom: mx.array,
    is_padded_atom: mx.array,
    token_center_atom_index: mx.array,
    token_pad_mask: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    config: BioEmu2Config,
    *,
    layer_index: int,
    multiplicity: int,
) -> tuple[mx.array, mx.array]:
    """Exchange features between atom and token streams from pre-update states."""
    mix_dim = config.a_s + config.atom_s
    scale = _lns_scale(layer_index, config.use_lns)

    qc_norm = _layer_norm(
        c_to_q,
        weights[f"{prefix}.q_coupling_cond.0.weight"],
        weights[f"{prefix}.q_coupling_cond.0.bias"],
    )
    q_cond = _linear(
        _silu(qc_norm),
        weights[f"{prefix}.q_coupling_cond.2.weight"],
        weights[f"{prefix}.q_coupling_cond.2.bias"],
    )
    alpha3_q, beta3_q, gamma3_q = mx.split(q_cond, [mix_dim, 2 * mix_dim], axis=-1)

    sc_norm = _layer_norm(
        c,
        weights[f"{prefix}.s_coupling_cond.0.weight"],
        weights[f"{prefix}.s_coupling_cond.0.bias"],
    )
    s_cond = _linear(
        _silu(sc_norm),
        weights[f"{prefix}.s_coupling_cond.2.weight"],
        weights[f"{prefix}.s_coupling_cond.2.bias"],
    )
    alpha3_s, beta3_s, gamma3_s = mx.split(s_cond, [mix_dim, 2 * mix_dim], axis=-1)

    # Both cross-stream updates read the layer's input (a, q) before mutation.
    a_to_q = _broadcast_tokens_to_atoms(a, token_idx_at_atom, is_padded_atom, multiplicity)
    s_to_q = mx.concatenate([a_to_q, q], axis=-1)
    dq = gamma3_q * _swiglu_transition(
        scale * _ada_ln(s_to_q, alpha3_q, beta3_q),
        weights,
        f"{prefix}.s_to_q_mixer",
        use_norm=False,
    )

    q_center = _gather_center_tokens_from_atomic(
        q, token_center_atom_index, token_pad_mask, multiplicity
    )
    q_to_s = mx.concatenate([q_center, a], axis=-1)
    ds = gamma3_s * _swiglu_transition(
        scale * _ada_ln(q_to_s, alpha3_s, beta3_s),
        weights,
        f"{prefix}.q_to_s_mixer",
        use_norm=False,
    )
    return q + dq, a + ds


def _atom_context_values(config: BioEmu2Config, atoms: int) -> int:
    # Windowed atom-pair features and their linear projections.
    queries = config.atoms_per_window_queries
    windows = (atoms + queries - 1) // queries
    return 4 * windows * queries * config.atoms_per_window_keys * config.atom_z


def _denoise_values(config: BioEmu2Config, tokens: int, atoms: int) -> int:
    # Include the normalized pairs needed on a miss, in addition to saved biases.
    token_attention = tokens**2 * (4 * config.token_attention_heads + config.a_z)
    atom_attention = atoms * config.atoms_per_window_keys * (
        4 * config.atom_attention_heads + config.atom_z
    )
    streams = 16 * (tokens * (config.a_s + config.token_s) + atoms * config.atom_s)
    return token_attention + atom_attention + streams


def _pair_bias_bytes(
    config: BioEmu2Config, batch: int, tokens: int, atoms: int, budget: int, *, repeated: bool,
) -> int:
    """Retain all layer projections only if they fit and will be used again."""
    budget = _validate_int_arg(budget, "pair_bias_cache_bytes", min_value=0)
    token = tokens**2 * config.token_attention_heads
    atom = atoms * config.atoms_per_window_keys * config.atom_attention_heads
    size = 4 * batch * config.diffusion_transformer_depth * (token + atom)
    return size if repeated and size <= budget else 0


def _admit_sampling(
    config: BioEmu2Config,
    batch: int,
    tokens: int,
    atoms: int,
    samples: int,
    chunk: int,
    steps: int,
    records: int,
    *,
    chunk_noise: bool,
    pair_bias_bytes: int,
    build_trunk: bool = False,
    build_context: bool = False,
) -> None:
    workspace = batch * chunk * _denoise_values(config, tokens, atoms)
    # Outputs, recorded coordinates and scores, and host stack/concatenation copies.
    retained = 2 * batch * samples * atoms * 3 * (1 + 2 * records)
    # The current noise chunk can coexist with its per-sample parts or staging array.
    noise = 2 * batch * chunk * (3 * atoms + steps * (3 * atoms + 7)) if chunk_noise else 0
    # Only charge inputs that the ensemble will create after this reservation.
    # They remain live alongside the projections and the largest denoising chunk.
    if build_trunk:
        retained += batch * (
            tokens * (config.s_input_dim + config.token_s)
            + tokens**2 * (2 * config.token_z + config.num_bins_distogram)
        )
    if build_context:
        retained += batch * (
            tokens**2 * config.a_z + 2 * atoms * config.atom_s
            + atoms * config.atoms_per_window_keys * config.atom_z
        )
    _admission.ensure_workspace(4 * (workspace + retained + noise + 8 * steps) + pair_bias_bytes)


def compute_trunk_embeddings(
    features: BioEmu2Features,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
    *,
    num_steps_recycle: int = 3,
) -> TrunkEmbeddings:
    """Run the input atom embedder, PairMixer trunk, and distogram head.

    Args:
        features: Batched input features produced by the BioEmu-2 featurizer.
        weights: Checkpoint parameter mapping with stripped key names.
        config: Model architecture configuration.
        num_steps_recycle: Number of recycling steps after the initial pass.

    Returns:
        Recycled trunk representations, top-level relative positions, and
        distogram logits.
    """
    template_coords = _as_mlx(features.template_coords, mx.float32)
    charge = _as_mlx(features.charge, mx.float32)
    element = _as_mlx(features.element, mx.int32)
    name_encoding = _as_mlx(features.name_encoding, mx.int32)
    ref_space_uid = _as_mlx(features.ref_space_uid, mx.int32)
    atom_pad_mask = _as_mlx(features.atom_pad_mask, mx.bool_)
    token_idx_at_atom = _as_mlx(features.token_idx_at_atom, mx.int32)
    token_pad_mask = _as_mlx(features.token_pad_mask, mx.bool_)
    res_type = _as_mlx(features.res_type, mx.int32)
    residue_index = _as_mlx(features.residue_index, mx.int32)
    asym_id = _as_mlx(features.asym_id, mx.int32)
    entity_id = _as_mlx(features.entity_id, mx.int32)
    sym_id = _as_mlx(features.sym_id, mx.int32)
    pocket_feature = _as_mlx(features.pocket_feature, mx.int32)
    method_feature = _as_mlx(features.method_feature, mx.int32)
    token_bonds = _as_mlx(features.token_bonds, mx.float32)
    contact_cond = _as_mlx(features.contact_conditioning, mx.float32)
    contact_thresh = _as_mlx(features.contact_threshold, mx.float32)
    msa = _as_mlx(features.msa, mx.float32)
    msa_mask = _as_mlx(features.msa_mask, mx.bool_)
    msa_paired = _as_mlx(features.msa_paired, mx.float32)
    has_deletion = _as_mlx(features.has_deletion, mx.float32)
    deletion_value = _as_mlx(features.deletion_value, mx.float32)
    deletion_mean = _as_mlx(features.deletion_mean, mx.float32)
    profile = _as_mlx(features.profile, mx.float32)

    num_tokens = token_pad_mask.shape[1]
    if num_tokens < 1:
        raise ValueError("features must contain at least one polymer token.")
    if int(template_coords.shape[0]) != int(token_pad_mask.shape[0]):
        raise ValueError(
            f"template_coords batch size ({int(template_coords.shape[0])}) must match "
            f"token_pad_mask batch size ({int(token_pad_mask.shape[0])})."
        )
    if int(msa.shape[2]) != num_tokens or int(msa.shape[3]) != config.num_msa_tokens:
        raise ValueError(
            f"msa shape {tuple(msa.shape)} is incompatible with num_tokens={num_tokens} "
            f"and num_msa_tokens={config.num_msa_tokens}."
        )
    batch, atoms = template_coords.shape[:2]
    # Pair representation, MSA activations, the largest dense outer product,
    # and independently windowed atom attention.
    pair_channels = 16 * config.token_z + config.num_bins_distogram
    if config.msa_blocks:
        pair_channels += 2 * _OPM_HIDDEN_DIM**2
    msa_values = msa.shape[1] * num_tokens * (8 * config.msa_s + config.num_msa_tokens)
    trunk_values = num_tokens**2 * pair_channels + msa_values + _atom_context_values(config, atoms)
    _TRUNK_ADMISSION.check(4 * batch * trunk_values)
    is_padded_atom = ~atom_pad_mask
    pair_mask = token_pad_mask[:, :, None] & token_pad_mask[:, None, :]

    enc_prefix = "input_embedder.atom_attention_encoder"
    c_atom, q_atom, p_atom = _atom_encoder_static(
        template_coords,
        charge,
        element,
        name_encoding,
        ref_space_uid,
        atom_pad_mask,
        token_idx_at_atom,
        weights,
        enc_prefix,
        config,
        structure_prediction=False,
    )
    for layer_idx in range(config.atom_encoder_depth):
        q_atom = _conditioned_transformer_layer(
            q_atom,
            p_atom,
            c_atom,
            atom_pad_mask,
            weights,
            f"{enc_prefix}.atom_encoder_layers.{layer_idx}.transformer_layer",
            layer_index=layer_idx,
            use_lns=config.use_lns,
            multiplicity=1,
            windowed=True,
            window_queries=config.atoms_per_window_queries,
            window_keys=config.atoms_per_window_keys,
        )
    atom_tok = _relu(_linear(q_atom, weights[f"{enc_prefix}.atom_to_token_trans.0.weight"]))
    a_tok = _scatter_mean_atoms_to_tokens(
        atom_tok, token_idx_at_atom, is_padded_atom, num_tokens, multiplicity=1
    )

    s_inputs = mx.concatenate(
        [
            a_tok,
            _one_hot(res_type, config.num_token_types, mx.float32),
            profile,
            deletion_mean[..., None],
            _one_hot(pocket_feature, config.num_pocket_classes, mx.float32),
        ],
        axis=-1,
    )

    seq_prefix = "sequence_embedder"
    s_init = _linear(s_inputs, weights[f"{seq_prefix}.s_init.weight"])
    z_init = (
        _linear(s_inputs, weights[f"{seq_prefix}.z_init_1.weight"])[:, :, None, :]
        + _linear(s_inputs, weights[f"{seq_prefix}.z_init_2.weight"])[:, None, :, :]
    )

    if config.use_method_conditioning:
        safe_method = mx.maximum(method_feature, 0)
        single_method = weights[f"{seq_prefix}.method_conditioning.embedding.weight"][safe_method]
        s_init = s_init + mx.where(token_pad_mask[..., None], single_method, 0.0)
        if config.embed_method_into_pairs:
            pm = weights[f"{seq_prefix}.method_conditioning.pair_embedding.weight"][safe_method]
            pair_method = pm[:, :, None, :] + pm[:, None, :, :]
            z_init = z_init + mx.where(pair_mask[..., None], pair_method, 0.0)

    z_init = z_init + _rel_pos_encoder(
        asym_id,
        entity_id,
        residue_index,
        sym_id,
        weights,
        f"{seq_prefix}.rel_pos",
        config.r_max,
        config.s_max,
    )
    z_init = z_init + _linear(token_bonds, weights[f"{seq_prefix}.token_bonds.weight"])
    if config.use_contact_conditioning:
        z_init = z_init + _contact_conditioning(
            contact_cond,
            contact_thresh,
            pair_mask,
            weights,
            f"{seq_prefix}.contact_conditioning",
        )

    msa_parts = [msa, has_deletion[..., None], deletion_value[..., None]]
    if config.use_paired_feature:
        msa_parts.append(msa_paired[..., None])
    msa_raw = mx.concatenate(msa_parts, axis=-1)
    m_base = _linear(msa_raw, weights[f"{seq_prefix}.msa_module.msa_proj.weight"]) + _linear(
        s_inputs, weights[f"{seq_prefix}.msa_module.s_proj.weight"]
    )[:, None, :, :]

    s = mx.zeros_like(s_init)
    z = mx.zeros_like(z_init)
    for _ in range(num_steps_recycle + 1):
        s_rec = _layer_norm(
            s,
            weights[f"{seq_prefix}.s_norm.weight"],
            weights[f"{seq_prefix}.s_norm.bias"],
        )
        z_rec = _layer_norm(
            z,
            weights[f"{seq_prefix}.z_norm.weight"],
            weights[f"{seq_prefix}.z_norm.bias"],
        )
        s = s_init + _linear(s_rec, weights[f"{seq_prefix}.s_recycle.weight"])
        z = z_init + _linear(z_rec, weights[f"{seq_prefix}.z_recycle.weight"])

        m = m_base
        for idx in range(config.msa_blocks):
            layer_prefix = f"{seq_prefix}.msa_module.layers.{idx}"
            m = m + _pair_weighted_averaging(
                m, z, pair_mask, weights, f"{layer_prefix}.pair_weighted_averaging"
            )
            m = m + _swiglu_transition(m, weights, f"{layer_prefix}.msa_transition", use_norm=True)
            z = z + _outer_product_mean(
                m, msa_mask, weights, f"{layer_prefix}.outer_product_mean"
            )
            z = z + _triangle_multiplication(
                z, pair_mask, weights, f"{layer_prefix}.tri_mul_out", outgoing=True
            )
            z = z + _triangle_multiplication(
                z, pair_mask, weights, f"{layer_prefix}.tri_mul_in", outgoing=False
            )
            z = z + _swiglu_transition(z, weights, f"{layer_prefix}.z_transition", use_norm=True)

        for idx in range(config.pairmixer_blocks):
            layer_prefix = f"{seq_prefix}.pairmixer_module.layers.{idx}"
            z = z + _triangle_multiplication(
                z, pair_mask, weights, f"{layer_prefix}.tri_mul_out", outgoing=True
            )
            z = z + _triangle_multiplication(
                z, pair_mask, weights, f"{layer_prefix}.tri_mul_in", outgoing=False
            )
            z = z + _swiglu_transition(z, weights, f"{layer_prefix}.transition_z", use_norm=True)
            if (idx + 1) % _PAIRMIXER_EVAL_INTERVAL == 0:
                mx.eval(z)
        mx.eval(s, z)

    rel_pos = _rel_pos_encoder(
        asym_id,
        entity_id,
        residue_index,
        sym_id,
        weights,
        "rel_pos",
        config.r_max,
        config.s_max,
    )
    z_sym = z + mx.swapaxes(z, 1, 2)
    distogram = _linear(
        z_sym,
        weights["distogram_module.distogram.weight"],
        weights["distogram_module.distogram.bias"],
    )
    mx.eval(s_inputs, s, z, rel_pos, distogram)
    return TrunkEmbeddings(
        s_inputs=s_inputs,
        s_trunk=s,
        z_trunk=z,
        relative_position_encoding=rel_pos,
        distogram=distogram,
        method_feature=np.asarray(features.method_feature, dtype=np.int32),
    )


def compute_static_context(
    features: BioEmu2Features,
    trunk: TrunkEmbeddings,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
) -> StaticContext:
    """Compute noise-independent diffusion conditioning tensors.

    Args:
        features: Batched input features produced by the BioEmu-2 featurizer.
        trunk: Trunk embeddings returned by ``compute_trunk_embeddings``.
        weights: Checkpoint parameter mapping with stripped key names.
        config: Model architecture configuration.

    Returns:
        Precomputed pairwise conditioning and static atom features reused
        across denoising steps.
    """
    template_coords = _as_mlx(features.template_coords, mx.float32)
    charge = _as_mlx(features.charge, mx.float32)
    element = _as_mlx(features.element, mx.int32)
    name_encoding = _as_mlx(features.name_encoding, mx.int32)
    ref_space_uid = _as_mlx(features.ref_space_uid, mx.int32)
    atom_pad_mask = _as_mlx(features.atom_pad_mask, mx.bool_)
    token_idx_at_atom = _as_mlx(features.token_idx_at_atom, mx.int32)
    token_pad_mask = _as_mlx(features.token_pad_mask, mx.bool_)
    if int(trunk.s_trunk.shape[0]) != int(template_coords.shape[0]):
        raise ValueError(
            f"trunk batch size ({int(trunk.s_trunk.shape[0])}) must match "
            f"features batch size ({int(template_coords.shape[0])})."
        )
    if int(trunk.s_trunk.shape[1]) != int(token_pad_mask.shape[1]):
        raise ValueError(
            f"trunk token length ({int(trunk.s_trunk.shape[1])}) must match "
            f"features token length ({int(token_pad_mask.shape[1])})."
        )

    batch, atoms = template_coords.shape[:2]
    tokens = token_pad_mask.shape[1]
    static_values = 8 * tokens**2 * config.token_z + _atom_context_values(config, atoms)
    _STATIC_ADMISSION.check(4 * batch * static_values)
    z_cond = _pairwise_conditioner(
        trunk.z_trunk, trunk.relative_position_encoding, weights, config
    )
    c_atom, q_init, p_atom = _atom_encoder_static(
        template_coords,
        charge,
        element,
        name_encoding,
        ref_space_uid,
        atom_pad_mask,
        token_idx_at_atom,
        weights,
        "structure_module.atom_feature_embedder",
        config,
        structure_prediction=True,
        s_trunk=trunk.s_trunk,
        z_trunk=trunk.z_trunk,
    )
    mx.eval(z_cond, c_atom, q_init, p_atom)
    return StaticContext(z_cond=z_cond, c_atom=c_atom, q_init=q_init, p_atom=p_atom)


def denoise_step(
    features: BioEmu2Features,
    trunk: TrunkEmbeddings,
    static_context: StaticContext,
    coords: mx.array,
    sigmas: mx.array,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
    *,
    multiplicity: int = 1,
    _static_features: _DenoiseStaticFeatures | None = None,
) -> DenoiseOutput:
    """Evaluate one preconditioned BioMoaC denoising step.

    Args:
        features: Batched input features produced by the BioEmu-2 featurizer.
        trunk: Trunk embeddings returned by ``compute_trunk_embeddings``.
        static_context: Static diffusion context from ``compute_static_context``.
        coords: Noisy atom coordinates with shape ``(B * multiplicity, N_pad, 3)``.
        sigmas: Noise levels with shape ``(B * multiplicity,)``.
        weights: Checkpoint parameter mapping with stripped key names.
        config: Model architecture configuration.
        multiplicity: Number of independent samples sharing the trunk batch.
        _static_features: Optional pre-converted static MLX feature cache reused
            across steps inside ``run_edm_sampler``.

    Returns:
        Preconditioned denoised coordinates and raw score network output.
    """
    if multiplicity < 1:
        msg = f"multiplicity must be >= 1, got {multiplicity}."
        raise ValueError(msg)

    if _static_features is None:
        static_feats = _prepare_denoise_static_features(features, multiplicity)
    else:
        if _static_features.multiplicity != multiplicity:
            raise ValueError(
                f"_static_features multiplicity ({_static_features.multiplicity}) must match "
                f"multiplicity ({multiplicity})."
            )
        static_feats = _static_features

    pair_bias_cache = static_feats.pair_bias_cache
    if pair_bias_cache is not None:
        pair_bias_cache.check_inputs(features, static_context, weights, config)

    atom_pad_mask = static_feats.atom_pad_mask
    is_padded_atom = static_feats.is_padded_atom
    atom_mask_exp = static_feats.atom_mask_exp
    token_pad_mask = static_feats.token_pad_mask
    token_idx_at_atom = static_feats.token_idx_at_atom
    token_center_atom_index = static_feats.token_center_atom_index
    cond_coords_exp = static_feats.cond_coords_exp
    is_dyn_exp = static_feats.is_dyn_exp
    dt_exp = static_feats.dt_exp

    batch_base = static_feats.batch_base
    num_atoms = static_feats.num_atoms
    num_tokens = static_feats.num_tokens
    if int(trunk.s_trunk.shape[0]) != batch_base:
        raise ValueError(
            f"trunk batch dimension ({int(trunk.s_trunk.shape[0])}) must match "
            f"features batch dimension ({batch_base})."
        )
    if int(trunk.s_trunk.shape[1]) != num_tokens:
        raise ValueError(
            f"trunk token length ({int(trunk.s_trunk.shape[1])}) must match "
            f"features token length ({num_tokens})."
        )
    if int(static_context.c_atom.shape[0]) != batch_base:
        raise ValueError(
            f"static_context batch dimension ({int(static_context.c_atom.shape[0])}) must match "
            f"features batch dimension ({batch_base})."
        )
    if int(static_context.c_atom.shape[1]) != num_atoms:
        raise ValueError(
            f"static_context atom count ({int(static_context.c_atom.shape[1])}) must match "
            f"features padded atom count ({num_atoms})."
        )
    if (
        int(static_context.z_cond.shape[0]) != batch_base
        or int(static_context.z_cond.shape[1]) != num_tokens
        or int(static_context.z_cond.shape[2]) != num_tokens
    ):
        raise ValueError(
            f"static_context.z_cond leading shape ({tuple(static_context.z_cond.shape[:3])}) "
            f"must match features ({batch_base}, {num_tokens}, {num_tokens})."
        )
    expected_coords_shape = (batch_base * multiplicity, num_atoms, 3)
    if tuple(coords.shape) != expected_coords_shape:
        raise ValueError(
            f"coords must have shape {expected_coords_shape}, got {tuple(coords.shape)}."
        )
    expected_sigmas_shape = (batch_base * multiplicity,)
    if tuple(sigmas.shape) != expected_sigmas_shape:
        raise ValueError(
            f"sigmas must have shape {expected_sigmas_shape}, got {tuple(sigmas.shape)}."
        )

    if _static_features is None:
        _DENOISE_ADMISSION.check(
            4 * batch_base * int(multiplicity) * _denoise_values(config, num_tokens, num_atoms)
        )
    coords_f = coords.astype(mx.float32)
    sigmas_f = sigmas.astype(mx.float32)
    c_in = _c_in(sigmas_f, config.sigma_data)[:, None, None]
    c_out = _c_out(sigmas_f, config.sigma_data)[:, None, None]
    c_skip = _c_skip(sigmas_f, config.sigma_data)[:, None, None]
    times = _c_noise(sigmas_f, config.sigma_data)

    r_noisy = mx.where(atom_mask_exp[..., None], c_in * coords_f, 0.0)
    c = _single_conditioner(
        trunk.s_trunk, trunk.s_inputs, times, dt_exp, is_dyn_exp, weights, config, multiplicity
    )

    embed_prefix = "structure_module.atom_feature_embedder"
    q = (
        mx.repeat(static_context.q_init, multiplicity, axis=0)
        if multiplicity > 1
        else static_context.q_init
    )
    q = q + _linear(r_noisy, weights[f"{embed_prefix}.r_to_q_trans.weight"])
    if config.use_dynamics_conditioning:
        cond_contrib = _linear(cond_coords_exp, weights[f"{embed_prefix}.cond_to_q_trans.weight"])
        if config.downscale_condition_contrib:
            gate = _multi_exponential_gate(
                dt_exp,
                weights[f"{embed_prefix}.dt_gate_embed.taus"],
                weights[f"{embed_prefix}.dt_gate_log_w"],
            )
            cond_contrib = cond_contrib * gate[..., None]
        cond_contrib = mx.where(is_dyn_exp[..., None], cond_contrib, 0.0)
        q = q + cond_contrib

    s_trunk_norm = _layer_norm(
        trunk.s_trunk,
        weights["structure_module.s_trunk_to_a.0.weight"],
        weights["structure_module.s_trunk_to_a.0.bias"],
    )
    a = _linear(s_trunk_norm, weights["structure_module.s_trunk_to_a.1.weight"])
    if multiplicity > 1:
        a = mx.repeat(a, multiplicity, axis=0)
    r_noisy_token = _gather_center_tokens_from_atomic(
        r_noisy, token_center_atom_index, token_pad_mask, multiplicity
    )
    a = a + _linear(r_noisy_token, weights["structure_module.r_token_to_a.weight"])

    c_to_q = _broadcast_tokens_to_atoms(c, token_idx_at_atom, is_padded_atom, multiplicity)
    for layer_idx in range(config.diffusion_transformer_depth):
        layer_prefix = f"structure_module.layers.{layer_idx}"
        q = _conditioned_transformer_layer(
            q,
            static_context.p_atom,
            c_to_q,
            atom_pad_mask,
            weights,
            f"{layer_prefix}.atom_block.transformer_layer",
            layer_index=layer_idx,
            use_lns=config.use_lns,
            multiplicity=multiplicity,
            windowed=True,
            window_queries=config.atoms_per_window_queries,
            window_keys=config.atoms_per_window_keys,
            pair_bias_cache=pair_bias_cache,
        )
        a = _conditioned_transformer_layer(
            a,
            static_context.z_cond,
            c,
            token_pad_mask,
            weights,
            f"{layer_prefix}.token_block",
            layer_index=layer_idx,
            use_lns=config.use_lns,
            multiplicity=multiplicity,
            windowed=False,
            pair_bias_cache=pair_bias_cache,
        )
        q, a = _dual_stream_coupling(
            q,
            a,
            c,
            c_to_q,
            token_idx_at_atom,
            is_padded_atom,
            token_center_atom_index,
            token_pad_mask,
            weights,
            f"{layer_prefix}.coupling",
            config,
            layer_index=layer_idx,
            multiplicity=multiplicity,
        )

    readout_prefix = "structure_module.readout"
    a_hidden = _broadcast_tokens_to_atoms(
        _linear(a, weights[f"{readout_prefix}.s_to_hidden.weight"]),
        token_idx_at_atom,
        is_padded_atom,
        multiplicity,
    )
    hidden = _linear(q, weights[f"{readout_prefix}.q_to_hidden.weight"]) + a_hidden
    hidden = _layer_norm(hidden, weights[f"{readout_prefix}.to_out.0.weight"], None)
    raw_score = _linear(hidden, weights[f"{readout_prefix}.to_out.1.weight"])
    denoised = c_skip * coords_f + c_out * raw_score
    return DenoiseOutput(denoised_coords=denoised, raw_score=raw_score)


def edm_sample_schedule(
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    sigma_data: float,
    rho: int = 7,
) -> mx.array:
    """Build the Karras EDM noise schedule ending in zero.

    Args:
        num_steps: Number of denoising steps.
        sigma_min: Minimum normalized noise level.
        sigma_max: Maximum normalized noise level.
        sigma_data: Data standard deviation scaling factor.
        rho: Schedule curvature exponent.

    Returns:
        Float32 array of shape ``(num_steps + 1,)`` ending with ``0.0``.
    """
    if num_steps < 1:
        msg = f"num_steps must be >= 1, got {num_steps}."
        raise ValueError(msg)
    if num_steps == 1:
        return mx.array([sigma_max * sigma_data, 0.0], dtype=mx.float32)
    steps = np.arange(num_steps, dtype=np.float64)
    ramp = steps / float(num_steps - 1)
    inv_rho = 1.0 / float(rho)
    sigmas = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    sigmas = sigmas * sigma_data
    out = np.concatenate([sigmas, np.zeros(1, dtype=np.float64)]).astype(np.float32)
    return mx.array(out, dtype=mx.float32)


def _matmul_transpose_no_tf32(a: mx.array, b: mx.array) -> mx.array:
    """Compute ``a @ b.T`` in FP32 via broadcast multiply and sum without TF32."""
    return mx.sum(a[..., :, None, :] * b[..., None, :, :], axis=-1)


def _horn_kabsch_rotation_mx(cov: mx.array) -> mx.array:
    """Compute proper batched SO(3) Kabsch rotations via Horn's 4x4 Jacobi solver.

    Maximizes ``Tr(R^T cov)`` over ``R in SO(3)`` purely in MLX FP32 ops with no
    host synchronization and no TF32 matrix multiplication.
    """
    batch = cov.shape[0]
    if batch == 0:
        return mx.zeros((0, 3, 3), dtype=mx.float32)
    finite_mask = mx.all(mx.isfinite(cov), axis=(-2, -1))
    cov_safe = mx.where(mx.isfinite(cov), cov, mx.zeros_like(cov))
    max_abs = mx.max(mx.abs(cov_safe), axis=(-2, -1))
    valid = finite_mask & (max_abs > 1e-30)
    scale = mx.where(valid, max_abs, mx.ones_like(max_abs))[:, None, None]
    m = cov_safe / scale

    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    # Symmetric 4x4 Horn-Davenport matrix stored as 4x4 scalar channels.
    k00 = m00 + m11 + m22
    k11 = m00 - m11 - m22
    k22 = -m00 + m11 - m22
    k33 = -m00 - m11 + m22
    k01 = m21 - m12
    k02 = m02 - m20
    k03 = m10 - m01
    k12 = m01 + m10
    k13 = m02 + m20
    k23 = m12 + m21

    a = [
        [k00, k01, k02, k03],
        [k01, k11, k12, k13],
        [k02, k12, k22, k23],
        [k03, k13, k23, k33],
    ]
    ones = mx.ones((batch,), dtype=mx.float32)
    zeros = mx.zeros((batch,), dtype=mx.float32)
    v = [
        [ones, zeros, zeros, zeros],
        [zeros, ones, zeros, zeros],
        [zeros, zeros, ones, zeros],
        [zeros, zeros, zeros, ones],
    ]

    pairs = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
    for _ in range(7):
        for p, q in pairs:
            apq = a[p][q]
            app = a[p][p]
            aqq = a[q][q]
            active = mx.abs(apq) > 1e-12
            apq_safe = mx.where(active, apq, ones)
            tau = (aqq - app) / (2.0 * apq_safe)
            sign_tau = mx.where(tau >= 0.0, ones, -ones)
            t = mx.where(active, sign_tau / (mx.abs(tau) + mx.sqrt(1.0 + tau * tau)), zeros)
            c = mx.rsqrt(1.0 + t * t)
            s = t * c

            # Symmetric Jacobi similarity transform A <- G^T A G.
            new_app = c * c * app - 2.0 * s * c * apq + s * s * aqq
            new_aqq = s * s * app + 2.0 * s * c * apq + c * c * aqq
            a[p][p] = new_app
            a[q][q] = new_aqq
            a[p][q] = zeros
            a[q][p] = zeros
            for r in range(4):
                if r in (p, q):
                    continue
                arp = a[r][p]
                arq = a[r][q]
                nrp = c * arp - s * arq
                nrq = s * arp + c * arq
                a[r][p] = nrp
                a[p][r] = nrp
                a[r][q] = nrq
                a[q][r] = nrq
            # Accumulate eigenvector columns V <- V G.
            for r in range(4):
                vrp = v[r][p]
                vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq

    diag = mx.stack([a[0][0], a[1][1], a[2][2], a[3][3]], axis=-1)
    best_idx = mx.argmax(diag, axis=-1)
    mask_best = (mx.arange(4, dtype=best_idx.dtype)[None, :] == best_idx[:, None]).astype(
        mx.float32
    )
    v_mat = mx.stack([mx.stack(row, axis=-1) for row in v], axis=-2)
    q_best = mx.sum(v_mat * mask_best[:, None, :], axis=-1)
    rot = _quaternion_to_matrix(q_best)
    eye3 = mx.broadcast_to(mx.eye(3, dtype=mx.float32), (batch, 3, 3))
    rot_finite = valid & mx.all(mx.isfinite(rot), axis=(-2, -1))
    return mx.where(rot_finite[:, None, None], rot, eye3)


def weighted_rigid_align(
    source_coords: mx.array,
    dest_coords: mx.array,
    weights: mx.array,
    mask: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Align ``source_coords`` onto ``dest_coords`` via batched MLX Horn-Kabsch alignment.

    Args:
        source_coords: Mobile coordinates with shape ``(B, N, 3)``.
        dest_coords: Target coordinates with shape ``(B, N, 3)``.
        weights: Non-negative per-atom weights with shape ``(B, N)``.
        mask: Boolean or float atom validity mask with shape ``(B, N)``.

    Returns:
        Tuple ``(aligned_coords, rotation, translation)`` where ``rotation``
        is a proper ``SO(3)`` matrix with shape ``(B, 3, 3)`` and
        ``aligned_coords = source_coords @ rotation.T + translation[:, None, :]``.
    """
    src = source_coords.astype(mx.float32)
    dst = dest_coords.astype(mx.float32)
    w = (weights.astype(mx.float32) * mask.astype(mx.float32))[..., None]
    w_sum = mx.maximum(mx.sum(w, axis=1, keepdims=True), 1e-12)

    src_centroid = mx.sum(w * src, axis=1, keepdims=True) / w_sum
    dst_centroid = mx.sum(w * dst, axis=1, keepdims=True) / w_sum
    src_c = src - src_centroid
    dst_c = dst - dst_centroid

    cov = matmul_fp32(mx.swapaxes(w * dst_c, -1, -2), src_c)
    rotation = _horn_kabsch_rotation_mx(cov)

    aligned = _matmul_transpose_no_tf32(src_c, rotation) + dst_centroid
    translation = (dst_centroid - _matmul_transpose_no_tf32(src_centroid, rotation)).squeeze(1)
    return aligned, rotation, translation


def _quaternion_to_matrix(quaternions: mx.array) -> mx.array:
    """Convert normalized quaternions ``(r, i, j, k)`` to 3x3 rotation matrices."""
    r = quaternions[..., 0]
    i = quaternions[..., 1]
    j = quaternions[..., 2]
    k = quaternions[..., 3]
    two_s = 2.0 / mx.maximum(mx.sum(quaternions * quaternions, axis=-1), 1e-12)

    m00 = 1.0 - two_s * (j * j + k * k)
    m01 = two_s * (i * j - k * r)
    m02 = two_s * (i * k + j * r)
    m10 = two_s * (i * j + k * r)
    m11 = 1.0 - two_s * (i * i + k * k)
    m12 = two_s * (j * k - i * r)
    m20 = two_s * (i * k - j * r)
    m21 = two_s * (j * k + i * r)
    m22 = 1.0 - two_s * (i * i + j * j)
    row0 = mx.stack([m00, m01, m02], axis=-1)
    row1 = mx.stack([m10, m11, m12], axis=-1)
    row2 = mx.stack([m20, m21, m22], axis=-1)
    return mx.stack([row0, row1, row2], axis=-2)


def compute_random_augmentation_from_noise(
    quat_noise: mx.array,
    trans_noise: mx.array,
    *,
    s_trans: float = 1.0,
) -> tuple[mx.array, mx.array]:
    """Build random rigid rotations and translations from Gaussian noise draws.

    Args:
        quat_noise: Standard normal quaternion draws with shape ``(B, 4)``.
        trans_noise: Standard normal translation draws with shape ``(B, 1, 3)``
            or ``(B, 3)``.
        s_trans: Translation standard deviation multiplier.

    Returns:
        Tuple ``(rotation, translation)`` with shapes ``(B, 3, 3)`` and ``(B, 1, 3)``.
    """
    q = quat_noise.astype(mx.float32)
    norm = mx.sqrt(mx.sum(q * q, axis=-1))
    valid = norm > 0.0
    sign = mx.where(q[:, 0] < 0.0, -1.0, 1.0)
    safe_denom = mx.where(valid, norm * sign, 1.0)[:, None]
    q_norm = mx.where(valid[:, None], q / safe_denom, mx.array([[1.0, 0.0, 0.0, 0.0]]))
    rotation = _quaternion_to_matrix(q_norm)

    translation = trans_noise.astype(mx.float32)
    if translation.ndim == 2:
        translation = translation[:, None, :]
    translation = translation * s_trans
    return rotation, translation


def augment_coordinates(
    coords: mx.array,
    rotation: mx.array,
    translation: mx.array,
    mask: mx.array,
) -> mx.array:
    """Center coordinates on valid atoms and apply a rigid augmentation.

    Args:
        coords: Input coordinates with shape ``(..., N, 3)``.
        rotation: Rotation matrices with shape ``(..., 3, 3)``.
        translation: Translations with shape ``(..., 1, 3)`` or ``(..., 3)``.
        mask: Atom validity mask with shape ``(..., N)`` or ``(..., N, 1)``.

    Returns:
        Augmented coordinates matching ``coords.shape``.
    """
    coords_f = coords.astype(mx.float32)
    mask_f = mask.astype(mx.float32)
    if mask_f.ndim == coords_f.ndim - 1:
        mask_f = mask_f[..., None]
    denom = mx.maximum(mx.sum(mask_f, axis=-2, keepdims=True), 1e-12)
    center = mx.sum(coords_f * mask_f, axis=-2, keepdims=True) / denom
    centered = coords_f - center

    trans_f = translation.astype(mx.float32)
    if trans_f.ndim == coords_f.ndim - 1:
        trans_f = trans_f[..., None, :]
    return matmul_fp32(centered, rotation.astype(mx.float32)) + trans_f


def _validate_int_arg(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate a non-boolean integer scalar and optional inclusive bounds."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {value!r}.")
    result = int(value)
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}.")
    return result


def _validate_float_arg(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    """Validate a finite non-boolean floating-point scalar and optional lower bound."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite non-boolean real number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and result <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {result}.")
        if not strict_min and result < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {result}.")
    return result


def _validate_mode(mode: object) -> str:
    """Validate a BioEmu-2 inference mode string."""
    if not isinstance(mode, str) or mode not in BIOEMU2_MODE_METHOD_IDS:
        supported = ", ".join(sorted(BIOEMU2_MODE_METHOD_IDS))
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of: {supported}.")
    return mode


def _validate_record_steps(
    record_steps: Sequence[int] | None,
    num_steps: int,
) -> tuple[int, ...] | None:
    """Validate strictly increasing denoising step indices in ``[0, num_steps)``."""
    if record_steps is None:
        return None
    if isinstance(record_steps, (str, bytes, bytearray)) or not isinstance(record_steps, Sequence):
        raise ValueError("record_steps must be a sequence of integers or None.")
    if len(record_steps) == 0:
        raise ValueError("record_steps must not be empty when provided.")

    validated: list[int] = []
    prev: int | None = None
    for idx, raw_step in enumerate(record_steps):
        step = _validate_int_arg(
            raw_step,
            f"record_steps[{idx}]",
            min_value=0,
            max_value=num_steps - 1,
        )
        if prev is not None and step <= prev:
            raise ValueError(
                "record_steps must contain unique integers in strictly increasing order."
            )
        validated.append(step)
        prev = step
    return tuple(validated)


def _freeze_ro(arr: np.ndarray, *, dtype: np.dtype[object] | type = np.float32) -> np.ndarray:
    """Copy a NumPy array into a contiguous read-only buffer."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _freeze_ro_owned(arr: np.ndarray) -> np.ndarray:
    """Mark a newly allocated contiguous NumPy array read-only without copying."""
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


def run_edm_sampler(
    features: BioEmu2Features,
    trunk: TrunkEmbeddings,
    static_context: StaticContext,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
    *,
    num_samples: int = 1,
    seed: int = 0,
    num_steps: int = 200,
    step_scale: float | None = None,
    noise_scale: float = DEFAULT_EDM_NOISE_SCALE,
    rho: int = DEFAULT_EDM_RHO,
    gamma_0: float = DEFAULT_EDM_GAMMA_0,
    gamma_min: float = DEFAULT_EDM_GAMMA_MIN,
    alignment_reverse_diff: bool = True,
    injected_noise: Mapping[str, np.ndarray | mx.array] | None = None,
    record_steps: Sequence[int] | None = None,
    mode: Literal["structure", "equilibrium"] | None = None,
    pair_bias_cache_bytes: int = DEFAULT_PAIR_BIAS_CACHE_BYTES,
    _pair_bias_cache: _PairBiasCache | None = None,
) -> SamplingDiagnostics:
    """Run the unsteered BioEmu-2 EDM reverse diffusion sampler.

    All linear projections and attention matrix products inside the sampler
    route through exact FP32 helpers so Metal GPUs do not silently downgrade
    to TF32 when ``MLX_ENABLE_TF32`` is unset.

    Args:
        features: Batched input features produced by the BioEmu-2 featurizer.
        trunk: Trunk embeddings returned by ``compute_trunk_embeddings``.
        static_context: Static diffusion context from ``compute_static_context``.
        weights: Checkpoint parameter mapping with stripped key names.
        config: Model architecture configuration.
        num_samples: Multiplicity of independent samples drawn per trunk item.
        seed: Seed for deterministic NumPy Gaussian noise generation.
        num_steps: Number of EDM denoising steps.
        step_scale: Reverse-step multiplier. Defaults to ``1.5`` when ``mode``
            is omitted or ``"structure"``, and ``1.0`` when ``mode="equilibrium"``.
        noise_scale: Multiplier on stochastic noise injection at each step.
        rho: Karras schedule curvature exponent.
        gamma_0: Stochasticity factor when ``sigma_t > gamma_min``.
        gamma_min: Minimum noise level for stochastic churn.
        alignment_reverse_diff: Whether to rigidly align noisy coordinates to
            the denoised prediction before taking the Euler step.
        injected_noise: Optional mapping supplying deterministic float32 arrays
            under keys ``"init_noise"`` ``(B*M, N_pad, 3)``, ``"quat_gauss"``
            ``(num_steps, B*M, 4)``, ``"trans_gauss"``
            ``(num_steps, B*M, 1, 3)``, and ``"eps_gauss"``
            ``(num_steps, B*M, N_pad, 3)``.
        record_steps: Optional strictly increasing sequence of step indices in
            ``[0, num_steps)`` at which to capture ``trajectory_coords``,
            ``trajectory_denoised``, and ``trajectory_sigmas``.
        mode: Optional verified BioEmu-2 mode (``"structure"`` or
            ``"equilibrium"``) used to resolve default ``step_scale`` when
            ``step_scale`` is ``None``.
        pair_bias_cache_bytes: Maximum bytes of static FP32 attention biases
            retained across steps. Defaults to 64 MiB. Zero or a budget below
            the complete set of projections recomputes them on every step.
        _pair_bias_cache: Internal storage shared by chunks of this ensemble.

    Returns:
        Sampled coordinates together with per-step active memory, peak MLX
        memory, and optional denoising trajectory snapshots.
    """
    num_samples = _validate_int_arg(num_samples, "num_samples", min_value=1)
    seed = _validate_int_arg(seed, "seed")
    num_steps = _validate_int_arg(num_steps, "num_steps", min_value=1)
    rho = _validate_int_arg(rho, "rho", min_value=1)
    if mode is not None:
        resolved_mode = _validate_mode(mode)
        default_scale = BIOEMU2_MODE_STEP_SCALES[resolved_mode]
        expected_method_id = BIOEMU2_MODE_METHOD_IDS[resolved_mode]
        feat_methods = np.asarray(features.method_feature, dtype=np.int32)
        if not np.all(feat_methods == expected_method_id):
            found = sorted(set(int(v) for v in feat_methods.flat))
            raise ValueError(
                f"features.method_feature ({found}) does not match mode={resolved_mode!r} "
                f"(expected method_feature={expected_method_id})."
            )
        if trunk.method_feature is not None and not np.all(
            trunk.method_feature == expected_method_id
        ):
            found = sorted(set(int(v) for v in trunk.method_feature.flat))
            raise ValueError(
                f"trunk.method_feature ({found}) does not match mode={resolved_mode!r} "
                f"(expected method_feature={expected_method_id})."
            )
    else:
        default_scale = BIOEMU2_MODE_STEP_SCALES["structure"]
    resolved_step_scale = (
        default_scale
        if step_scale is None
        else _validate_float_arg(step_scale, "step_scale", min_value=0.0, strict_min=True)
    )
    noise_scale = _validate_float_arg(noise_scale, "noise_scale", min_value=0.0, strict_min=False)
    gamma_0 = _validate_float_arg(gamma_0, "gamma_0", min_value=0.0, strict_min=False)
    gamma_min = _validate_float_arg(gamma_min, "gamma_min")
    validated_record_steps = _validate_record_steps(record_steps, num_steps)
    record_step_set = (
        frozenset(validated_record_steps) if validated_record_steps is not None else frozenset()
    )

    batch, atoms = features.atom_mask.shape
    tokens = features.token_pad_mask.shape[1]
    bias_bytes = _pair_bias_bytes(
        config, batch, tokens, atoms, pair_bias_cache_bytes,
        repeated=num_steps > 1 or _pair_bias_cache is not None,
    )
    _admit_sampling(
        config, batch, tokens, atoms, num_samples, num_samples, num_steps, len(record_step_set),
        chunk_noise=injected_noise is not None,
        pair_bias_bytes=bias_bytes,
    )
    if _pair_bias_cache is not None:
        if _pair_bias_cache.capacity != bias_bytes:
            raise ValueError("pair bias cache does not match the sampler budget")
        _pair_bias_cache.check_inputs(features, static_context, weights, config)
    elif bias_bytes:
        _pair_bias_cache = _PairBiasCache(features, static_context, weights, config, bias_bytes)
    static_features = _prepare_denoise_static_features(features, num_samples, _pair_bias_cache)
    batch_base = static_features.batch_base
    num_atoms = static_features.num_atoms
    batch_total = batch_base * num_samples
    atom_mask_f = static_features.atom_mask_exp.astype(mx.float32)
    mx.eval(
        static_features.atom_pad_mask,
        static_features.is_padded_atom,
        static_features.atom_mask_exp,
        static_features.token_pad_mask,
        static_features.token_idx_at_atom,
        static_features.token_center_atom_index,
        static_features.cond_coords_exp,
        static_features.is_dyn_exp,
        static_features.dt_exp,
        atom_mask_f,
    )

    sigmas_mx = edm_sample_schedule(
        num_steps, config.sigma_min, config.sigma_max, config.sigma_data, rho=rho
    )
    sigmas = np.asarray(sigmas_mx, dtype=np.float32)
    gammas = np.where(sigmas > gamma_min, gamma_0, 0.0).astype(np.float32)

    root_seed_u64 = int(np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0])
    step_keys = mx.random.split(mx.random.key(root_seed_u64), 1 + 3 * num_steps)

    if injected_noise is not None and "init_noise" in injected_noise:
        raw_init = injected_noise["init_noise"]
        init_noise_mx = (
            raw_init.astype(mx.float32)
            if isinstance(raw_init, mx.array)
            else mx.array(np.asarray(raw_init, dtype=np.float32), dtype=mx.float32)
        )
    else:
        init_noise_mx = mx.random.normal(
            (batch_total, num_atoms, 3), dtype=mx.float32, key=step_keys[0]
        )

    inj_quat_mx = (
        injected_noise["quat_gauss"].astype(mx.float32)
        if injected_noise is not None
        and "quat_gauss" in injected_noise
        and isinstance(injected_noise["quat_gauss"], mx.array)
        else (
            mx.array(np.asarray(injected_noise["quat_gauss"], dtype=np.float32), dtype=mx.float32)
            if injected_noise is not None and "quat_gauss" in injected_noise
            else None
        )
    )
    inj_trans_mx = (
        injected_noise["trans_gauss"].astype(mx.float32)
        if injected_noise is not None
        and "trans_gauss" in injected_noise
        and isinstance(injected_noise["trans_gauss"], mx.array)
        else (
            mx.array(np.asarray(injected_noise["trans_gauss"], dtype=np.float32), dtype=mx.float32)
            if injected_noise is not None and "trans_gauss" in injected_noise
            else None
        )
    )
    inj_eps_mx = (
        injected_noise["eps_gauss"].astype(mx.float32)
        if injected_noise is not None
        and "eps_gauss" in injected_noise
        and isinstance(injected_noise["eps_gauss"], mx.array)
        else (
            mx.array(np.asarray(injected_noise["eps_gauss"], dtype=np.float32), dtype=mx.float32)
            if injected_noise is not None and "eps_gauss" in injected_noise
            else None
        )
    )

    atom_coords = float(sigmas[0]) * init_noise_mx
    mx.eval(atom_coords)

    step_active_memory: list[int] = []
    recorded_coords: list[np.ndarray] = []
    recorded_denoised: list[np.ndarray] = []
    recorded_sigmas: list[float] = []

    for step_idx in range(num_steps):
        sigma_tm = float(sigmas[step_idx])
        sigma_t = float(sigmas[step_idx + 1])
        gamma = float(gammas[step_idx + 1])

        base_k = 1 + 3 * step_idx
        quat_mx = (
            inj_quat_mx[step_idx]
            if inj_quat_mx is not None
            else mx.random.normal((batch_total, 4), dtype=mx.float32, key=step_keys[base_k])
        )
        trans_mx = (
            inj_trans_mx[step_idx]
            if inj_trans_mx is not None
            else mx.random.normal(
                (batch_total, 1, 3), dtype=mx.float32, key=step_keys[base_k + 1]
            )
        )
        eps_mx = (
            inj_eps_mx[step_idx]
            if inj_eps_mx is not None
            else mx.random.normal(
                (batch_total, num_atoms, 3), dtype=mx.float32, key=step_keys[base_k + 2]
            )
        )

        rotation, translation = compute_random_augmentation_from_noise(
            quat_mx,
            trans_mx,
            s_trans=1.0,
        )
        atom_coords = augment_coordinates(atom_coords, rotation, translation, atom_mask_f)

        t_hat = sigma_tm * (1.0 + gamma)
        noise_std = noise_scale * math.sqrt(max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0))
        atom_coords_noisy = atom_coords + noise_std * eps_mx

        sigmas_step = mx.full((batch_total,), t_hat, dtype=mx.float32)
        denoised = denoise_step(
            features,
            trunk,
            static_context,
            atom_coords_noisy,
            sigmas_step,
            weights,
            config,
            multiplicity=num_samples,
            _static_features=static_features,
        ).denoised_coords

        if alignment_reverse_diff:
            atom_coords_noisy, _, _ = weighted_rigid_align(
                atom_coords_noisy, denoised, atom_mask_f, atom_mask_f
            )

        denoised_over_sigma = (atom_coords_noisy - denoised) / t_hat
        atom_coords = (
            atom_coords_noisy + resolved_step_scale * (sigma_t - t_hat) * denoised_over_sigma
        )
        if step_idx in record_step_set:
            mx.eval(atom_coords, denoised)
            recorded_coords.append(np.asarray(atom_coords, dtype=np.float32).copy())
            recorded_denoised.append(np.asarray(denoised, dtype=np.float32).copy())
            recorded_sigmas.append(sigma_t)
        else:
            mx.eval(atom_coords)
        step_active_memory.append(int(mx.get_active_memory()))

    peak_memory = max(int(mx.get_peak_memory()), max(step_active_memory, default=0))
    traj_coords: np.ndarray | None = None
    traj_denoised: np.ndarray | None = None
    traj_sigmas: np.ndarray | None = None
    if validated_record_steps is not None:
        traj_coords = _freeze_ro_owned(np.stack(recorded_coords, axis=0))
        traj_denoised = _freeze_ro_owned(np.stack(recorded_denoised, axis=0))
        traj_sigmas = _freeze_ro_owned(np.array(recorded_sigmas, dtype=np.float32))

    return SamplingDiagnostics(
        coords=atom_coords,
        num_steps=num_steps,
        step_active_memory_bytes=step_active_memory,
        peak_mlx_memory_bytes=peak_memory,
        trajectory_coords=traj_coords,
        trajectory_denoised=traj_denoised,
        trajectory_sigmas=traj_sigmas,
    )


def _slice_or_draw_chunk_noise(
    *,
    injected_noise: Mapping[str, np.ndarray | mx.array] | None,
    child_seeds: list[np.random.SeedSequence],
    batch_base: int,
    total_samples: int,
    start: int,
    end: int,
    num_steps: int,
    num_atoms: int,
) -> dict[str, mx.array]:
    """Slice injected ensemble noise or draw chunk-invariant per-sample MLX Gaussian noise."""
    chunk_size = end - start
    chunk_batch = batch_base * chunk_size
    chunk_noise: dict[str, mx.array] = {}

    if injected_noise is not None:
        # Split the sample axis before converting. A full-ensemble FP32 copy
        # would exceed the per-chunk reservation and repeat on every pass.
        for key in ("init_noise", "quat_gauss", "trans_gauss", "eps_gauss"):
            if key not in injected_noise:
                continue
            raw = injected_noise[key]
            values = raw if isinstance(raw, mx.array) else np.asarray(raw)
            axis = 0 if key == "init_noise" else 1
            before, after = values.shape[:axis], values.shape[axis + 1:]
            split = values.reshape(*before, batch_base, total_samples, *after)
            subset = split[:, start:end] if axis == 0 else split[:, :, start:end]
            chunk = subset.reshape(*before, chunk_batch, *after)
            if not isinstance(chunk, mx.array):
                chunk = np.ascontiguousarray(chunk, dtype=np.float32)
            chunk_noise[key] = _as_mlx(chunk, mx.float32)

    need_init = "init_noise" not in chunk_noise
    need_quat = "quat_gauss" not in chunk_noise
    need_trans = "trans_gauss" not in chunk_noise
    need_eps = "eps_gauss" not in chunk_noise
    if need_init or need_quat or need_trans or need_eps:
        init_parts: list[mx.array] = []
        quat_parts: list[mx.array] = []
        trans_parts: list[mx.array] = []
        eps_parts: list[mx.array] = []
        for sample_idx in range(start, end):
            s_u64 = int(child_seeds[sample_idx].generate_state(1, dtype=np.uint64)[0])
            s_keys = mx.random.split(mx.random.key(s_u64), 4)
            if need_init:
                init_parts.append(
                    mx.random.normal((batch_base, 1, num_atoms, 3), dtype=mx.float32, key=s_keys[0])
                )
            if need_quat:
                quat_parts.append(
                    mx.random.normal((num_steps, batch_base, 1, 4), dtype=mx.float32, key=s_keys[1])
                )
            if need_trans:
                trans_parts.append(
                    mx.random.normal(
                        (num_steps, batch_base, 1, 1, 3), dtype=mx.float32, key=s_keys[2]
                    )
                )
            if need_eps:
                eps_parts.append(
                    mx.random.normal(
                        (num_steps, batch_base, 1, num_atoms, 3), dtype=mx.float32, key=s_keys[3]
                    )
                )
        if need_init:
            chunk_noise["init_noise"] = mx.concatenate(init_parts, axis=1).reshape(
                chunk_batch, num_atoms, 3
            )
        if need_quat:
            chunk_noise["quat_gauss"] = mx.concatenate(quat_parts, axis=2).reshape(
                num_steps, chunk_batch, 4
            )
        if need_trans:
            chunk_noise["trans_gauss"] = mx.concatenate(trans_parts, axis=2).reshape(
                num_steps, chunk_batch, 1, 3
            )
        if need_eps:
            chunk_noise["eps_gauss"] = mx.concatenate(eps_parts, axis=2).reshape(
                num_steps, chunk_batch, num_atoms, 3
            )
    return chunk_noise


@_admission.workspace_scope()
def sample_bioemu2_ensemble(
    features: BioEmu2Features,
    weights: Mapping[str, mx.array],
    config: BioEmu2Config,
    *,
    total_samples: int,
    batch_size: int = 16,
    mode: Literal["structure", "equilibrium"] = "equilibrium",
    num_steps: int = 200,
    num_recycles: int = 3,
    step_scale: float | None = None,
    noise_scale: float = DEFAULT_EDM_NOISE_SCALE,
    rho: int = DEFAULT_EDM_RHO,
    gamma_0: float = DEFAULT_EDM_GAMMA_0,
    gamma_min: float = DEFAULT_EDM_GAMMA_MIN,
    alignment_reverse_diff: bool = True,
    seed: int = 0,
    record_steps: Sequence[int] | None = None,
    injected_noise: Mapping[str, np.ndarray | mx.array] | None = None,
    cache_limit_bytes: int = DEFAULT_ENSEMBLE_CACHE_LIMIT_BYTES,
    method_feature: int | None = None,
    trunk: TrunkEmbeddings | None = None,
    static_context: StaticContext | None = None,
    pair_bias_cache_bytes: int = DEFAULT_PAIR_BIAS_CACHE_BYTES,
) -> EnsembleSamplingDiagnostics:
    """Sample a BioEmu-2 conformational ensemble in bounded-memory chunks.

    Evaluates ``compute_trunk_embeddings`` and ``compute_static_context`` once
    (unless precomputed tensors are supplied), caps the MLX allocator cache
    across the chunk loop without relaxing a tighter caller limit,
    and calls ``release_mlx_memory()`` after every chunk.

    Args:
        features: Batched input features produced by the BioEmu-2 featurizer.
        weights: Checkpoint parameter mapping with stripped key names.
        config: Model architecture configuration.
        total_samples: Total number of independent samples to generate per trunk item.
        batch_size: Maximum number of samples generated per chunk.
        mode: Verified upstream BioEmu-2 mode (``"equilibrium"`` uses
            ``method_feature=4`` and ``step_scale=1.0``, while ``"structure"``
            uses ``method_feature=7`` and ``step_scale=1.5``).
        num_steps: Number of EDM reverse diffusion steps per chunk.
        num_recycles: Number of trunk recycling iterations when computing trunk
            embeddings.
        step_scale: Optional explicit override for the EDM reverse-step multiplier.
        noise_scale: Multiplier on stochastic noise injection at each step.
        rho: Karras schedule curvature exponent.
        gamma_0: Stochasticity factor when ``sigma_t > gamma_min``.
        gamma_min: Minimum noise level for stochastic churn.
        alignment_reverse_diff: Whether to rigidly align noisy coordinates to
            the denoised prediction before each Euler step.
        seed: Base seed used to spawn independent per-sample RNG streams when
            ``injected_noise`` is omitted or partial.
        record_steps: Optional strictly increasing sequence of step indices in
            ``[0, num_steps)`` to record across all chunks.
        injected_noise: Optional mapping supplying full-ensemble deterministic
            float32 arrays with sample axis size ``B * total_samples``.
        cache_limit_bytes: Maximum MLX allocator cache size in bytes while
            running the chunk loop. Restored to the prior limit on exit.
        method_feature: Optional explicit integer override for the trunk
            ``method_feature`` ID.
        trunk: Optional precomputed ``TrunkEmbeddings`` to reuse instead of
            calling ``compute_trunk_embeddings``.
        static_context: Optional precomputed ``StaticContext`` to reuse instead
            of calling ``compute_static_context``.
        pair_bias_cache_bytes: Maximum storage for unmasked FP32 pair biases
            shared by all denoising steps and chunks. Defaults to 64 MiB.
            Zero or a budget below the complete set disables this reuse.

    Returns:
        ``EnsembleSamplingDiagnostics`` containing concatenated float32
        coordinates, per-chunk memory telemetry, and optional trajectories.

    Raises:
        ValueError: If any parameter, mode, noise shape, or step list is invalid.
    """
    total_samples = _validate_int_arg(total_samples, "total_samples", min_value=1)
    batch_size = _validate_int_arg(batch_size, "batch_size", min_value=1)
    resolved_mode = _validate_mode(mode)
    num_steps = _validate_int_arg(num_steps, "num_steps", min_value=1)
    num_recycles = _validate_int_arg(num_recycles, "num_recycles", min_value=0)
    rho = _validate_int_arg(rho, "rho", min_value=1)
    seed = _validate_int_arg(seed, "seed")
    cache_limit_bytes = _validate_int_arg(cache_limit_bytes, "cache_limit_bytes", min_value=0)
    resolved_step_scale = (
        BIOEMU2_MODE_STEP_SCALES[resolved_mode]
        if step_scale is None
        else _validate_float_arg(step_scale, "step_scale", min_value=0.0, strict_min=True)
    )
    noise_scale = _validate_float_arg(noise_scale, "noise_scale", min_value=0.0, strict_min=False)
    gamma_0 = _validate_float_arg(gamma_0, "gamma_0", min_value=0.0, strict_min=False)
    gamma_min = _validate_float_arg(gamma_min, "gamma_min")
    validated_record_steps = _validate_record_steps(record_steps, num_steps)
    resolved_method_id = (
        BIOEMU2_MODE_METHOD_IDS[resolved_mode]
        if method_feature is None
        else _validate_int_arg(
            method_feature,
            "method_feature",
            min_value=0,
            max_value=config.num_method_types - 1,
        )
    )
    if trunk is None and static_context is not None:
        raise ValueError("static_context cannot be provided when trunk is None.")

    atom_mask_np = np.asarray(features.atom_mask, dtype=bool)
    batch_base, num_atoms = atom_mask_np.shape
    num_tokens = int(np.asarray(features.token_pad_mask).shape[1])
    if trunk is not None:
        if int(trunk.s_trunk.shape[0]) != batch_base:
            raise ValueError(
                f"trunk batch dimension ({int(trunk.s_trunk.shape[0])}) must match "
                f"features batch dimension ({batch_base})."
            )
        if int(trunk.s_trunk.shape[1]) != num_tokens:
            raise ValueError(
                f"trunk token length ({int(trunk.s_trunk.shape[1])}) must match "
                f"features token length ({num_tokens})."
            )
        if static_context is not None:
            if int(static_context.c_atom.shape[0]) != batch_base:
                raise ValueError(
                    f"static_context batch dimension ({int(static_context.c_atom.shape[0])}) "
                    f"must match features batch dimension ({batch_base})."
                )
            if int(static_context.c_atom.shape[1]) != num_atoms:
                raise ValueError(
                    f"static_context atom count ({int(static_context.c_atom.shape[1])}) must match "
                    f"features padded atom count ({num_atoms})."
                )
            if (
                int(static_context.z_cond.shape[0]) != batch_base
                or int(static_context.z_cond.shape[1]) != num_tokens
                or int(static_context.z_cond.shape[2]) != num_tokens
            ):
                raise ValueError(
                    "static_context.z_cond leading shape "
                    f"({tuple(static_context.z_cond.shape[:3])}) "
                    f"must match features ({batch_base}, {num_tokens}, {num_tokens})."
                )
        feat_methods = np.asarray(features.method_feature, dtype=np.int32)
        if not np.all(feat_methods == resolved_method_id):
            found = sorted(set(int(v) for v in feat_methods.flat))
            raise ValueError(
                f"Precomputed trunk requires features.method_feature={resolved_method_id} "
                f"for mode={resolved_mode!r}, got {found}."
            )
        if trunk.method_feature is not None and not np.all(
            trunk.method_feature == resolved_method_id
        ):
            found = sorted(set(int(v) for v in trunk.method_feature.flat))
            raise ValueError(
                f"Precomputed trunk.method_feature ({found}) does not match "
                f"mode={resolved_mode!r} (expected method_feature={resolved_method_id})."
            )
        features_for_run = features
    else:
        features_for_run = replace(
            features,
            method_feature=np.full(
                features.method_feature.shape, resolved_method_id, dtype=np.int32
            ),
        )

    # Validate injected noise shapes upfront before allocating trunk or chunk state.
    if injected_noise is not None:
        expected_shapes = {
            "init_noise": (batch_base * total_samples, num_atoms, 3),
            "quat_gauss": (num_steps, batch_base * total_samples, 4),
            "trans_gauss": (num_steps, batch_base * total_samples, 1, 3),
            "eps_gauss": (num_steps, batch_base * total_samples, num_atoms, 3),
        }
        for key, expected in expected_shapes.items():
            if key in injected_noise:
                raw_val = injected_noise[key]
                arr_shape = (
                    tuple(raw_val.shape)
                    if isinstance(raw_val, mx.array)
                    else np.asarray(raw_val).shape
                )
                if arr_shape != expected:
                    raise ValueError(
                        f"injected_noise[{key!r}] expected shape {expected}, got {arr_shape}."
                    )

    bias_bytes = _pair_bias_bytes(
        config, batch_base, num_tokens, num_atoms, pair_bias_cache_bytes,
        repeated=num_steps > 1 or total_samples > batch_size,
    )
    _admit_sampling(
        config, batch_base, num_tokens, num_atoms, total_samples, min(batch_size, total_samples),
        num_steps, len(validated_record_steps or ()), chunk_noise=True,
        pair_bias_bytes=bias_bytes, build_trunk=trunk is None, build_context=static_context is None,
    )
    child_seeds = np.random.SeedSequence(seed).spawn(total_samples)
    chunk_bounds = [
        (start, min(start + batch_size, total_samples))
        for start in range(0, total_samples, batch_size)
    ]
    chunk_coords_list: list[np.ndarray] = []
    chunk_traj_coords: list[np.ndarray] = []
    chunk_traj_denoised: list[np.ndarray] = []
    traj_sigmas: np.ndarray | None = None
    chunk_sizes: list[int] = []
    chunk_peaks: list[int] = []
    chunk_post_caches: list[int] = []
    all_step_active: list[int] = []
    overall_peak = 0

    with _stricter_limit(mx.set_cache_limit, cache_limit_bytes):
        if trunk is None:
            trunk_used = compute_trunk_embeddings(
                features_for_run, weights, config, num_steps_recycle=num_recycles
            )
            static_used = compute_static_context(features_for_run, trunk_used, weights, config)
        else:
            trunk_used = trunk
            static_used = (
                compute_static_context(features_for_run, trunk_used, weights, config)
                if static_context is None
                else static_context
            )

        pair_bias_cache = (
            _PairBiasCache(features_for_run, static_used, weights, config, bias_bytes)
            if bias_bytes else None
        )
        for chunk_start, chunk_end in chunk_bounds:
            chunk_size = chunk_end - chunk_start
            chunk_sizes.append(chunk_size)
            chunk_noise = _slice_or_draw_chunk_noise(
                injected_noise=injected_noise,
                child_seeds=child_seeds,
                batch_base=batch_base,
                total_samples=total_samples,
                start=chunk_start,
                end=chunk_end,
                num_steps=num_steps,
                num_atoms=num_atoms,
            )
            diag = run_edm_sampler(
                features_for_run,
                trunk_used,
                static_used,
                weights,
                config,
                num_samples=chunk_size,
                seed=seed,
                num_steps=num_steps,
                step_scale=resolved_step_scale,
                noise_scale=noise_scale,
                rho=rho,
                gamma_0=gamma_0,
                gamma_min=gamma_min,
                alignment_reverse_diff=alignment_reverse_diff,
                injected_noise=chunk_noise,
                record_steps=validated_record_steps,
                mode=resolved_mode if method_feature is None else None,
                pair_bias_cache_bytes=pair_bias_cache_bytes,
                _pair_bias_cache=pair_bias_cache,
            )
            # Detach a host copy from the MLX buffer view before releasing the chunk.
            chunk_coords = np.array(diag.coords, dtype=np.float32, copy=True)
            chunk_coords.shape = (batch_base, chunk_size, num_atoms, 3)
            chunk_coords_list.append(chunk_coords)

            if validated_record_steps is not None:
                assert diag.trajectory_coords is not None
                assert diag.trajectory_denoised is not None
                assert diag.trajectory_sigmas is not None
                n_rec = len(validated_record_steps)
                chunk_traj_coords.append(
                    diag.trajectory_coords.reshape(n_rec, batch_base, chunk_size, num_atoms, 3)
                )
                chunk_traj_denoised.append(
                    diag.trajectory_denoised.reshape(n_rec, batch_base, chunk_size, num_atoms, 3)
                )
                if traj_sigmas is None:
                    traj_sigmas = diag.trajectory_sigmas

            chunk_peak = max(diag.peak_mlx_memory_bytes, int(mx.get_peak_memory()))
            chunk_peaks.append(chunk_peak)
            overall_peak = max(overall_peak, chunk_peak)
            all_step_active.extend(diag.step_active_memory_bytes)
            del diag, chunk_noise
            if chunk_end == total_samples:
                pair_bias_cache = None
            chunk_post_caches.append(int(release_mlx_memory()))

    if len(chunk_coords_list) == 1:
        concat_coords = chunk_coords_list[0]
    else:
        concat_coords = np.concatenate(chunk_coords_list, axis=1)
    concat_coords.shape = (batch_base * total_samples, num_atoms, 3)
    coords_ro = _freeze_ro_owned(concat_coords)

    out_traj_coords: np.ndarray | None = None
    out_traj_denoised: np.ndarray | None = None
    if validated_record_steps is not None:
        n_rec = len(validated_record_steps)
        if len(chunk_traj_coords) == 1:
            out_traj_coords = chunk_traj_coords[0].reshape(
                n_rec, batch_base * total_samples, num_atoms, 3
            )
            out_traj_denoised = chunk_traj_denoised[0].reshape(
                n_rec, batch_base * total_samples, num_atoms, 3
            )
        else:
            concat_traj_coords = np.concatenate(chunk_traj_coords, axis=2)
            concat_traj_coords.shape = (n_rec, batch_base * total_samples, num_atoms, 3)
            out_traj_coords = _freeze_ro_owned(concat_traj_coords)
            concat_traj_denoised = np.concatenate(chunk_traj_denoised, axis=2)
            concat_traj_denoised.shape = (n_rec, batch_base * total_samples, num_atoms, 3)
            out_traj_denoised = _freeze_ro_owned(concat_traj_denoised)

    return EnsembleSamplingDiagnostics(
        coords=coords_ro,
        mode=resolved_mode,
        method_feature=resolved_method_id,
        total_samples=total_samples,
        batch_size=batch_size,
        chunk_sizes=tuple(chunk_sizes),
        num_steps=num_steps,
        step_scale=resolved_step_scale,
        noise_scale=noise_scale,
        rho=rho,
        gamma_0=gamma_0,
        gamma_min=gamma_min,
        chunk_peak_mlx_memory_bytes=tuple(chunk_peaks),
        chunk_post_release_cache_bytes=tuple(chunk_post_caches),
        step_active_memory_bytes=all_step_active,
        peak_mlx_memory_bytes=overall_peak,
        trajectory_coords=out_traj_coords,
        trajectory_denoised=out_traj_denoised,
        trajectory_sigmas=traj_sigmas,
    )


def release_mlx_memory() -> int:
    """Synchronize pending MLX work, clear the allocator cache, and return cache size.

    Returns:
        Remaining MLX cache memory in bytes after clearing the cache.
    """
    mx.synchronize()
    mx.clear_cache()
    return int(mx.get_cache_memory())
