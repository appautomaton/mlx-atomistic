"""Restricted Torch-free loader for the pinned BioEmu-2 checkpoint.

Reads ``microsoft/bioemu2`` ``config.yaml`` and ``checkpoint.ckpt`` directly
into ``mx.array`` dictionaries without importing ``torch``, executing arbitrary
pickle, or writing converted weight files to disk.

Only the verified upstream checkpoint layout is accepted: uncompressed
``ZIP_STORED`` entries under a single prefix, little-endian byte order, zero
storage offsets, non-shared storages, exact C-contiguous strides, and the four
pickle globals observed in ``checkpoint.ckpt``.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import stat
import struct
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission

BIOEMU2_CHECKPOINT_REPO = "microsoft/bioemu2"
BIOEMU2_CHECKPOINT_REVISION = "dd4b0c1b69984b68edcb6200a544213be4d75242"
BIOEMU2_CHECKPOINT_FILENAME = "checkpoint.ckpt"
BIOEMU2_CONFIG_FILENAME = "config.yaml"
BIOEMU2_CHECKPOINT_BYTE_SIZE = 2_047_661_181
BIOEMU2_CHECKPOINT_SHA256 = "3b4ba9236b7b458f47b40b694847b6bb4110c744becd6d2c53de7b1d04c07a81"
BIOEMU2_CONFIG_BYTE_SIZE = 1_672
BIOEMU2_CONFIG_SHA256 = "90326e3b77e524420f5aad68a777355ecbbbe07bc006ddf88f7ee921b0f772e3"
BIOEMU2_MODEL_FINGERPRINT = "a031bf2b31a5a6bd31a1777a3f42da8521a3b0fb14a44fd6844fff40849e79ad"

_MAX_ZIP_ENTRIES = 4096
_MAX_SINGLE_ENTRY_BYTES = 64 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 2_300_000_000
_MAX_PICKLE_BYTES = 16 * 1024 * 1024
_MAX_PICKLE_OPCODES = 500_000
_MAX_PICKLE_PROTOCOL = 5
_MAX_TENSOR_NUMEL = 16 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024

_LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")
_LOCAL_SIGNATURE = b"PK\x03\x04"
_DATA_DESCRIPTOR_FLAG = 0x08
_UTF8_FILENAME_FLAG = 0x800
_ENCRYPTED_FLAG = 0x01

_STORAGE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_BANNED_OPCODES = frozenset({"EXT1", "EXT2", "EXT4", "INST", "OBJ"})
_STRING_OPCODES = frozenset({"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"})
_MEMO_PUT_OPCODES = frozenset({"PUT", "BINPUT", "LONG_BINPUT"})
_MEMO_GET_OPCODES = frozenset({"GET", "BINGET", "LONG_BINGET"})
_UNKNOWN = object()

_PWA_HEADS = 8
_PWA_HEAD_DIM = 32
_OPM_HIDDEN_DIM = 32
_ATOM_ELEMENT_VOCAB = 128
_ATOM_NAME_CHAR_VOCAB = 64
_ATOM_NAME_CHAR_SLOTS = 4
_ATOM_CONTINUOUS_DIM = 4
_READOUT_HIDDEN_DIM = 384
_DT_QUALITY_FACTORS = 4
_DT_EMBED_FEATURES_PER_TIMESCALE = 9


@dataclass(frozen=True)
class BioEmu2Config:
    """Architectural and EDM schedule parameters for BioEmu-2."""

    token_s: int
    token_z: int
    s_input_dim: int
    msa_s: int
    msa_blocks: int
    pairmixer_blocks: int
    atom_s: int
    atom_z: int
    a_s: int
    a_z: int
    atoms_per_window_queries: int
    atoms_per_window_keys: int
    atom_attention_heads: int
    token_attention_heads: int
    dim_fourier: int
    diffusion_transformer_depth: int
    conditioning_transition_layers: int
    num_token_types: int
    num_msa_tokens: int
    num_pocket_classes: int
    num_bins_distogram: int
    sigma_min: float
    sigma_max: float
    sigma_data: float
    use_contact_conditioning: bool
    use_method_conditioning: bool
    embed_method_into_pairs: bool
    use_paired_feature: bool
    use_unconditional_branch: bool
    use_lns: bool
    use_dynamics_conditioning: bool
    downscale_condition_contrib: bool
    dt_embed_num_timescales: int = 32
    atom_encoder_depth: int = 3
    atom_encoder_heads: int = 4
    r_max: int = 32
    s_max: int = 2
    num_method_types: int = 17
    num_contact_classes: int = 5
    coupling_transition_expansion_factor: int = 2

    def __post_init__(self) -> None:
        pos_ints = (
            ("token_s", self.token_s), ("token_z", self.token_z),
            ("s_input_dim", self.s_input_dim), ("msa_s", self.msa_s),
            ("atom_s", self.atom_s), ("atom_z", self.atom_z),
            ("a_s", self.a_s), ("a_z", self.a_z),
            ("atoms_per_window_queries", self.atoms_per_window_queries),
            ("atoms_per_window_keys", self.atoms_per_window_keys),
            ("atom_attention_heads", self.atom_attention_heads),
            ("token_attention_heads", self.token_attention_heads),
            ("dim_fourier", self.dim_fourier), ("num_token_types", self.num_token_types),
            ("num_msa_tokens", self.num_msa_tokens),
            ("num_pocket_classes", self.num_pocket_classes),
            ("num_bins_distogram", self.num_bins_distogram),
            ("dt_embed_num_timescales", self.dt_embed_num_timescales),
            ("atom_encoder_heads", self.atom_encoder_heads),
            ("num_method_types", self.num_method_types),
            ("num_contact_classes", self.num_contact_classes),
            ("coupling_transition_expansion_factor", self.coupling_transition_expansion_factor),
        )
        for name, value in pos_ints:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        non_neg_ints = (
            ("msa_blocks", self.msa_blocks), ("pairmixer_blocks", self.pairmixer_blocks),
            ("diffusion_transformer_depth", self.diffusion_transformer_depth),
            ("conditioning_transition_layers", self.conditioning_transition_layers),
            ("atom_encoder_depth", self.atom_encoder_depth),
            ("r_max", self.r_max), ("s_max", self.s_max),
        )
        for name, value in non_neg_ints:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        if self.a_s % self.token_attention_heads != 0:
            raise ValueError("a_s must be divisible by token_attention_heads")
        if self.atom_s % self.atom_attention_heads != 0:
            raise ValueError("atom_s must be divisible by atom_attention_heads")
        if self.atom_s % self.atom_encoder_heads != 0:
            raise ValueError("atom_s must be divisible by atom_encoder_heads")
        if self.sigma_min <= 0.0 or not np.isfinite(self.sigma_min):
            raise ValueError(f"sigma_min must be finite and positive, got {self.sigma_min!r}")
        if self.sigma_max < self.sigma_min or not np.isfinite(self.sigma_max):
            raise ValueError(f"sigma_max must be finite and >= sigma_min, got {self.sigma_max!r}")
        if self.sigma_data <= 0.0 or not np.isfinite(self.sigma_data):
            raise ValueError(f"sigma_data must be finite and positive, got {self.sigma_data!r}")


def default_bioemu2_config() -> BioEmu2Config:
    """Return the verified configuration for ``microsoft/bioemu2`` preview."""
    return BioEmu2Config(
        token_s=384, token_z=256, s_input_dim=455, msa_s=128, msa_blocks=4,
        pairmixer_blocks=48, atom_s=128, atom_z=16, a_s=768, a_z=256,
        atoms_per_window_queries=32, atoms_per_window_keys=128,
        atom_attention_heads=4, token_attention_heads=16, dim_fourier=256,
        diffusion_transformer_depth=16, conditioning_transition_layers=2,
        num_token_types=33, num_msa_tokens=33, num_pocket_classes=4,
        num_bins_distogram=64, sigma_min=0.0004, sigma_max=160.0, sigma_data=16.0,
        use_contact_conditioning=True, use_method_conditioning=True,
        embed_method_into_pairs=True, use_paired_feature=True,
        use_unconditional_branch=True, use_lns=False,
        use_dynamics_conditioning=True, downscale_condition_contrib=True,
        dt_embed_num_timescales=32, atom_encoder_depth=3, atom_encoder_heads=4,
        r_max=32, s_max=2, num_method_types=17, num_contact_classes=5,
        coupling_transition_expansion_factor=2,
    )


@dataclass(frozen=True)
class LoadedBioEmu2Checkpoint:
    """Validated BioEmu-2 EMA weights streamed directly into MLX arrays.

    Attributes:
        config: Target BioEmu-2 configuration.
        weights: Parameter and buffer mapping without ``module.`` or ``n_averaged``.
        n_averaged: EMA update count from ``model_ema["n_averaged"]``.
        model_fingerprint: Upstream fingerprint string when present.
        checkpoint_sha256: Verified SHA-256 hex digest of the checkpoint file.
        checkpoint_byte_size: Verified byte size of the checkpoint file.
        config_sha256: Pinned config SHA-256 hex digest, or empty if unverified.
        config_byte_size: Pinned config byte size, or zero if unverified.
    """

    config: BioEmu2Config
    weights: dict[str, mx.array]
    n_averaged: int
    model_fingerprint: str | None
    checkpoint_sha256: str
    checkpoint_byte_size: int
    config_sha256: str
    config_byte_size: int


@dataclass(frozen=True)
class _StorageToken:
    name: str
    kind: str
    itemsize: int
    dtype_code: str


_STORAGE_TOKENS: dict[str, _StorageToken] = {
    "FloatStorage": _StorageToken("FloatStorage", "float32", 4, "<f4"),
    "LongStorage": _StorageToken("LongStorage", "int64", 8, "<i8"),
}


@dataclass(frozen=True)
class _StorageRef:
    token: _StorageToken
    key: str
    location: Any
    numel: int


@dataclass(frozen=True)
class _TensorSpec:
    storage: _StorageRef
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]
    requires_grad: bool
    backward_hooks: Any


def _open_resolved_regular_file(path: str | Path) -> tuple[Any, Path]:
    source = Path(path)
    resolved = source.resolve(strict=True)
    fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"Expected a regular file: {source}")
        handle = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    return handle, resolved


def _verify_and_hash_open_file(
    handle: Any,
    *,
    expected_sha256: str | None,
    expected_byte_size: int | None,
    source_path: Path,
    label: str,
) -> tuple[int, str]:
    file_stat = os.fstat(handle.fileno())
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"{label} path must be a regular file: {source_path}")
    actual_size = file_stat.st_size
    if expected_byte_size is not None and actual_size != expected_byte_size:
        raise ValueError(
            f"{label} byte size mismatch for {source_path}: "
            f"expected {expected_byte_size}, got {actual_size}"
        )
    digest = hashlib.sha256()
    bytes_read = 0
    while chunk := handle.read(_HASH_CHUNK_BYTES):
        bytes_read += len(chunk)
        if expected_byte_size is not None and bytes_read > expected_byte_size:
            raise ValueError(
                f"{label} exceeded expected byte size {expected_byte_size}: {source_path}"
            )
        digest.update(chunk)
    if expected_byte_size is not None and bytes_read != expected_byte_size:
        raise ValueError(
            f"{label} byte size mismatch after read for {source_path}: "
            f"expected {expected_byte_size}, got {bytes_read}"
        )
    observed = digest.hexdigest()
    if expected_sha256 is not None and observed != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch for {source_path}: "
            f"expected {expected_sha256}, got {observed}"
        )
    handle.seek(0)
    return bytes_read, observed


def load_bioemu2_config(path: str | Path) -> BioEmu2Config:
    """Verify the pinned BioEmu-2 ``config.yaml`` and return its typed config.

    Opens the resolved regular file once with ``O_NOFOLLOW``, checks exact byte
    size and SHA-256 digest on the open descriptor, and returns the matching
    ``default_bioemu2_config()``.

    Args:
        path: Path to the pinned ``config.yaml`` file.

    Returns:
        Verified ``BioEmu2Config`` instance.

    Raises:
        ValueError: If the path is not a regular file or fails size or digest
            verification.
    """
    handle, resolved = _open_resolved_regular_file(path)
    with handle:
        _verify_and_hash_open_file(
            handle,
            expected_sha256=BIOEMU2_CONFIG_SHA256,
            expected_byte_size=BIOEMU2_CONFIG_BYTE_SIZE,
            source_path=resolved,
            label="Config",
        )
    return default_bioemu2_config()


def _add_f32(
    specs: dict[str, tuple[tuple[int, ...], str]], key: str, shape: tuple[int, ...]
) -> None:
    specs[key] = (shape, "float32")


def _add_norm(
    specs: dict[str, tuple[tuple[int, ...], str]], prefix: str, dim: int, *, bias: bool = True
) -> None:
    _add_f32(specs, f"{prefix}.weight", (dim,))
    if bias:
        _add_f32(specs, f"{prefix}.bias", (dim,))


def _add_transition(
    specs: dict[str, tuple[tuple[int, ...], str]],
    prefix: str,
    in_dim: int,
    hidden_dim: int,
    *,
    out_dim: int | None = None,
    use_norm: bool = True,
) -> None:
    target = in_dim if out_dim is None else out_dim
    if use_norm:
        _add_norm(specs, f"{prefix}.norm", in_dim)
    _add_f32(specs, f"{prefix}.fc1.weight", (hidden_dim, in_dim))
    _add_f32(specs, f"{prefix}.fc2.weight", (hidden_dim, in_dim))
    _add_f32(specs, f"{prefix}.fc3.weight", (target, hidden_dim))


def _add_rel_pos(
    specs: dict[str, tuple[tuple[int, ...], str]], prefix: str, config: BioEmu2Config
) -> None:
    rel_bins = 2 * config.r_max + 2
    chain_bins = 2 * config.s_max + 2
    _add_f32(specs, f"{prefix}.embed_rel_pos.weight", (rel_bins, config.token_z))
    _add_f32(specs, f"{prefix}.embed_rel_token.weight", (rel_bins, config.token_z))
    _add_f32(specs, f"{prefix}.embed_same_entity.weight", (config.token_z, 1))
    _add_f32(specs, f"{prefix}.embed_rel_chain.weight", (chain_bins, config.token_z))


def _add_trimul(specs: dict[str, tuple[tuple[int, ...], str]], prefix: str, dim: int) -> None:
    _add_norm(specs, f"{prefix}.norm_in", dim)
    _add_f32(specs, f"{prefix}.p_in.weight", (2 * dim, dim))
    _add_f32(specs, f"{prefix}.g_in.weight", (2 * dim, dim))
    _add_norm(specs, f"{prefix}.norm_out", dim)
    _add_f32(specs, f"{prefix}.p_out.weight", (dim, dim))
    _add_f32(specs, f"{prefix}.g_out.weight", (dim, dim))


def _add_atom_embedder(
    specs: dict[str, tuple[tuple[int, ...], str]], prefix: str, config: BioEmu2Config
) -> None:
    _add_f32(specs, f"{prefix}.proj_atom_continuous.weight", (config.atom_s, _ATOM_CONTINUOUS_DIM))
    _add_f32(specs, f"{prefix}.embed_element.weight", (_ATOM_ELEMENT_VOCAB, config.atom_s))
    for slot in range(_ATOM_NAME_CHAR_SLOTS):
        _add_f32(
            specs, f"{prefix}.embed_atom_name_chars.{slot}.weight",
            (_ATOM_NAME_CHAR_VOCAB, config.atom_s),
        )
    _add_f32(specs, f"{prefix}.embed_atompair_ref_pos.weight", (config.atom_z, 3))
    _add_f32(specs, f"{prefix}.embed_atompair_ref_dist.weight", (config.atom_z, 1))
    _add_f32(specs, f"{prefix}.embed_atompair_mask.weight", (config.atom_z, 1))


def _add_atom_pair_mlp(
    specs: dict[str, tuple[tuple[int, ...], str]], prefix: str, config: BioEmu2Config
) -> None:
    _add_f32(specs, f"{prefix}.c_to_p_trans_k.1.weight", (config.atom_z, config.atom_s))
    _add_f32(specs, f"{prefix}.c_to_p_trans_q.1.weight", (config.atom_z, config.atom_s))
    for idx in (1, 3, 5):
        _add_f32(specs, f"{prefix}.p_mlp.{idx}.weight", (config.atom_z, config.atom_z))


def _add_pair_bias_layer(
    specs: dict[str, tuple[tuple[int, ...], str]],
    prefix: str,
    *,
    dim: int,
    dim_pairwise: int,
    dim_cond: int,
    heads: int,
    nested_attn: bool,
) -> None:
    _add_norm(specs, f"{prefix}.cond.0", dim_cond)
    _add_f32(specs, f"{prefix}.cond.2.weight", (6 * dim, dim_cond))
    _add_f32(specs, f"{prefix}.cond.2.bias", (6 * dim,))
    attn = (
        f"{prefix}.attention.attention_layer.pair_bias_attn"
        if nested_attn
        else f"{prefix}.attention.pair_bias_attn"
    )
    _add_f32(specs, f"{attn}.proj_q_bias", (dim,))
    _add_f32(specs, f"{attn}.proj_qkv.weight", (3 * dim, dim))
    _add_f32(specs, f"{attn}.proj_g.weight", (dim, dim))
    _add_norm(specs, f"{attn}.norm_z", dim_pairwise, bias=False)
    _add_f32(specs, f"{attn}.proj_z.weight", (heads, dim_pairwise))
    _add_f32(specs, f"{attn}.proj_o.weight", (dim, dim))
    _add_transition(specs, f"{prefix}.transition", dim, 4 * dim, use_norm=False)


def expected_bioemu2_tensor_specs(config: BioEmu2Config) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return expected stripped ``(shape, "float32")`` specs for ``BioMoaCModel``.

    Keys omit the EMA ``module.`` prefix and exclude ``n_averaged``.

    Args:
        config: Target BioEmu-2 configuration.

    Returns:
        Mapping from stripped parameter or buffer name to ``(shape, "float32")``.
    """
    specs: dict[str, tuple[tuple[int, ...], str]] = {}
    ts, tz, ms = config.token_s, config.token_z, config.msa_s
    as_, az, cs, cz = config.atom_s, config.atom_z, config.a_s, config.a_z

    seq = "sequence_embedder"
    _add_f32(specs, f"{seq}.s_init.weight", (ts, config.s_input_dim))
    _add_f32(specs, f"{seq}.z_init_1.weight", (tz, config.s_input_dim))
    _add_f32(specs, f"{seq}.z_init_2.weight", (tz, config.s_input_dim))
    _add_f32(specs, f"{seq}.token_bonds.weight", (tz, 1))
    _add_rel_pos(specs, f"{seq}.rel_pos", config)

    if config.use_contact_conditioning:
        cc = f"{seq}.contact_conditioning"
        _add_f32(specs, f"{cc}.encoding_unspecified", (tz,))
        _add_f32(specs, f"{cc}.encoding_unselected", (tz,))
        _add_f32(specs, f"{cc}.fourier_embedding.proj.weight", (tz, 1))
        _add_f32(specs, f"{cc}.fourier_embedding.proj.bias", (tz,))
        _add_f32(specs, f"{cc}.encoder.weight", (tz, tz + config.num_contact_classes - 1))
        _add_f32(specs, f"{cc}.encoder.bias", (tz,))

    if config.use_method_conditioning:
        mc = f"{seq}.method_conditioning"
        _add_f32(specs, f"{mc}.embedding.weight", (config.num_method_types, ts))
        if config.embed_method_into_pairs:
            _add_f32(specs, f"{mc}.pair_embedding.weight", (config.num_method_types, tz))

    msa = f"{seq}.msa_module"
    msa_in = config.num_msa_tokens + 2 + int(config.use_paired_feature)
    _add_f32(specs, f"{msa}.s_proj.weight", (ms, config.s_input_dim))
    _add_f32(specs, f"{msa}.msa_proj.weight", (ms, msa_in))
    pwa_mid = _PWA_HEADS * _PWA_HEAD_DIM
    opm_mid = _OPM_HIDDEN_DIM * _OPM_HIDDEN_DIM
    for idx in range(config.msa_blocks):
        layer = f"{msa}.layers.{idx}"
        _add_transition(specs, f"{layer}.msa_transition", ms, 4 * ms)
        pwa = f"{layer}.pair_weighted_averaging"
        _add_norm(specs, f"{pwa}.norm_m", ms)
        _add_norm(specs, f"{pwa}.norm_z", tz)
        _add_f32(specs, f"{pwa}.proj_m.weight", (pwa_mid, ms))
        _add_f32(specs, f"{pwa}.proj_g.weight", (pwa_mid, ms))
        _add_f32(specs, f"{pwa}.proj_z.weight", (_PWA_HEADS, tz))
        _add_f32(specs, f"{pwa}.proj_o.weight", (ms, pwa_mid))
        _add_trimul(specs, f"{layer}.tri_mul_out", tz)
        _add_trimul(specs, f"{layer}.tri_mul_in", tz)
        _add_transition(specs, f"{layer}.z_transition", tz, 4 * tz)
        opm = f"{layer}.outer_product_mean"
        _add_norm(specs, f"{opm}.norm", ms)
        _add_f32(specs, f"{opm}.proj_ab.weight", (2 * _OPM_HIDDEN_DIM, ms))
        _add_f32(specs, f"{opm}.proj_o.weight", (tz, opm_mid))
        _add_f32(specs, f"{opm}.proj_o.bias", (tz,))

    for idx in range(config.pairmixer_blocks):
        layer = f"{seq}.pairmixer_module.layers.{idx}"
        _add_trimul(specs, f"{layer}.tri_mul_out", tz)
        _add_trimul(specs, f"{layer}.tri_mul_in", tz)
        _add_transition(specs, f"{layer}.transition_z", tz, 4 * tz)

    _add_f32(specs, f"{seq}.s_recycle.weight", (ts, ts))
    _add_f32(specs, f"{seq}.z_recycle.weight", (tz, tz))
    _add_norm(specs, f"{seq}.s_norm", ts)
    _add_norm(specs, f"{seq}.z_norm", tz)
    if config.use_unconditional_branch:
        _add_transition(specs, f"{seq}.uncond_transition", tz, 4 * tz)

    enc = "input_embedder.atom_attention_encoder"
    _add_atom_embedder(specs, enc, config)
    _add_atom_pair_mlp(specs, enc, config)
    for idx in range(config.atom_encoder_depth):
        _add_pair_bias_layer(
            specs, f"{enc}.atom_encoder_layers.{idx}.transformer_layer",
            dim=as_, dim_pairwise=az, dim_cond=as_,
            heads=config.atom_encoder_heads, nested_attn=True,
        )
    _add_f32(specs, f"{enc}.atom_to_token_trans.0.weight", (ts, as_))

    _add_rel_pos(specs, "rel_pos", config)
    _add_f32(specs, "token_bonds.weight", (tz, 1))
    _add_f32(specs, "distogram_module.distogram.weight", (config.num_bins_distogram, tz))
    _add_f32(specs, "distogram_module.distogram.bias", (config.num_bins_distogram,))

    sm = "structure_module"
    _add_norm(specs, f"{sm}.s_trunk_to_a.0", ts)
    _add_f32(specs, f"{sm}.s_trunk_to_a.1.weight", (cs, ts))

    sc = f"{sm}.single_conditioner"
    single_in = ts + config.s_input_dim
    _add_norm(specs, f"{sc}.norm_single", single_in)
    _add_f32(specs, f"{sc}.single_embed.weight", (cs, single_in))
    _add_f32(specs, f"{sc}.single_embed.bias", (cs,))
    _add_f32(specs, f"{sc}.fourier_embed.proj.weight", (config.dim_fourier, 1))
    _add_f32(specs, f"{sc}.fourier_embed.proj.bias", (config.dim_fourier,))
    _add_norm(specs, f"{sc}.norm_fourier", config.dim_fourier)
    _add_f32(specs, f"{sc}.fourier_to_single.weight", (cs, config.dim_fourier))
    if config.use_dynamics_conditioning:
        _add_f32(specs, f"{sc}.dt_embed.taus", (config.dt_embed_num_timescales,))
        _add_f32(specs, f"{sc}.dt_embed.quality_factors", (_DT_QUALITY_FACTORS,))
        _add_f32(
            specs, f"{sc}.dt_embed_to_single.weight",
            (cs, config.dt_embed_num_timescales * _DT_EMBED_FEATURES_PER_TIMESCALE),
        )
    for idx in range(config.conditioning_transition_layers):
        _add_transition(specs, f"{sc}.transitions.{idx}", cs, 2 * cs)

    pc = f"{sm}.pairwise_conditioner"
    _add_norm(specs, f"{pc}.dim_pairwise_init_proj.0", 2 * tz)
    _add_f32(specs, f"{pc}.dim_pairwise_init_proj.1.weight", (cz, 2 * tz))
    for idx in range(config.conditioning_transition_layers):
        _add_transition(specs, f"{pc}.transitions.{idx}", cz, 2 * cz)

    afe = f"{sm}.atom_feature_embedder"
    if config.use_dynamics_conditioning and config.downscale_condition_contrib:
        _add_f32(specs, f"{afe}.dt_gate_log_w", (config.dt_embed_num_timescales,))
    _add_atom_embedder(specs, afe, config)
    _add_norm(specs, f"{afe}.s_to_c_trans.0", ts)
    _add_f32(specs, f"{afe}.s_to_c_trans.1.weight", (as_, ts))
    _add_norm(specs, f"{afe}.z_to_p_trans.0", tz)
    _add_f32(specs, f"{afe}.z_to_p_trans.1.weight", (az, tz))
    _add_f32(specs, f"{afe}.r_to_q_trans.weight", (as_, 3))
    if config.use_dynamics_conditioning:
        _add_f32(specs, f"{afe}.cond_to_q_trans.weight", (as_, 3))
        if config.downscale_condition_contrib:
            _add_f32(specs, f"{afe}.dt_gate_embed.taus", (config.dt_embed_num_timescales,))
    _add_atom_pair_mlp(specs, afe, config)

    coup_in = cs + as_
    coup_hid = config.coupling_transition_expansion_factor * coup_in
    for idx in range(config.diffusion_transformer_depth):
        layer = f"{sm}.layers.{idx}"
        coup = f"{layer}.coupling"
        _add_transition(
            specs, f"{coup}.s_to_q_mixer", coup_in, coup_hid, out_dim=as_, use_norm=False
        )
        _add_transition(
            specs, f"{coup}.q_to_s_mixer", coup_in, coup_hid, out_dim=cs, use_norm=False
        )
        _add_norm(specs, f"{coup}.q_coupling_cond.0", cs)
        _add_f32(specs, f"{coup}.q_coupling_cond.2.weight", (3 * as_ + 2 * cs, cs))
        _add_f32(specs, f"{coup}.q_coupling_cond.2.bias", (3 * as_ + 2 * cs,))
        _add_norm(specs, f"{coup}.s_coupling_cond.0", cs)
        _add_f32(specs, f"{coup}.s_coupling_cond.2.weight", (3 * cs + 2 * as_, cs))
        _add_f32(specs, f"{coup}.s_coupling_cond.2.bias", (3 * cs + 2 * as_,))
        _add_pair_bias_layer(
            specs, f"{layer}.atom_block.transformer_layer",
            dim=as_, dim_pairwise=az, dim_cond=cs,
            heads=config.atom_attention_heads, nested_attn=True,
        )
        _add_pair_bias_layer(
            specs, f"{layer}.token_block",
            dim=cs, dim_pairwise=cz, dim_cond=cs,
            heads=config.token_attention_heads, nested_attn=False,
        )

    _add_f32(specs, f"{sm}.r_token_to_a.weight", (cs, 3))
    readout = f"{sm}.readout"
    _add_f32(specs, f"{readout}.s_to_hidden.weight", (_READOUT_HIDDEN_DIM, cs))
    _add_f32(specs, f"{readout}.q_to_hidden.weight", (_READOUT_HIDDEN_DIM, as_))
    _add_norm(specs, f"{readout}.to_out.0", _READOUT_HIDDEN_DIM, bias=False)
    _add_f32(specs, f"{readout}.to_out.1.weight", (3, _READOUT_HIDDEN_DIM))
    return specs


def _c_contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    strides.reverse()
    return tuple(strides)


def _rebuild_tensor_v2(
    storage: Any, offset: Any, size: Any, stride: Any, requires_grad: Any, backward_hooks: Any
) -> _TensorSpec:
    if not isinstance(storage, _StorageRef):
        raise ValueError(f"Expected storage reference, got {type(storage)}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset != 0:
        raise ValueError(f"Only zero storage offset is supported, got {offset!r}")
    if not isinstance(size, (tuple, list)) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in size
    ):
        raise ValueError(f"Invalid tensor size: {size!r}")
    if (
        not isinstance(stride, (tuple, list))
        or len(stride) != len(size)
        or not all(isinstance(step, int) and not isinstance(step, bool) for step in stride)
    ):
        raise ValueError(f"Invalid tensor stride: {stride!r}")
    shape = tuple(int(dim) for dim in size)
    stride_tuple = tuple(int(step) for step in stride)
    if stride_tuple != _c_contiguous_strides(shape):
        raise ValueError(f"Non-contiguous stride rejected for shape {shape}: {stride_tuple}")
    numel = 1
    for dim in shape:
        numel *= dim
        if numel > _MAX_TENSOR_NUMEL:
            raise ValueError(f"Tensor exceeds maximum element count: {shape}")
    return _TensorSpec(storage, 0, shape, stride_tuple, bool(requires_grad), backward_hooks)


def _resolve_allowed_global(module: str, name: str) -> Any:
    import pickle

    pair = (module, name)
    if pair == ("collections", "OrderedDict"):
        return OrderedDict
    if pair == ("torch._utils", "_rebuild_tensor_v2"):
        return _rebuild_tensor_v2
    if module == "torch" and name in _STORAGE_TOKENS:
        return _STORAGE_TOKENS[name]
    raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def _preflight_pickle(payload: bytes) -> None:
    import pickletools

    if len(payload) > _MAX_PICKLE_BYTES:
        raise ValueError(f"Pickle payload exceeds {_MAX_PICKLE_BYTES} bytes: {len(payload)}")
    op_count = 0
    stop_count = 0
    last_op = ""
    last_stop = -1
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    memo_next = 0
    try:
        for opcode, arg, pos in pickletools.genops(payload):
            op_count += 1
            if op_count > _MAX_PICKLE_OPCODES:
                raise ValueError(f"Pickle opcode count exceeds {_MAX_PICKLE_OPCODES}")
            name = opcode.name
            if name in _BANNED_OPCODES:
                raise ValueError(f"Banned pickle opcode detected: {name}")
            if name == "PROTO":
                if not isinstance(arg, int) or arg < 0 or arg > _MAX_PICKLE_PROTOCOL:
                    raise ValueError(f"Unsupported pickle protocol: {arg!r}")
            elif name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise ValueError(f"Malformed GLOBAL operand: {arg!r}")
                module, attr = arg.split(" ", 1)
                _resolve_allowed_global(module, attr)
                stack.append(_UNKNOWN)
            elif name == "STACK_GLOBAL":
                if len(stack) < 2:
                    raise ValueError("STACK_GLOBAL underflow in pickle stream")
                attr = stack.pop()
                module = stack.pop()
                if not isinstance(module, str) or not isinstance(attr, str):
                    raise ValueError("STACK_GLOBAL requires literal module and name strings")
                _resolve_allowed_global(module, attr)
                stack.append(_UNKNOWN)
            elif name in _STRING_OPCODES and isinstance(arg, str):
                stack.append(arg)
            elif name == "MEMOIZE":
                memo[memo_next] = stack[-1] if stack else _UNKNOWN
                memo_next += 1
            elif name in _MEMO_PUT_OPCODES and isinstance(arg, int):
                memo[arg] = stack[-1] if stack else _UNKNOWN
            elif name in _MEMO_GET_OPCODES and isinstance(arg, int):
                stack.append(memo.get(arg, _UNKNOWN))
            elif name == "POP":
                if stack:
                    stack.pop()
            elif name == "DUP":
                stack.append(stack[-1] if stack else _UNKNOWN)
            elif name == "STOP":
                stop_count += 1
                last_stop = -1 if pos is None else pos
            else:
                stack.clear()
            last_op = name
    except Exception as error:
        if isinstance(error, ValueError):
            raise
        raise ValueError(f"Malformed pickle stream: {error}") from error
    if stop_count != 1 or last_op != "STOP" or last_stop + 1 != len(payload):
        raise ValueError(f"Pickle stream must end with one STOP opcode (found {stop_count})")


def _make_unpickler(payload: bytes) -> Any:
    import pickle

    class _BioEmu2Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            return _resolve_allowed_global(module, name)

        def persistent_load(self, pid: Any) -> _StorageRef:
            if not isinstance(pid, tuple) or len(pid) != 5:
                raise pickle.UnpicklingError(f"Invalid persistent_load tuple: {pid!r}")
            tag, storage_type, key, location, numel = pid
            if tag != "storage" or not isinstance(storage_type, _StorageToken):
                raise pickle.UnpicklingError(f"Disallowed storage descriptor: {pid!r}")
            if not isinstance(key, str) or not _STORAGE_KEY_RE.fullmatch(key):
                raise pickle.UnpicklingError(f"Invalid storage key: {key!r}")
            if location is not None and not isinstance(location, str):
                raise pickle.UnpicklingError(f"Invalid storage location: {location!r}")
            if isinstance(numel, bool) or not isinstance(numel, int) or numel < 0:
                raise pickle.UnpicklingError(f"Invalid storage element count: {numel!r}")
            if numel * storage_type.itemsize > _MAX_SINGLE_ENTRY_BYTES:
                raise pickle.UnpicklingError(f"Storage exceeds byte limit: {key}")
            return _StorageRef(storage_type, key, location, numel)

    return _BioEmu2Unpickler(io.BytesIO(payload))


def _validate_zip_name(name: str) -> PurePosixPath:
    if not name or "\\" in name or "\x00" in name:
        raise ValueError(f"Unsafe ZIP entry name: {name!r}")
    stripped = name[:-1] if name.endswith("/") else name
    if not stripped:
        raise ValueError(f"Unsafe empty ZIP entry name: {name!r}")
    logical = PurePosixPath(stripped)
    if logical.is_absolute() or any(part in {"", ".", ".."} for part in logical.parts):
        raise ValueError(f"ZIP entry escapes archive root: {name!r}")
    if logical.as_posix() != stripped:
        raise ValueError(f"ZIP entry path is not canonical: {name!r}")
    return logical


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytes:
    out = bytearray()
    while len(out) < nbytes:
        chunk = os.pread(fd, nbytes - len(out), offset + len(out))
        if not chunk:
            raise ValueError(f"Unexpected EOF reading {nbytes} bytes at offset {offset}")
        out.extend(chunk)
    return bytes(out)


def _pread_into_buffer(fd: int, buf: bytearray, nbytes: int, offset: int) -> None:
    view = memoryview(buf)
    filled = 0
    try:
        while filled < nbytes:
            chunk = os.pread(fd, nbytes - filled, offset + filled)
            if not chunk:
                raise ValueError(f"Unexpected EOF reading {nbytes} bytes at offset {offset}")
            end = filled + len(chunk)
            view[filled:end] = chunk
            filled = end
    finally:
        view.release()


def _local_data_offset(fd: int, info: zipfile.ZipInfo, expected_bytes: int, file_size: int) -> int:
    hdr_off = info.header_offset
    if hdr_off < 0 or hdr_off + _LOCAL_HEADER.size > file_size:
        raise ValueError(f"ZIP local header out of bounds for {info.filename!r}")
    raw_hdr = _pread_exact(fd, _LOCAL_HEADER.size, hdr_off)
    (
        sig, _ver, local_flag, local_comp, _mt, _md, _crc,
        local_csz, local_usz, fname_len, extra_len,
    ) = _LOCAL_HEADER.unpack(raw_hdr)
    if sig != _LOCAL_SIGNATURE:
        raise ValueError(f"Invalid ZIP local header signature for {info.filename!r}")
    if local_comp != zipfile.ZIP_STORED or local_flag != info.flag_bits:
        raise ValueError(f"ZIP local header mismatch for {info.filename!r}")
    if (
        (local_flag & _DATA_DESCRIPTOR_FLAG) == 0
        and local_usz != 0xFFFFFFFF
        and (local_usz != info.file_size or local_csz != info.compress_size)
    ):
        raise ValueError(f"ZIP local header size mismatch for {info.filename!r}")
    name_start = hdr_off + _LOCAL_HEADER.size
    data_offset = name_start + fname_len + extra_len
    if name_start + fname_len > file_size or data_offset + expected_bytes > file_size:
        raise ValueError(f"ZIP local payload out of bounds for {info.filename!r}")
    encoding = "utf-8" if (local_flag & _UTF8_FILENAME_FLAG) else "cp437"
    if _pread_exact(fd, fname_len, name_start) != info.filename.encode(encoding):
        raise ValueError(f"ZIP local filename mismatch for {info.filename!r}")
    return data_offset


def _read_bounded_entry(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int) -> bytes:
    with zf.open(info, "r") as member:
        data = member.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"ZIP entry {info.filename!r} exceeds size limit {max_bytes}")
    return data


def _validate_spec_and_entry(
    spec: _TensorSpec,
    entry_map: Mapping[str, zipfile.ZipInfo],
    prefix: str,
    key: str,
    seen_storages: set[str],
) -> tuple[zipfile.ZipInfo, int]:
    ref = spec.storage
    if ref.key in seen_storages:
        raise ValueError(f"Shared tensor storage key rejected: {ref.key!r} (tensor {key!r})")
    seen_storages.add(ref.key)
    entry_name = f"{prefix}/data/{ref.key}"
    info = entry_map.get(entry_name)
    if info is None:
        raise ValueError(f"Missing storage entry for {key!r}: {entry_name}")
    numel = 1
    for dim in spec.size:
        numel *= dim
    if ref.numel != numel:
        raise ValueError(
            f"Storage length mismatch for {key!r}: storage={ref.numel}, shape={spec.size}"
        )
    expected_bytes = numel * ref.token.itemsize
    if info.file_size != expected_bytes:
        raise ValueError(
            f"Storage size mismatch for {entry_name}: "
            f"expected {expected_bytes}, got {info.file_size}"
        )
    return info, expected_bytes


def _pread_float32_mx(
    fd: int, buf: bytearray, data_offset: int, nbytes: int, shape: tuple[int, ...], key: str
) -> mx.array:
    _pread_into_buffer(fd, buf, nbytes, data_offset)
    view = memoryview(buf)[:nbytes]
    try:
        arr = np.frombuffer(view, dtype="<f4").reshape(shape)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value detected in checkpoint tensor {key!r}")
        result = mx.array(arr)
        mx.eval(result)
        del arr
    finally:
        view.release()
    return result


def _load_checkpoint_impl(
    path: str | Path,
    config: BioEmu2Config,
    *,
    expected_sha256: str | None,
    expected_byte_size: int | None,
    expected_fingerprint: str | None,
) -> LoadedBioEmu2Checkpoint:
    expected_specs = expected_bioemu2_tensor_specs(config)
    handle, resolved = _open_resolved_regular_file(path)
    with handle:
        byte_size, sha256 = _verify_and_hash_open_file(
            handle,
            expected_sha256=expected_sha256,
            expected_byte_size=expected_byte_size,
            source_path=resolved,
            label="Checkpoint",
        )
        try:
            zf = zipfile.ZipFile(handle, "r")
        except zipfile.BadZipFile as error:
            raise ValueError(f"Checkpoint is not a valid ZIP archive: {resolved}") from error

        with zf:
            infos = zf.infolist()
            if not infos or len(infos) > _MAX_ZIP_ENTRIES:
                raise ValueError(f"Invalid checkpoint ZIP entry count: {len(infos)}")

            seen_names: set[str] = set()
            prefixes: set[str] = set()
            entry_map: dict[str, zipfile.ZipInfo] = {}
            total_bytes = 0
            for info in infos:
                if info.filename in seen_names:
                    raise ValueError(f"Duplicate ZIP entry detected: {info.filename!r}")
                seen_names.add(info.filename)
                if info.flag_bits & _ENCRYPTED_FLAG:
                    raise ValueError(f"Encrypted ZIP entry rejected: {info.filename!r}")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"ZIP symlink entry rejected: {info.filename!r}")
                if info.compress_type != zipfile.ZIP_STORED:
                    raise ValueError(f"Compressed ZIP entry rejected: {info.filename!r}")
                logical = _validate_zip_name(info.filename)
                canonical = logical.as_posix()
                if canonical in entry_map:
                    raise ValueError(f"Duplicate canonical ZIP entry: {canonical!r}")
                prefixes.add(logical.parts[0])
                if info.is_dir():
                    continue
                if info.file_size < 0 or info.file_size > _MAX_SINGLE_ENTRY_BYTES:
                    raise ValueError(f"ZIP entry {info.filename!r} exceeds size limit")
                total_bytes += info.file_size
                if total_bytes > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        f"Total uncompressed ZIP size exceeds {_MAX_TOTAL_UNCOMPRESSED_BYTES}"
                    )
                entry_map[canonical] = info

            if len(prefixes) != 1:
                raise ValueError(f"Expected one top-level ZIP prefix, found {sorted(prefixes)}")
            prefix = next(iter(prefixes))
            pkl_name = f"{prefix}/data.pkl"
            bo_name = f"{prefix}/byteorder"
            if pkl_name not in entry_map or bo_name not in entry_map:
                raise ValueError("Checkpoint ZIP missing data.pkl or byteorder")

            bo_raw = _read_bounded_entry(zf, entry_map[bo_name], 16)
            if bo_raw.decode("ascii", errors="strict").strip() != "little":
                raise ValueError(f"Unsupported checkpoint byteorder: {bo_raw!r}")

            pkl_bytes = _read_bounded_entry(zf, entry_map[pkl_name], _MAX_PICKLE_BYTES)
            _preflight_pickle(pkl_bytes)
            raw_root = _make_unpickler(pkl_bytes).load()
            del pkl_bytes

            if not isinstance(raw_root, (dict, OrderedDict)):
                raise ValueError(f"Checkpoint root must be a dict, got {type(raw_root)}")
            extra_root = sorted(set(raw_root) - {"model_ema", "model_fingerprint"})
            if extra_root:
                raise ValueError(f"Unexpected checkpoint root keys: {extra_root}")
            model_ema = raw_root.get("model_ema")
            if not isinstance(model_ema, (dict, OrderedDict)):
                raise ValueError("Checkpoint missing valid model_ema mapping")
            raw_fp = raw_root.get("model_fingerprint")
            if raw_fp is not None and not isinstance(raw_fp, str):
                raise ValueError(f"model_fingerprint must be str or None, got {type(raw_fp)}")
            if expected_fingerprint is not None and raw_fp != expected_fingerprint:
                raise ValueError(
                    f"Checkpoint model_fingerprint mismatch: "
                    f"expected {expected_fingerprint!r}, got {raw_fp!r}"
                )

            if "n_averaged" not in model_ema:
                raise ValueError("Checkpoint model_ema missing n_averaged")
            n_avg_spec = model_ema["n_averaged"]
            if (
                not isinstance(n_avg_spec, _TensorSpec)
                or n_avg_spec.size != ()
                or n_avg_spec.storage.token.kind != "int64"
            ):
                raise ValueError("model_ema['n_averaged'] must be a scalar int64 tensor")

            stripped: dict[str, _TensorSpec] = {}
            for key, value in model_ema.items():
                if not isinstance(key, str):
                    raise ValueError(f"model_ema key must be str, got {type(key)}")
                if key == "n_averaged":
                    continue
                if not key.startswith("module.") or not isinstance(value, _TensorSpec):
                    raise ValueError(f"Invalid model_ema entry: {key!r}")
                short_key = key[len("module.") :]
                if short_key in stripped:
                    raise ValueError(f"Duplicate stripped model_ema key: {short_key!r}")
                stripped[short_key] = value

            if set(stripped) != set(expected_specs):
                missing = sorted(set(expected_specs) - set(stripped))
                extra = sorted(set(stripped) - set(expected_specs))
                raise ValueError(
                    f"Checkpoint key mismatch: missing={missing[:8]} ({len(missing)}), "
                    f"unexpected={extra[:8]} ({len(extra)})"
                )
            for key, spec in stripped.items():
                exp_shape, exp_dtype = expected_specs[key]
                if spec.size != exp_shape or spec.storage.token.kind != exp_dtype:
                    raise ValueError(
                        f"Tensor spec mismatch for {key!r}: "
                        f"expected ({exp_shape}, {exp_dtype}), "
                        f"got ({spec.size}, {spec.storage.token.kind})"
                    )

            seen_storages: set[str] = set()
            n_avg_info, n_avg_bytes = _validate_spec_and_entry(
                n_avg_spec, entry_map, prefix, "n_averaged", seen_storages
            )
            plan: list[tuple[str, _TensorSpec, zipfile.ZipInfo, int]] = []
            max_tensor_bytes = 0
            for key, spec in stripped.items():
                info, nbytes = _validate_spec_and_entry(
                    spec, entry_map, prefix, key, seen_storages
                )
                if nbytes > max_tensor_bytes:
                    max_tensor_bytes = nbytes
                plan.append((key, spec, info, nbytes))

            fd = handle.fileno()
            n_avg_off = _local_data_offset(fd, n_avg_info, n_avg_bytes, byte_size)
            (n_averaged,) = struct.unpack("<q", _pread_exact(fd, 8, n_avg_off))

            # Reserve all retained MLX weights and the reusable host staging buffer.
            _admission.admit(additional_bytes=sum(item[3] for item in plan) + max_tensor_bytes)
            buf = bytearray(max_tensor_bytes)
            weights: dict[str, mx.array] = {}
            for key, spec, info, nbytes in plan:
                data_off = _local_data_offset(fd, info, nbytes, byte_size)
                weights[key] = _pread_float32_mx(fd, buf, data_off, nbytes, spec.size, key)

    return LoadedBioEmu2Checkpoint(
        config=config,
        weights=weights,
        n_averaged=int(n_averaged),
        model_fingerprint=raw_fp,
        checkpoint_sha256=sha256,
        checkpoint_byte_size=byte_size,
        config_sha256="",
        config_byte_size=0,
    )


def load_bioemu2_checkpoint(
    path: str | Path,
    config: BioEmu2Config | None = None,
) -> LoadedBioEmu2Checkpoint:
    """Stream pinned BioEmu-2 EMA weights directly into ``mx.array`` tensors.

    Always verifies exact ``BIOEMU2_CHECKPOINT_BYTE_SIZE``,
    ``BIOEMU2_CHECKPOINT_SHA256``, and ``BIOEMU2_MODEL_FINGERPRINT`` on the
    opened file descriptor before unpickling or streaming weights.

    Args:
        path: Path to the pinned ``checkpoint.ckpt`` file.
        config: Optional ``BioEmu2Config``. Defaults to
            ``default_bioemu2_config()``.

    Returns:
        ``LoadedBioEmu2Checkpoint`` containing validated MLX arrays and digests.

    Raises:
        ValueError: If integrity, ZIP, pickle, schema, layout, or finiteness
            validation fails.
    """
    resolved_config = default_bioemu2_config() if config is None else config
    return _load_checkpoint_impl(
        path,
        resolved_config,
        expected_sha256=BIOEMU2_CHECKPOINT_SHA256,
        expected_byte_size=BIOEMU2_CHECKPOINT_BYTE_SIZE,
        expected_fingerprint=BIOEMU2_MODEL_FINGERPRINT,
    )


def _load_bioemu2_checkpoint_unpinned(
    path: str | Path,
    config: BioEmu2Config,
    *,
    expected_fingerprint: str | None = None,
) -> LoadedBioEmu2Checkpoint:
    """Unpinned checkpoint reader reserved strictly for synthetic unit tests."""
    return _load_checkpoint_impl(
        path,
        config,
        expected_sha256=None,
        expected_byte_size=None,
        expected_fingerprint=expected_fingerprint,
    )


__all__ = [
    "BIOEMU2_CHECKPOINT_BYTE_SIZE",
    "BIOEMU2_CHECKPOINT_FILENAME",
    "BIOEMU2_CHECKPOINT_REPO",
    "BIOEMU2_CHECKPOINT_REVISION",
    "BIOEMU2_CHECKPOINT_SHA256",
    "BIOEMU2_CONFIG_BYTE_SIZE",
    "BIOEMU2_CONFIG_FILENAME",
    "BIOEMU2_CONFIG_SHA256",
    "BIOEMU2_MODEL_FINGERPRINT",
    "BioEmu2Config",
    "LoadedBioEmu2Checkpoint",
    "default_bioemu2_config",
    "expected_bioemu2_tensor_specs",
    "load_bioemu2_checkpoint",
    "load_bioemu2_config",
]
