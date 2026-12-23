"""Smoke and contract tests for the Torch-free BioEmu-2 MLX runtime."""

from __future__ import annotations

import gc
import importlib.util
import inspect
import pickletools
import stat
import struct
import warnings
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

import mlx_atomistic
from mlx_atomistic import _bioemu2_weights as bioemu2_weights
from mlx_atomistic._bioemu2_features import (
    CHIGNOLIN_NUM_ATOMS,
    CHIGNOLIN_NUM_TOKENS,
    CHIGNOLIN_PADDED_ATOMS,
    CHIGNOLIN_RESIDUE_TEMPLATES,
    CHIGNOLIN_SEQUENCE,
    BioEmu2Features,
    build_chignolin_features,
    decode_atom_name,
    encode_atom_name,
    evaluate_protein_geometry,
    format_heavy_atom_pdb,
    write_heavy_atom_pdb,
)
from mlx_atomistic._bioemu2_model import (
    augment_coordinates,
    compute_random_augmentation_from_noise,
    compute_static_context,
    compute_trunk_embeddings,
    denoise_step,
    edm_sample_schedule,
    release_mlx_memory,
    run_edm_sampler,
    weighted_rigid_align,
)
from mlx_atomistic._bioemu2_weights import (
    BIOEMU2_CONFIG_BYTE_SIZE,
    BioEmu2Config,
    _load_bioemu2_checkpoint_unpinned,
    expected_bioemu2_tensor_specs,
    load_bioemu2_checkpoint,
    load_bioemu2_config,
)

_ARCHIVE_PREFIX = "checkpoint.surgery"
_LAYER_NORM_EPS = 1e-5
_ATTENTION_MASK_VALUE = -1e6
_SCATTER_MEAN_EPS = 1e-6
_CONTACT_CUTOFF_MIN = 4.0
_CONTACT_CUTOFF_MAX = 20.0
_ALLOWED_GLOBALS = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch", "FloatStorage"),
        ("torch", "LongStorage"),
        ("torch._utils", "_rebuild_tensor_v2"),
    }
)


def _tiny_config() -> BioEmu2Config:
    """Return a compact BioEmu-2 configuration exercising all model branches."""
    return BioEmu2Config(
        token_s=16,
        token_z=8,
        s_input_dim=87,
        msa_s=8,
        msa_blocks=1,
        pairmixer_blocks=1,
        atom_s=8,
        atom_z=4,
        a_s=16,
        a_z=8,
        atoms_per_window_queries=4,
        atoms_per_window_keys=8,
        atom_attention_heads=2,
        token_attention_heads=2,
        dim_fourier=8,
        diffusion_transformer_depth=1,
        conditioning_transition_layers=1,
        num_token_types=33,
        num_msa_tokens=33,
        num_pocket_classes=4,
        num_bins_distogram=8,
        sigma_min=0.0004,
        sigma_max=160.0,
        sigma_data=16.0,
        use_contact_conditioning=True,
        use_method_conditioning=True,
        embed_method_into_pairs=True,
        use_paired_feature=True,
        use_unconditional_branch=True,
        use_lns=False,
        use_dynamics_conditioning=True,
        downscale_condition_contrib=True,
        dt_embed_num_timescales=4,
        atom_encoder_depth=1,
        atom_encoder_heads=2,
        r_max=4,
        s_max=2,
        num_method_types=17,
        num_contact_classes=5,
        coupling_transition_expansion_factor=2,
    )


def _c_contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides: list[int] = []
    acc = 1
    for dim in reversed(shape):
        strides.append(acc)
        acc *= dim
    strides.reverse()
    return tuple(strides)


def _pkl_str(value: str) -> bytes:
    encoded = value.encode("utf-8")
    if len(encoded) < 256:
        return b"\x8c" + bytes([len(encoded)]) + encoded
    return b"X" + struct.pack("<I", len(encoded)) + encoded


def _pkl_int(value: int) -> bytes:
    if 0 <= value <= 255:
        return b"K" + bytes([value])
    if 0 <= value <= 65535:
        return b"M" + struct.pack("<H", value)
    return b"J" + struct.pack("<i", value)


def _pkl_tuple(items: list[bytes]) -> bytes:
    if not items:
        return b")"
    if len(items) == 1:
        return items[0] + b"\x85"
    if len(items) == 2:
        return items[0] + items[1] + b"\x86"
    if len(items) == 3:
        return items[0] + items[1] + items[2] + b"\x87"
    return b"(" + b"".join(items) + b"t"


def _pkl_stack_global(module: str, name: str) -> bytes:
    return _pkl_str(module) + _pkl_str(name) + b"\x93"


def _pkl_ordered_dict(entries: list[tuple[str, bytes]]) -> bytes:
    out = bytearray(_pkl_stack_global("collections", "OrderedDict") + b")R")
    if entries:
        out.append(ord("("))
        for key, val in entries:
            out.extend(_pkl_str(key))
            out.extend(val)
        out.append(ord("u"))
    return bytes(out)


def _pkl_tensor_v2(
    storage_global: tuple[str, str],
    storage_key: str,
    storage_numel: int,
    offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
) -> bytes:
    pid_tuple = _pkl_tuple(
        [
            _pkl_str("storage"),
            _pkl_stack_global(storage_global[0], storage_global[1]),
            _pkl_str(storage_key),
            _pkl_str("cpu"),
            _pkl_int(storage_numel),
        ]
    )
    args = _pkl_tuple(
        [
            pid_tuple + b"Q",
            _pkl_int(offset),
            _pkl_tuple([_pkl_int(dim) for dim in shape]),
            _pkl_tuple([_pkl_int(step) for step in stride]),
            b"\x89",
            _pkl_ordered_dict([]),
        ]
    )
    return _pkl_stack_global("torch._utils", "_rebuild_tensor_v2") + args + b"R"


def _make_synthetic_weights_np(config: BioEmu2Config, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {}
    for key, (shape, dtype_name) in expected_bioemu2_tensor_specs(config).items():
        assert dtype_name == "float32"
        if key.endswith(".taus"):
            arr = np.exp(np.linspace(-2.0, 1.0, shape[0], dtype=np.float64)).astype(np.float32)
        elif key.endswith(".quality_factors"):
            arr = np.linspace(0.5, 2.0, shape[0], dtype=np.float64).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.15, size=shape).astype(np.float32)
        weights[key] = arr
    return weights


def _build_checkpoint_pickle(
    tensors: dict[str, np.ndarray],
    *,
    n_averaged: int = 42,
    fingerprint: str | None = "synthetic-test-fp",
    offset_overrides: dict[str, int] | None = None,
    stride_overrides: dict[str, tuple[int, ...]] | None = None,
    shape_overrides: dict[str, tuple[int, ...]] | None = None,
    shared_storage: tuple[str, str] | None = None,
    extra_entries: list[tuple[str, bytes]] | None = None,
) -> tuple[bytes, dict[str, bytes]]:
    offset_map = offset_overrides or {}
    stride_map = stride_overrides or {}
    shape_map = shape_overrides or {}

    storage_files: dict[str, bytes] = {}
    key_to_storage: dict[str, str] = {}
    model_ema_items: list[tuple[str, bytes]] = []

    next_id = 0
    navg_key = str(next_id)
    next_id += 1
    storage_files[navg_key] = struct.pack("<q", n_averaged)
    model_ema_items.append(
        (
            "n_averaged",
            _pkl_tensor_v2(("torch", "LongStorage"), navg_key, 1, 0, (), ()),
        )
    )

    for short_key, arr in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        if shared_storage is not None and short_key == shared_storage[0]:
            s_key = key_to_storage[shared_storage[1]]
            s_numel = int(arr_f32.size)
        else:
            s_key = str(next_id)
            next_id += 1
            raw = arr_f32.tobytes(order="C")
            extra_offset = offset_map.get(short_key, 0)
            if extra_offset > 0:
                raw = raw + b"\x00" * (4 * extra_offset)
            storage_files[s_key] = raw
            s_numel = int(arr_f32.size) + extra_offset
            key_to_storage[short_key] = s_key

        shape = shape_map.get(short_key, tuple(arr_f32.shape))
        stride = stride_map.get(short_key, _c_contiguous_strides(shape))
        offset = offset_map.get(short_key, 0)
        model_ema_items.append(
            (
                f"module.{short_key}",
                _pkl_tensor_v2(("torch", "FloatStorage"), s_key, s_numel, offset, shape, stride),
            )
        )

    if extra_entries:
        model_ema_items.extend(extra_entries)

    root_items: list[tuple[str, bytes]] = [("model_ema", _pkl_ordered_dict(model_ema_items))]
    if fingerprint is not None:
        root_items.append(("model_fingerprint", _pkl_str(fingerprint)))
    pkl_bytes = b"\x80\x04" + _pkl_ordered_dict(root_items) + b"."
    return pkl_bytes, storage_files


def _write_checkpoint_zip(
    path: Path,
    pkl_bytes: bytes,
    storage_files: dict[str, bytes],
    *,
    prefix: str = _ARCHIVE_PREFIX,
    byteorder: bytes = b"little",
    compress_entry: str | None = None,
    extra_zip_entries: list[tuple[str, bytes, int, int]] | None = None,
    set_encrypted: bool = False,
) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            pkl_name = f"{prefix}/data.pkl"
            pkl_comp = (
                zipfile.ZIP_DEFLATED if compress_entry == "data.pkl" else zipfile.ZIP_STORED
            )
            info_pkl = zipfile.ZipInfo(pkl_name)
            info_pkl.compress_type = pkl_comp
            zf.writestr(info_pkl, pkl_bytes)

            bo_info = zipfile.ZipInfo(f"{prefix}/byteorder")
            bo_info.compress_type = zipfile.ZIP_STORED
            zf.writestr(bo_info, byteorder)

            for s_key, payload in storage_files.items():
                name = f"{prefix}/data/{s_key}"
                info = zipfile.ZipInfo(name)
                info.compress_type = (
                    zipfile.ZIP_DEFLATED if compress_entry == s_key else zipfile.ZIP_STORED
                )
                zf.writestr(info, payload)

            if extra_zip_entries:
                for name, payload, comp, ext_attr in extra_zip_entries:
                    info = zipfile.ZipInfo(name)
                    info.compress_type = comp
                    info.external_attr = ext_attr
                    zf.writestr(info, payload)

    if set_encrypted:
        raw = bytearray(path.read_bytes())
        lh_idx = raw.index(b"PK\x03\x04")
        cd_idx = raw.index(b"PK\x01\x02")
        lh_flags = struct.unpack_from("<H", raw, lh_idx + 6)[0] | 0x01
        cd_flags = struct.unpack_from("<H", raw, cd_idx + 8)[0] | 0x01
        struct.pack_into("<H", raw, lh_idx + 6, lh_flags)
        struct.pack_into("<H", raw, cd_idx + 8, cd_flags)
        path.write_bytes(bytes(raw))
    return path


def _extract_globals_from_pickle(payload: bytes) -> set[tuple[str, str]]:
    stack: list[Any] = []
    found: set[tuple[str, str]] = set()
    for opcode, arg, _pos in pickletools.genops(payload):
        if opcode.name == "PROTO":
            assert arg == 4
        elif opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}:
            stack.append(arg)
        elif opcode.name == "STACK_GLOBAL":
            attr = stack.pop()
            mod = stack.pop()
            found.add((mod, attr))
            stack.append(None)
        elif opcode.name == "GLOBAL":
            raise AssertionError(f"Expected STACK_GLOBAL, found GLOBAL {arg!r}")
        else:
            stack.clear()
    return found


def test_public_loader_signatures_have_no_bypass_flags() -> None:
    cfg_params = list(inspect.signature(load_bioemu2_config).parameters)
    ckpt_params = list(inspect.signature(load_bioemu2_checkpoint).parameters)
    assert cfg_params == ["path"]
    assert ckpt_params == ["path", "config"]

    banned_tokens = ("verify", "digest", "sha", "fingerprint", "pin", "skip", "unsafe")
    for name in cfg_params + ckpt_params:
        lowered = name.lower()
        assert not any(token in lowered for token in banned_tokens)


def test_pinned_config_and_checkpoint_reject_size_and_digest_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_cfg = tmp_path / "short_config.yaml"
    short_cfg.write_bytes(b"short")
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_bioemu2_config(short_cfg)

    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_bytes(b"A" * BIOEMU2_CONFIG_BYTE_SIZE)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bioemu2_config(bad_cfg)

    short_ckpt = tmp_path / "short.ckpt"
    short_ckpt.write_bytes(b"not-a-real-checkpoint")
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_bioemu2_checkpoint(short_ckpt)

    tampered_ckpt = tmp_path / "tampered.ckpt"
    tampered_bytes = b"tampered-checkpoint-bytes"
    tampered_ckpt.write_bytes(tampered_bytes)
    monkeypatch.setattr(bioemu2_weights, "BIOEMU2_CHECKPOINT_BYTE_SIZE", len(tampered_bytes))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bioemu2_checkpoint(tampered_ckpt, _tiny_config())


def test_unpinned_loader_happy_path_matches_exact_float32(tmp_path: Path) -> None:
    cfg = _tiny_config()
    expected_np = _make_synthetic_weights_np(cfg, seed=11)
    pkl_bytes, storage_files = _build_checkpoint_pickle(
        expected_np, n_averaged=137, fingerprint="fp-happy-1"
    )
    assert _extract_globals_from_pickle(pkl_bytes) == _ALLOWED_GLOBALS

    ckpt_path = _write_checkpoint_zip(tmp_path / "tiny_happy.ckpt", pkl_bytes, storage_files)
    loaded = _load_bioemu2_checkpoint_unpinned(
        ckpt_path, cfg, expected_fingerprint="fp-happy-1"
    )
    assert loaded.n_averaged == 137
    assert loaded.model_fingerprint == "fp-happy-1"
    assert set(loaded.weights) == set(expected_np)
    assert all(not key.startswith("module.") for key in loaded.weights)
    for key, arr in expected_np.items():
        observed = np.asarray(loaded.weights[key], dtype=np.float32)
        assert np.array_equal(observed, arr), f"mismatch on {key}"


@pytest.mark.parametrize(
    ("module", "attr"),
    [
        ("os", "system"),
        ("builtins", "dict"),
        ("torch", "DoubleStorage"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch", "Size"),
    ],
)
def test_checkpoint_rejects_disallowed_pickle_globals(
    tmp_path: Path, module: str, attr: str
) -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=3)
    bad_entry = ("module.evil", _pkl_stack_global(module, attr) + b")R")
    pkl_bytes, storage_files = _build_checkpoint_pickle(weights_np, extra_entries=[bad_entry])
    ckpt_path = _write_checkpoint_zip(
        tmp_path / f"bad_{module}_{attr}.ckpt", pkl_bytes, storage_files
    )
    with pytest.raises(ValueError, match="Disallowed pickle global"):
        _load_bioemu2_checkpoint_unpinned(ckpt_path, cfg)


@pytest.mark.parametrize(
    ("case_name", "payload", "pattern"),
    [
        ("ext1", b"\x80\x04\x82\x01.", "Banned pickle opcode"),
        ("inst", b"\x80\x04(ios\nsystem\n.", "Banned pickle opcode"),
        ("obj", b"\x80\x04(o.", "Banned pickle opcode"),
        ("proto6", b"\x80\x06N.", "Unsupported pickle protocol"),
        (
            "non_literal_stack_global",
            b"\x80\x04ccollections\nOrderedDict\nccollections\nOrderedDict\n\x93.",
            "STACK_GLOBAL requires literal",
        ),
    ],
)
def test_checkpoint_rejects_banned_or_malformed_pickle_opcodes(
    tmp_path: Path, case_name: str, payload: bytes, pattern: str
) -> None:
    cfg = _tiny_config()
    ckpt_path = _write_checkpoint_zip(tmp_path / f"{case_name}.ckpt", payload, {})
    with pytest.raises(ValueError, match=pattern):
        _load_bioemu2_checkpoint_unpinned(ckpt_path, cfg)


def test_checkpoint_rejects_trailing_bytes_after_stop(tmp_path: Path) -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=5)
    pkl_bytes, storage_files = _build_checkpoint_pickle(weights_np)
    ckpt_path = _write_checkpoint_zip(tmp_path / "trailing.ckpt", pkl_bytes + b"x", storage_files)
    with pytest.raises(ValueError, match="one STOP opcode"):
        _load_bioemu2_checkpoint_unpinned(ckpt_path, cfg)


def test_checkpoint_rejects_zip_hardening_violations(tmp_path: Path) -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=9)
    pkl_bytes, storage_files = _build_checkpoint_pickle(weights_np)

    deflated = _write_checkpoint_zip(
        tmp_path / "deflated.ckpt", pkl_bytes, storage_files, compress_entry="data.pkl"
    )
    with pytest.raises(ValueError, match="Compressed ZIP entry"):
        _load_bioemu2_checkpoint_unpinned(deflated, cfg)

    traversal = _write_checkpoint_zip(
        tmp_path / "traversal.ckpt",
        pkl_bytes,
        storage_files,
        extra_zip_entries=[("../evil", b"x", zipfile.ZIP_STORED, 0)],
    )
    with pytest.raises(ValueError, match="escapes archive root"):
        _load_bioemu2_checkpoint_unpinned(traversal, cfg)

    duplicate = _write_checkpoint_zip(
        tmp_path / "duplicate.ckpt",
        pkl_bytes,
        storage_files,
        extra_zip_entries=[(f"{_ARCHIVE_PREFIX}/byteorder", b"little", zipfile.ZIP_STORED, 0)],
    )
    with pytest.raises(ValueError, match="Duplicate ZIP entry"):
        _load_bioemu2_checkpoint_unpinned(duplicate, cfg)

    multi_prefix = _write_checkpoint_zip(
        tmp_path / "multi_prefix.ckpt",
        pkl_bytes,
        storage_files,
        extra_zip_entries=[("other/extra", b"x", zipfile.ZIP_STORED, 0)],
    )
    with pytest.raises(ValueError, match="one top-level ZIP prefix"):
        _load_bioemu2_checkpoint_unpinned(multi_prefix, cfg)

    encrypted = _write_checkpoint_zip(
        tmp_path / "encrypted.ckpt", pkl_bytes, storage_files, set_encrypted=True
    )
    with pytest.raises(ValueError, match="Encrypted ZIP entry"):
        _load_bioemu2_checkpoint_unpinned(encrypted, cfg)

    symlink = _write_checkpoint_zip(
        tmp_path / "symlink.ckpt",
        pkl_bytes,
        storage_files,
        extra_zip_entries=[
            (f"{_ARCHIVE_PREFIX}/link", b"target", zipfile.ZIP_STORED, (stat.S_IFLNK | 0o777) << 16)
        ],
    )
    with pytest.raises(ValueError, match="symlink entry"):
        _load_bioemu2_checkpoint_unpinned(symlink, cfg)


def test_checkpoint_rejects_tensor_and_schema_violations(tmp_path: Path) -> None:
    cfg = _tiny_config()
    base_np = _make_synthetic_weights_np(cfg, seed=13)
    target_key = "sequence_embedder.s_init.weight"
    second_key = "sequence_embedder.z_init_1.weight"
    target_shape = base_np[target_key].shape

    pkl_ok, storages_ok = _build_checkpoint_pickle(base_np)
    big_endian = _write_checkpoint_zip(
        tmp_path / "big_endian.ckpt", pkl_ok, storages_ok, byteorder=b"big"
    )
    with pytest.raises(ValueError, match="byteorder"):
        _load_bioemu2_checkpoint_unpinned(big_endian, cfg)

    pkl_off, storages_off = _build_checkpoint_pickle(base_np, offset_overrides={target_key: 1})
    off_path = _write_checkpoint_zip(tmp_path / "offset.ckpt", pkl_off, storages_off)
    with pytest.raises(ValueError, match="zero storage offset"):
        _load_bioemu2_checkpoint_unpinned(off_path, cfg)

    bad_stride = (1, target_shape[0])
    pkl_str, storages_str = _build_checkpoint_pickle(
        base_np, stride_overrides={target_key: bad_stride}
    )
    stride_path = _write_checkpoint_zip(tmp_path / "stride.ckpt", pkl_str, storages_str)
    with pytest.raises(ValueError, match="Non-contiguous stride"):
        _load_bioemu2_checkpoint_unpinned(stride_path, cfg)

    pkl_shared, storages_shared = _build_checkpoint_pickle(
        base_np, shared_storage=(second_key, target_key)
    )
    shared_path = _write_checkpoint_zip(tmp_path / "shared.ckpt", pkl_shared, storages_shared)
    with pytest.raises(ValueError, match="Shared tensor storage"):
        _load_bioemu2_checkpoint_unpinned(shared_path, cfg)

    nan_np = dict(base_np)
    nan_arr = nan_np[target_key].copy()
    nan_arr[0, 0] = np.nan
    nan_np[target_key] = nan_arr
    pkl_nan, storages_nan = _build_checkpoint_pickle(nan_np)
    nan_path = _write_checkpoint_zip(tmp_path / "nan.ckpt", pkl_nan, storages_nan)
    with pytest.raises(ValueError, match="Non-finite value"):
        _load_bioemu2_checkpoint_unpinned(nan_path, cfg)

    inf_np = dict(base_np)
    inf_arr = inf_np[target_key].copy()
    inf_arr[0, 0] = np.inf
    inf_np[target_key] = inf_arr
    pkl_inf, storages_inf = _build_checkpoint_pickle(inf_np)
    inf_path = _write_checkpoint_zip(tmp_path / "inf.ckpt", pkl_inf, storages_inf)
    with pytest.raises(ValueError, match="Non-finite value"):
        _load_bioemu2_checkpoint_unpinned(inf_path, cfg)

    missing_np = dict(base_np)
    del missing_np[target_key]
    pkl_miss, storages_miss = _build_checkpoint_pickle(missing_np)
    miss_path = _write_checkpoint_zip(tmp_path / "missing.ckpt", pkl_miss, storages_miss)
    with pytest.raises(ValueError, match="Checkpoint key mismatch"):
        _load_bioemu2_checkpoint_unpinned(miss_path, cfg)

    extra_np = dict(base_np)
    extra_np["extra_unexpected"] = np.zeros((2,), dtype=np.float32)
    pkl_extra, storages_extra = _build_checkpoint_pickle(extra_np)
    extra_path = _write_checkpoint_zip(tmp_path / "extra.ckpt", pkl_extra, storages_extra)
    with pytest.raises(ValueError, match="Checkpoint key mismatch"):
        _load_bioemu2_checkpoint_unpinned(extra_path, cfg)

    wrong_shape = (target_shape[1], target_shape[0])
    pkl_shape, storages_shape = _build_checkpoint_pickle(
        base_np, shape_overrides={target_key: wrong_shape}
    )
    shape_path = _write_checkpoint_zip(tmp_path / "shape.ckpt", pkl_shape, storages_shape)
    with pytest.raises(ValueError, match="Tensor spec mismatch"):
        _load_bioemu2_checkpoint_unpinned(shape_path, cfg)

    fp_path = _write_checkpoint_zip(tmp_path / "fp.ckpt", pkl_ok, storages_ok)
    with pytest.raises(ValueError, match="model_fingerprint mismatch"):
        _load_bioemu2_checkpoint_unpinned(fp_path, cfg, expected_fingerprint="different-fp")


def _rotation_between(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    u = src / np.linalg.norm(src)
    v = dst / np.linalg.norm(dst)
    cross = np.cross(u, v)
    dot = float(np.dot(u, v))
    if np.linalg.norm(cross) < 1e-12:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(u[1]) > 0.9:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = axis - np.dot(axis, u) * u
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + skew @ skew / (1.0 + dot)


def _build_extended_chignolin_coords(features: BioEmu2Features) -> np.ndarray:
    """Place Chignolin residue templates in a clash-free trans-extended chain."""
    coords = np.zeros((features.num_atoms, 3), dtype=np.float64)
    offset = 0
    prev_c: np.ndarray | None = None
    for res_idx, res_name in enumerate(features.residue_names):
        template = CHIGNOLIN_RESIDUE_TEMPLATES[res_name]
        raw = np.asarray(template.coords, dtype=np.float64)
        n_idx = template.atom_names.index("N")
        c_idx = template.atom_names.index("C")
        nc_vec = raw[c_idx] - raw[n_idx]
        rot = _rotation_between(nc_vec, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        rotated = raw @ rot.T
        if res_idx % 2 == 1:
            flip_x = np.diag([1.0, -1.0, -1.0])
            rotated = rotated @ flip_x.T
        if prev_c is None:
            shift = -rotated[n_idx]
        else:
            shift = prev_c + np.array([1.33, 0.0, 0.0], dtype=np.float64) - rotated[n_idx]
        placed = rotated + shift[None, :]
        end = offset + len(template.atom_names)
        coords[offset:end] = placed
        prev_c = placed[c_idx]
        offset = end
    return coords


def test_chignolin_features_and_padding_contract() -> None:
    feats = build_chignolin_features(mode="structure")
    assert CHIGNOLIN_SEQUENCE == "GYDPETGTWG"
    assert feats.sequence == CHIGNOLIN_SEQUENCE
    assert feats.num_tokens == CHIGNOLIN_NUM_TOKENS == 10
    assert feats.num_atoms == CHIGNOLIN_NUM_ATOMS == 76
    assert feats.num_atoms_padded == CHIGNOLIN_PADDED_ATOMS == 96

    expected_res = ("GLY", "TYR", "ASP", "PRO", "GLU", "THR", "GLY", "THR", "TRP", "GLY")
    expected_counts = (4, 12, 8, 7, 9, 7, 4, 7, 14, 4)
    assert feats.residue_names == expected_res
    observed_counts = tuple(feats.atom_residue_indices.count(i) for i in range(10))
    assert observed_counts == expected_counts
    assert sum(observed_counts) == 76

    assert np.all(feats.method_feature == 7)
    assert np.all(feats.msa_paired == 1.0)
    assert np.all(feats.contact_conditioning[..., 0] == 1.0)
    assert np.all(feats.contact_conditioning[..., 1:] == 0.0)
    assert np.all(feats.token_bonds == 0.0)
    assert np.all(feats.pocket_feature == 0)
    assert np.array_equal(feats.ref_space_uid, feats.token_idx_at_atom)

    eq_feats = build_chignolin_features(mode="equilibrium")
    assert np.all(eq_feats.method_feature == 4)

    feats_128 = build_chignolin_features(mode="structure", padded_atoms=128)
    assert feats_128.num_atoms_padded == 128
    assert feats_128.template_coords.shape == (1, 128, 3)
    assert feats_128.atom_pad_mask.shape == (1, 128)
    assert np.all(feats_128.atom_pad_mask[0, :76])
    assert not np.any(feats_128.atom_pad_mask[0, 76:])
    assert np.all(feats_128.ref_space_uid[0, 76:] == -1)
    assert np.array_equal(feats_128.ref_space_uid, feats_128.token_idx_at_atom)


def test_atom_name_encoding_round_trip() -> None:
    for name in ("N", "CA", "CB", "CD1", "CH2", "OG1", "OD2", "C123"):
        encoded = encode_atom_name(name, max_pad=4)
        assert len(encoded) == 4
        assert encoded[len(name) :] == [0] * (4 - len(name))
        assert decode_atom_name(encoded) == name

    with pytest.raises(ValueError, match="exceeds max_pad"):
        encode_atom_name("ABCDE", max_pad=4)
    with pytest.raises(ValueError, match="non-negative"):
        encode_atom_name("CA", max_pad=-1)
    with pytest.raises(ValueError, match="non-printable"):
        encode_atom_name("C\n", max_pad=4)
    with pytest.raises(ValueError, match="outside"):
        decode_atom_name([95, 0, 0, 0])


def test_pdb_formatter_and_writer(tmp_path: Path) -> None:
    feats = build_chignolin_features(mode="structure")
    coords = _build_extended_chignolin_coords(feats)
    text = format_heavy_atom_pdb(feats, coords)
    lines = text.splitlines()
    atom_lines = [line for line in lines if line.startswith("ATOM  ")]
    ter_lines = [line for line in lines if line.startswith("TER   ")]
    end_lines = [line for line in lines if line == "END"]
    assert len(atom_lines) == 76
    assert len(ter_lines) == 1
    assert len(end_lines) == 1

    for idx, line in enumerate(atom_lines):
        res_seq = int(line[22:26])
        res_name = line[17:20].strip()
        assert res_seq == feats.atom_residue_indices[idx] + 1
        assert res_name == feats.residue_names[feats.atom_residue_indices[idx]]

    out_path = write_heavy_atom_pdb(tmp_path / "chignolin.pdb", feats, coords)
    assert out_path.read_text(encoding="utf-8") == text

    bad_nan = coords.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        format_heavy_atom_pdb(feats, bad_nan)

    bad_range = coords.copy()
    bad_range[0, 0] = 10000.0
    with pytest.raises(ValueError, match="bounds"):
        format_heavy_atom_pdb(feats, bad_range)


def test_evaluate_protein_geometry_diagnostics() -> None:
    feats = build_chignolin_features(mode="structure")

    nan_coords = np.zeros((feats.num_atoms, 3), dtype=np.float64)
    nan_coords[3, 1] = np.nan
    nan_report = evaluate_protein_geometry(feats, nan_coords)
    assert nan_report["all_finite"] is False
    assert nan_report["geometry_windows_passed"] is False
    assert nan_report["bonds_in_window"] == 0
    assert nan_report["bonds_out_of_window"] == nan_report["bonds_total"]

    good_coords = _build_extended_chignolin_coords(feats)
    good_report = evaluate_protein_geometry(feats, good_coords)
    assert good_report["all_finite"] is True
    assert good_report["bonds_out_of_window"] == 0
    assert good_report["severe_clashes_lt_1_2A"] == 0
    assert good_report["geometry_windows_passed"] is True

    stretched = good_coords.copy()
    stretched[4:] += np.array([5.0, 0.0, 0.0], dtype=np.float64)
    stretch_report = evaluate_protein_geometry(feats, stretched)
    assert stretch_report["bonds_out_of_window"] >= 1
    assert stretch_report["bond_outliers"][0]["kind"] == "peptide"
    assert stretch_report["geometry_windows_passed"] is False

    # Place every atom far apart, then collapse only 1-2 (N-CA) and 1-3 (CA-O) in GLY 1.
    excl_coords = np.zeros((feats.num_atoms, 3), dtype=np.float64)
    excl_coords[:, 0] = np.arange(feats.num_atoms, dtype=np.float64) * 10.0
    # Keep O > 2.0 A from N while 0.5 A from CA (1-3 with CA).
    excl_coords[0] = np.array([0.0, 0.0, 0.0])  # GLY 1 N
    excl_coords[1] = np.array([1.5, 0.0, 0.0])  # GLY 1 CA (1-2 with N)
    excl_coords[2] = np.array([1.8, 0.4, 0.0])  # GLY 1 C (1-3 with N)
    excl_coords[3] = np.array([2.0, 0.0, 0.0])  # GLY 1 O (1-3 with CA, >= 2.0 A from N)
    excl_report = evaluate_protein_geometry(feats, excl_coords)
    assert excl_report["severe_clashes_lt_1_2A"] == 0
    assert excl_report["clashes_lt_2_0A"] == 0

    clash_coords = np.zeros((feats.num_atoms, 3), dtype=np.float64)
    clash_coords[:, 0] = np.arange(feats.num_atoms, dtype=np.float64) * 20.0
    clash_coords[40] = clash_coords[0] + np.array([0.9, 0.0, 0.0])  # < 1.2 A severe clash
    clash_coords[60] = clash_coords[20] + np.array([1.6, 0.0, 0.0])  # < 2.0 A clash
    clash_report = evaluate_protein_geometry(feats, clash_coords)
    assert clash_report["severe_clashes_lt_1_2A"] == 1
    assert clash_report["clashes_lt_2_0A"] == 2
    assert clash_report["geometry_windows_passed"] is False


def test_bioemu2_notices_file_contains_upstream_licenses() -> None:
    notices_path = Path(mlx_atomistic.__file__).resolve().parent / "BIOEMU2_NOTICES.txt"
    assert notices_path.is_file()
    text = notices_path.read_text(encoding="utf-8")
    assert "Microsoft" in text
    assert "Boltz" in text
    assert "PyTorch3D" in text


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    mat = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(mat)
    if np.linalg.det(q) < 0.0:
        q[:, 2] *= -1.0
    return q


def _np_kabsch(
    src: np.ndarray, dst: np.ndarray, weights: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = (weights * mask)[..., None]
    w_sum = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-12)
    src_c_mean = np.sum(w * src, axis=1, keepdims=True) / w_sum
    dst_c_mean = np.sum(w * dst, axis=1, keepdims=True) / w_sum
    src_c = src - src_c_mean
    dst_c = dst - dst_c_mean
    cov = np.einsum("bni,bnj->bij", w * dst_c, src_c)
    u, _, vt = np.linalg.svd(cov)
    v = np.swapaxes(vt, -1, -2)
    rot = u @ vt
    for b in range(src.shape[0]):
        if np.linalg.det(rot[b]) < 0.0:
            u_b = u[b].copy()
            u_b[:, 2] *= -1.0
            rot[b] = u_b @ v[b].T
    aligned = np.einsum("bni,bji->bnj", src_c, rot) + dst_c_mean
    trans = (dst_c_mean - np.einsum("bni,bji->bnj", src_c_mean, rot)).squeeze(1)
    return aligned, rot, trans


def test_weighted_rigid_align_so3_reflection_and_degenerate() -> None:
    rng = np.random.default_rng(101)
    batch, num_atoms = 2, 10
    src = rng.normal(size=(batch, num_atoms, 3)).astype(np.float64)
    weights = rng.uniform(0.2, 3.0, size=(batch, num_atoms)).astype(np.float64)
    mask = np.ones((batch, num_atoms), dtype=bool)
    mask[:, 7:] = False
    src[:, 7:, :] = 1e4

    dst = np.empty_like(src)
    gt_rot = np.empty((batch, 3, 3), dtype=np.float64)
    gt_trans = rng.normal(scale=4.0, size=(batch, 3)).astype(np.float64)
    for b in range(batch):
        gt_rot[b] = _random_so3(rng)
        dst[b] = src[b] @ gt_rot[b].T + gt_trans[b]
    dst[:, 7:, :] = -2e4

    aligned, rot, trans = weighted_rigid_align(
        mx.array(src, dtype=mx.float32),
        mx.array(dst, dtype=mx.float32),
        mx.array(weights, dtype=mx.float32),
        mx.array(mask, dtype=mx.bool_),
    )
    rot_np = np.asarray(rot, dtype=np.float64)
    aligned_np = np.asarray(aligned, dtype=np.float64)
    trans_np = np.asarray(trans, dtype=np.float64)
    for b in range(batch):
        assert np.linalg.norm(rot_np[b].T @ rot_np[b] - np.eye(3)) < 1e-6
        assert abs(np.linalg.det(rot_np[b]) - 1.0) < 1e-5
    assert np.max(np.abs(rot_np - gt_rot)) < 1e-4
    assert np.max(np.abs(trans_np - gt_trans)) < 1e-4
    assert np.max(np.abs(aligned_np[:, :7, :] - dst[:, :7, :])) < 1e-4

    # Reflection target must still yield a proper SO(3) rotation matching NumPy Kabsch.
    reflect = np.diag([1.0, 1.0, -1.0]) @ _random_so3(rng)
    assert np.linalg.det(reflect) < 0.0
    dst_ref = src @ reflect.T + np.array([2.0, -1.0, 0.5])
    ref_aligned_np, ref_rot_np, _ = _np_kabsch(src, dst_ref, weights, mask)
    aligned_r, rot_r, _ = weighted_rigid_align(
        mx.array(src, dtype=mx.float32),
        mx.array(dst_ref, dtype=mx.float32),
        mx.array(weights, dtype=mx.float32),
        mx.array(mask, dtype=mx.bool_),
    )
    rot_r_np = np.asarray(rot_r, dtype=np.float64)
    aligned_r_np = np.asarray(aligned_r, dtype=np.float64)
    for b in range(batch):
        assert np.linalg.det(rot_r_np[b]) > 0.0
        assert abs(np.linalg.det(rot_r_np[b]) - 1.0) < 1e-5
        assert np.linalg.norm(rot_r_np[b].T @ rot_r_np[b] - np.eye(3)) < 1e-6
    assert np.max(np.abs(rot_r_np - ref_rot_np)) < 1e-4
    assert np.max(np.abs(aligned_r_np[:, :7, :] - ref_aligned_np[:, :7, :])) < 1e-4

    # Degenerate zero-mask and zero-variance cases remain finite.
    zero_mask = np.zeros((1, 4), dtype=bool)
    a0, r0, t0 = weighted_rigid_align(
        mx.zeros((1, 4, 3)), mx.ones((1, 4, 3)), mx.ones((1, 4)), mx.array(zero_mask)
    )
    assert np.all(np.isfinite(np.asarray(a0)))
    assert np.all(np.isfinite(np.asarray(r0)))
    assert np.all(np.isfinite(np.asarray(t0)))

    const_pts = mx.broadcast_to(mx.array([[[1.0, 2.0, 3.0]]]), (1, 5, 3))
    a1, r1, t1 = weighted_rigid_align(
        const_pts, const_pts + 4.0, mx.ones((1, 5)), mx.ones((1, 5), dtype=mx.bool_)
    )
    assert np.all(np.isfinite(np.asarray(a1)))
    assert np.all(np.isfinite(np.asarray(r1)))
    assert np.all(np.isfinite(np.asarray(t1)))


def test_random_augmentation_and_masked_centering() -> None:
    rng = np.random.default_rng(202)
    quat = rng.normal(size=(4, 4)).astype(np.float32)
    quat[0] = 0.0  # zero-quaternion identity fallback
    trans = rng.normal(size=(4, 3)).astype(np.float32)
    rot, scaled_trans = compute_random_augmentation_from_noise(
        mx.array(quat), mx.array(trans), s_trans=2.5
    )
    rot_np = np.asarray(rot, dtype=np.float64)
    trans_np = np.asarray(scaled_trans, dtype=np.float64)
    assert np.allclose(rot_np[0], np.eye(3), atol=1e-6)
    assert np.allclose(trans_np[:, 0, :], trans * 2.5, atol=1e-5)
    for b in range(4):
        assert np.linalg.norm(rot_np[b].T @ rot_np[b] - np.eye(3)) < 1e-6
        assert abs(np.linalg.det(rot_np[b]) - 1.0) < 1e-5

    coords = rng.normal(size=(4, 8, 3)).astype(np.float32)
    mask = np.ones((4, 8), dtype=bool)
    mask[:, 5:] = False
    coords_junk = coords.copy()
    coords_junk[:, 5:, :] = 1e5
    out1 = np.asarray(augment_coordinates(mx.array(coords), rot, scaled_trans, mx.array(mask)))
    out2 = np.asarray(
        augment_coordinates(mx.array(coords_junk), rot, scaled_trans, mx.array(mask))
    )
    assert np.allclose(out1[:, :5, :], out2[:, :5, :], atol=1e-4)
    valid_centroids = np.mean(out1[:, :5, :], axis=1)
    assert np.allclose(valid_centroids, trans_np[:, 0, :], atol=1e-5)


def _make_tiny_features(
    *,
    num_atoms_padded: int = 8,
    pad_junk: bool = False,
    seed: int = 31,
) -> BioEmu2Features:
    rng = np.random.default_rng(seed)
    num_tokens = 4
    num_atoms = 6
    num_seqs = 2

    template_coords = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    template_coords[0, :num_atoms] = rng.normal(0.0, 1.5, size=(num_atoms, 3)).astype(np.float32)
    charge = np.zeros((1, num_atoms_padded), dtype=np.float32)
    charge[0, :num_atoms] = np.array([0.1, -0.2, 0.3, -0.4, 0.2, 0.0], dtype=np.float32)
    element = np.zeros((1, num_atoms_padded), dtype=np.int32)
    element[0, :num_atoms] = np.array([7, 6, 6, 8, 6, 7], dtype=np.int32)
    name_encoding = np.zeros((1, num_atoms_padded, 4), dtype=np.int32)
    for idx, atom_name in enumerate(("N", "CA", "C", "O", "CB", "CG")):
        name_encoding[0, idx] = np.asarray(encode_atom_name(atom_name, max_pad=4), dtype=np.int32)
    ref_space_uid = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    token_idx_at_atom = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    atom_map = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
    ref_space_uid[0, :num_atoms] = atom_map
    token_idx_at_atom[0, :num_atoms] = atom_map

    atom_pad_mask = np.zeros((1, num_atoms_padded), dtype=bool)
    atom_pad_mask[0, :num_atoms] = True
    atom_mask = atom_pad_mask.copy()

    coords_cond = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    coords_cond[0, :num_atoms] = rng.normal(0.0, 0.7, size=(num_atoms, 3)).astype(np.float32)

    if pad_junk and num_atoms_padded > num_atoms:
        template_coords[0, num_atoms:] = 123.0
        charge[0, num_atoms:] = -77.0
        element[0, num_atoms:] = 15
        name_encoding[0, num_atoms:] = 23
        ref_space_uid[0, num_atoms:] = 2
        token_idx_at_atom[0, num_atoms:] = 1
        coords_cond[0, num_atoms:] = -88.0

    token_pad_mask = np.array([[True, True, True, False]], dtype=bool)
    token_center_atom_index = np.array([[0, 2, 5, 0]], dtype=np.int32)
    res_type = np.array([[9, 20, 5, 0]], dtype=np.int32)
    residue_index = np.array([[0, 1, 0, 3]], dtype=np.int32)
    asym_id = np.array([[0, 0, 1, 1]], dtype=np.int32)
    entity_id = np.array([[0, 0, 1, 1]], dtype=np.int32)
    sym_id = np.array([[0, 0, 1, 0]], dtype=np.int32)
    pocket_feature = np.array([[0, 1, 2, 0]], dtype=np.int32)
    method_feature = np.array([[7, 4, 2, 0]], dtype=np.int32)

    token_bonds = np.zeros((1, num_tokens, num_tokens, 1), dtype=np.float32)
    token_bonds[0, 0, 1, 0] = 1.0
    token_bonds[0, 1, 0, 0] = 1.0
    contact_conditioning = np.zeros((1, num_tokens, num_tokens, 5), dtype=np.float32)
    contact_conditioning[..., 0] = 1.0
    contact_conditioning[0, 0, 1] = np.array([0.0, 0.0, 0.3, 0.5, 0.2], dtype=np.float32)
    contact_conditioning[0, 1, 0] = np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    contact_threshold = np.full((1, num_tokens, num_tokens), 8.0, dtype=np.float32)
    contact_threshold[0, 0, 1] = 12.5

    msa = np.zeros((1, num_seqs, num_tokens, 33), dtype=np.float32)
    msa[0, 0, 0, 9] = 1.0
    msa[0, 0, 1, 20] = 1.0
    msa[0, 0, 2, 5] = 1.0
    msa[0, 1, 0, 5] = 1.0
    msa[0, 1, 1, 8] = 1.0
    msa[0, 1, 2, 9] = 1.0
    msa_mask = np.array([[[True, True, True, False], [True, True, False, False]]], dtype=bool)
    msa_paired = np.array([[[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]]], dtype=np.float32)
    has_deletion = np.array([[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=np.float32)
    deletion_value = np.array([[[0.0, 0.4, 0.0, 0.0], [0.7, 0.0, 0.0, 0.0]]], dtype=np.float32)
    deletion_mean = np.array([[0.2, 0.5, 0.1, 0.0]], dtype=np.float32)
    profile = np.mean(msa, axis=1).astype(np.float32)

    return BioEmu2Features(
        sequence="GYD",
        residue_names=("GLY", "TYR", "ASP", "GLY"),
        atom_names=("N", "CA", "C", "O", "CB", "CG"),
        atom_elements=(7, 6, 6, 8, 6, 7),
        atom_residue_indices=(0, 0, 1, 1, 2, 2),
        num_tokens=num_tokens,
        num_atoms=num_atoms,
        num_atoms_padded=num_atoms_padded,
        template_coords=template_coords,
        charge=charge,
        element=element,
        name_encoding=name_encoding,
        ref_space_uid=ref_space_uid,
        atom_pad_mask=atom_pad_mask,
        atom_mask=atom_mask,
        token_idx_at_atom=token_idx_at_atom,
        token_pad_mask=token_pad_mask,
        token_center_atom_index=token_center_atom_index,
        res_type=res_type,
        residue_index=residue_index,
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        pocket_feature=pocket_feature,
        method_feature=method_feature,
        token_bonds=token_bonds,
        contact_conditioning=contact_conditioning,
        contact_threshold=contact_threshold,
        msa=msa,
        msa_mask=msa_mask,
        msa_paired=msa_paired,
        has_deletion=has_deletion,
        deletion_value=deletion_value,
        deletion_mean=deletion_mean,
        profile=profile,
        coords_cond=coords_cond,
        is_dynamics_conditioned=np.array([[True]], dtype=bool),
        dt=np.array([[0.5]], dtype=np.float32),
    )


def _np_linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    out = x @ w.T
    if b is not None:
        out = out + b
    return out


def _np_ln(
    x: np.ndarray, w: np.ndarray | None = None, b: np.ndarray | None = None
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    out = (x - mean) / np.sqrt(var + _LAYER_NORM_EPS)
    if w is not None:
        out = out * w
    if b is not None:
        out = out + b
    return out


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x * _np_sigmoid(x)


def _np_relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _np_ada_ln(x: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return _np_ln(x) * (1.0 + alpha) + beta


def _np_one_hot(indices: np.ndarray, num_classes: int) -> np.ndarray:
    classes = np.arange(num_classes, dtype=indices.dtype)
    return (indices[..., None] == classes).astype(np.float64)


def _np_swiglu(
    x: np.ndarray, w: dict[str, np.ndarray], prefix: str, *, use_norm: bool
) -> np.ndarray:
    h = _np_ln(x, w[f"{prefix}.norm.weight"], w[f"{prefix}.norm.bias"]) if use_norm else x
    gated = _np_silu(_np_linear(h, w[f"{prefix}.fc1.weight"])) * _np_linear(
        h, w[f"{prefix}.fc2.weight"]
    )
    return _np_linear(gated, w[f"{prefix}.fc3.weight"])


def _np_unfold(x: np.ndarray, w_q: int, w_k: int, pad_value: Any) -> np.ndarray:
    context = (w_k - w_q) // 2
    num_windows = x.shape[1] // w_q
    pad_width = [(0, 0)] * x.ndim
    pad_width[1] = (context, context)
    padded = np.pad(x, pad_width, mode="constant", constant_values=pad_value)
    idx = np.arange(num_windows)[:, None] * w_q + np.arange(w_k)[None, :]
    return np.take(padded, idx, axis=1)


def _np_rel_pos(
    asym_id: np.ndarray,
    entity_id: np.ndarray,
    residue_index: np.ndarray,
    sym_id: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    r_max: int,
    s_max: int,
) -> np.ndarray:
    t = residue_index.shape[1]
    tok_idx = np.arange(t, dtype=np.int32)[None, :]
    same_chain = asym_id[:, :, None] == asym_id[:, None, :]
    same_res = residue_index[:, :, None] == residue_index[:, None, :]
    same_ent = entity_id[:, :, None] == entity_id[:, None, :]
    d_res = np.where(
        same_chain,
        np.clip(residue_index[:, :, None] - residue_index[:, None, :] + r_max, 0, 2 * r_max),
        2 * r_max + 1,
    )
    d_tok = np.where(
        same_chain & same_res,
        np.clip(tok_idx[:, :, None] - tok_idx[:, None, :] + r_max, 0, 2 * r_max),
        2 * r_max + 1,
    )
    d_chain = np.where(
        same_ent,
        np.clip(sym_id[:, :, None] - sym_id[:, None, :] + s_max, 0, 2 * s_max),
        2 * s_max + 1,
    )
    return (
        w[f"{prefix}.embed_rel_pos.weight"][d_res]
        + w[f"{prefix}.embed_rel_token.weight"][d_tok]
        + _np_linear(
            same_ent[..., None].astype(np.float64), w[f"{prefix}.embed_same_entity.weight"]
        )
        + w[f"{prefix}.embed_rel_chain.weight"][d_chain]
    )


def _np_trimul(
    x: np.ndarray, pair_mask: np.ndarray, w: dict[str, np.ndarray], prefix: str, *, outgoing: bool
) -> np.ndarray:
    xn = _np_ln(x, w[f"{prefix}.norm_in.weight"], w[f"{prefix}.norm_in.bias"])
    proj = _np_linear(xn, w[f"{prefix}.p_in.weight"]) * _np_sigmoid(
        _np_linear(xn, w[f"{prefix}.g_in.weight"])
    )
    proj = np.where(pair_mask[..., None], proj, 0.0)
    a, b = np.split(proj, 2, axis=-1)
    out = (
        np.einsum("bikd,bjkd->bijd", a, b)
        if outgoing
        else np.einsum("bkid,bkjd->bijd", a, b)
    )
    out = _np_ln(out, w[f"{prefix}.norm_out.weight"], w[f"{prefix}.norm_out.bias"])
    return _np_linear(out, w[f"{prefix}.p_out.weight"]) * _np_sigmoid(
        _np_linear(xn, w[f"{prefix}.g_out.weight"])
    )


def _np_pwa(
    m: np.ndarray, z: np.ndarray, pair_mask: np.ndarray, w: dict[str, np.ndarray], prefix: str
) -> np.ndarray:
    batch, num_seqs, num_tokens, _ = m.shape
    proj_z = w[f"{prefix}.proj_z.weight"]
    proj_m = w[f"{prefix}.proj_m.weight"]
    heads = proj_z.shape[0]
    hdim = proj_m.shape[0] // heads
    mn = _np_ln(m, w[f"{prefix}.norm_m.weight"], w[f"{prefix}.norm_m.bias"])
    zn = _np_ln(z, w[f"{prefix}.norm_z.weight"], w[f"{prefix}.norm_z.bias"])
    v = _np_linear(mn, proj_m).reshape(batch, num_seqs, num_tokens, heads, hdim)
    v = v.transpose(0, 3, 1, 2, 4)
    bias = _np_linear(zn, proj_z).transpose(0, 3, 1, 2)
    bias = np.where(pair_mask[:, None, :, :], bias, _ATTENTION_MASK_VALUE)
    attn = _np_softmax(bias, axis=-1)
    out = np.matmul(attn[:, :, None, :, :], v)
    out = out.transpose(0, 2, 3, 1, 4).reshape(batch, num_seqs, num_tokens, heads * hdim)
    gate = _np_sigmoid(_np_linear(mn, w[f"{prefix}.proj_g.weight"]))
    return _np_linear(gate * out, w[f"{prefix}.proj_o.weight"])


def _np_opm(
    m: np.ndarray, msa_mask: np.ndarray, w: dict[str, np.ndarray], prefix: str
) -> np.ndarray:
    batch, _, num_tokens, _ = m.shape
    mn = _np_ln(m, w[f"{prefix}.norm.weight"], w[f"{prefix}.norm.bias"])
    ab = np.where(msa_mask[..., None], _np_linear(mn, w[f"{prefix}.proj_ab.weight"]), 0.0)
    a, b = np.split(ab, 2, axis=-1)
    denom = np.maximum(np.sum(np.any(msa_mask, axis=-1).astype(np.float64), axis=1), 1.0)
    outer = np.einsum("bsic,bsjd->bijcd", a, b).reshape(batch, num_tokens, num_tokens, -1)
    outer = outer / denom[:, None, None, None]
    return _np_linear(outer, w[f"{prefix}.proj_o.weight"], w[f"{prefix}.proj_o.bias"])


def _np_broadcast_tok_to_atom(
    x: np.ndarray, tok_idx: np.ndarray, is_pad_atom: np.ndarray
) -> np.ndarray:
    safe = np.where(is_pad_atom, 0, tok_idx)
    b_idx = np.arange(x.shape[0])[:, None]
    return np.where(is_pad_atom[..., None], 0.0, x[b_idx, safe])


def _np_broadcast_pair_to_window(
    z: np.ndarray, tok_idx: np.ndarray, is_pad_atom: np.ndarray, w_q: int, w_k: int
) -> np.ndarray:
    batch, n_atoms = tok_idx.shape
    n_win = n_atoms // w_q
    valid = ~is_pad_atom
    safe = np.where(is_pad_atom, 0, tok_idx)
    q_tok = safe.reshape(batch, n_win, w_q)
    q_val = valid.reshape(batch, n_win, w_q)
    k_tok = _np_unfold(safe, w_q, w_k, 0)
    k_val = _np_unfold(valid, w_q, w_k, False)
    b_idx = np.arange(batch)[:, None, None, None]
    gathered = z[b_idx, q_tok[:, :, :, None], k_tok[:, :, None, :]]
    pair_val = q_val[:, :, :, None] & k_val[:, :, None, :]
    return np.where(pair_val[..., None], gathered, 0.0)


def _np_scatter_mean(
    x: np.ndarray, tok_idx: np.ndarray, is_pad_atom: np.ndarray, num_tokens: int
) -> np.ndarray:
    batch, _, dim = x.shape
    sums = np.zeros((batch, num_tokens, dim), dtype=np.float64)
    counts = np.zeros((batch, num_tokens), dtype=np.float64)
    for b in range(batch):
        for a in range(x.shape[1]):
            if not is_pad_atom[b, a]:
                t = int(tok_idx[b, a])
                sums[b, t] += x[b, a]
                counts[b, t] += 1.0
    return sums / (counts[:, :, None] + _SCATTER_MEAN_EPS)


def _np_gather_center(
    x: np.ndarray, center_idx: np.ndarray, tok_mask: np.ndarray
) -> np.ndarray:
    safe = np.where(tok_mask, center_idx, 0)
    b_idx = np.arange(x.shape[0])[:, None]
    return np.where(tok_mask[..., None], x[b_idx, safe], 0.0)


def _np_attn_full(
    x: np.ndarray,
    z: np.ndarray,
    tok_mask: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
) -> np.ndarray:
    batch, num_tokens, dim = x.shape
    proj_z = w[f"{prefix}.proj_z.weight"]
    heads = proj_z.shape[0]
    hdim = dim // heads
    q, k, v = np.split(_np_linear(x, w[f"{prefix}.proj_qkv.weight"]), 3, axis=-1)
    q = (q + w[f"{prefix}.proj_q_bias"]).reshape(batch, num_tokens, heads, hdim).transpose(
        0, 2, 1, 3
    )
    k = k.reshape(batch, num_tokens, heads, hdim).transpose(0, 2, 1, 3)
    v = v.reshape(batch, num_tokens, heads, hdim).transpose(0, 2, 1, 3)
    zn = _np_ln(z, w[f"{prefix}.norm_z.weight"])
    bias = _np_linear(zn, proj_z).transpose(0, 3, 1, 2)
    logits = np.matmul(q / np.sqrt(hdim), np.swapaxes(k, -1, -2)) + bias
    logits = np.where(tok_mask[:, None, None, :], logits, _ATTENTION_MASK_VALUE)
    attn = _np_softmax(logits, axis=-1)
    out = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(batch, num_tokens, dim)
    gate = _np_sigmoid(_np_linear(x, w[f"{prefix}.proj_g.weight"]))
    return _np_linear(gate * out, w[f"{prefix}.proj_o.weight"])


def _np_attn_windowed(
    x: np.ndarray,
    p: np.ndarray,
    atom_pad_mask: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    w_q: int,
    w_k: int,
) -> np.ndarray:
    batch, num_atoms, dim = x.shape
    n_win = num_atoms // w_q
    proj_z = w[f"{prefix}.proj_z.weight"]
    heads = proj_z.shape[0]
    hdim = dim // heads
    q, k, v = np.split(_np_linear(x, w[f"{prefix}.proj_qkv.weight"]), 3, axis=-1)
    q = (q + w[f"{prefix}.proj_q_bias"]).reshape(batch, n_win, w_q, heads, hdim).transpose(
        0, 1, 3, 2, 4
    )
    k_win = _np_unfold(k, w_q, w_k, 0.0).reshape(batch, n_win, w_k, heads, hdim).transpose(
        0, 1, 3, 2, 4
    )
    v_win = _np_unfold(v, w_q, w_k, 0.0).reshape(batch, n_win, w_k, heads, hdim).transpose(
        0, 1, 3, 2, 4
    )
    pn = _np_ln(p, w[f"{prefix}.norm_z.weight"])
    bias = _np_linear(pn, proj_z).transpose(0, 1, 4, 2, 3)
    mask_win = _np_unfold(atom_pad_mask, w_q, w_k, False)
    logits = np.matmul(q / np.sqrt(hdim), np.swapaxes(k_win, -1, -2)) + bias
    logits = np.where(mask_win[:, :, None, None, :], logits, _ATTENTION_MASK_VALUE)
    attn = _np_softmax(logits, axis=-1)
    out = np.matmul(attn, v_win).transpose(0, 1, 3, 2, 4).reshape(batch, num_atoms, dim)
    gate = _np_sigmoid(_np_linear(x, w[f"{prefix}.proj_g.weight"]))
    return _np_linear(gate * out, w[f"{prefix}.proj_o.weight"])


def _np_cond_block(
    x: np.ndarray,
    pair: np.ndarray,
    cond: np.ndarray,
    mask: np.ndarray,
    w: dict[str, np.ndarray],
    prefix: str,
    *,
    windowed: bool,
    w_q: int = 0,
    w_k: int = 0,
) -> np.ndarray:
    cn = _np_ln(cond, w[f"{prefix}.cond.0.weight"], w[f"{prefix}.cond.0.bias"])
    cp = _np_linear(_np_silu(cn), w[f"{prefix}.cond.2.weight"], w[f"{prefix}.cond.2.bias"])
    aa, ab, ag, ma, mb, mg = np.split(cp, 6, axis=-1)
    h = _np_ada_ln(x, aa, ab)
    if windowed:
        ao = _np_attn_windowed(
            h, pair, mask, w, f"{prefix}.attention.attention_layer.pair_bias_attn", w_q, w_k
        )
    else:
        ao = _np_attn_full(h, pair, mask, w, f"{prefix}.attention.pair_bias_attn")
    x = x + ag * ao
    return x + mg * _np_swiglu(_np_ada_ln(x, ma, mb), w, f"{prefix}.transition", use_norm=False)


def _np_atom_enc_static(
    feats: BioEmu2Features,
    w: dict[str, np.ndarray],
    prefix: str,
    cfg: BioEmu2Config,
    *,
    structure_prediction: bool,
    s_trunk: np.ndarray | None = None,
    z_trunk: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tc = feats.template_coords.astype(np.float64)
    ch = feats.charge.astype(np.float64)
    el = np.maximum(feats.element, 0)
    ne = feats.name_encoding
    uid = feats.ref_space_uid
    apm = feats.atom_pad_mask
    tia = feats.token_idx_at_atom
    is_pad = ~apm
    batch, n_atoms, _ = tc.shape
    w_q, w_k = cfg.atoms_per_window_queries, cfg.atoms_per_window_keys
    n_win = n_atoms // w_q

    c = _np_linear(
        np.concatenate([tc, ch[..., None]], axis=-1),
        w[f"{prefix}.proj_atom_continuous.weight"],
    )
    c = c + w[f"{prefix}.embed_element.weight"][el]
    for ci in range(4):
        c = c + w[f"{prefix}.embed_atom_name_chars.{ci}.weight"][np.maximum(ne[:, :, ci], 0)]
    c = np.where(is_pad[..., None], 0.0, c)

    keys = _np_unfold(tc, w_q, w_k, 0.0).reshape(batch, n_win, 1, w_k, 3)
    queries = tc.reshape(batch, n_win, w_q, 1, 3)
    disp = keys - queries
    inv_dist = 1.0 / (1.0 + np.sum(disp * disp, axis=-1, keepdims=True))
    uid_keys = _np_unfold(np.where(apm, uid, -1), w_q, w_k, -1).reshape(batch, n_win, 1, w_k)
    same_ref = (
        apm.reshape(batch, n_win, w_q, 1) & (uid.reshape(batch, n_win, w_q, 1) == uid_keys)
    )[..., None].astype(np.float64)
    p = (
        _np_linear(disp, w[f"{prefix}.embed_atompair_ref_pos.weight"])
        + _np_linear(inv_dist, w[f"{prefix}.embed_atompair_ref_dist.weight"])
        + _np_linear(same_ref, w[f"{prefix}.embed_atompair_mask.weight"])
    )
    p = np.where(same_ref > 0.5, p, 0.0)
    q = c.copy()

    if structure_prediction:
        assert s_trunk is not None and z_trunk is not None
        sc = _np_linear(
            _np_ln(
                s_trunk,
                w[f"{prefix}.s_to_c_trans.0.weight"],
                w[f"{prefix}.s_to_c_trans.0.bias"],
            ),
            w[f"{prefix}.s_to_c_trans.1.weight"],
        )
        c = c + _np_broadcast_tok_to_atom(sc, tia, is_pad)
        zp = _np_linear(
            _np_ln(
                z_trunk,
                w[f"{prefix}.z_to_p_trans.0.weight"],
                w[f"{prefix}.z_to_p_trans.0.bias"],
            ),
            w[f"{prefix}.z_to_p_trans.1.weight"],
        )
        p = p + _np_broadcast_pair_to_window(zp, tia, is_pad, w_q, w_k)

    c_q = c.reshape(batch, n_win, w_q, 1, cfg.atom_s)
    c_k = _np_unfold(c, w_q, w_k, 0.0).reshape(batch, n_win, 1, w_k, cfg.atom_s)
    p = p + _np_linear(_np_relu(c_q), w[f"{prefix}.c_to_p_trans_q.1.weight"])
    p = p + _np_linear(_np_relu(c_k), w[f"{prefix}.c_to_p_trans_k.1.weight"])
    h = _np_linear(_np_relu(p), w[f"{prefix}.p_mlp.1.weight"])
    h = _np_linear(_np_relu(h), w[f"{prefix}.p_mlp.3.weight"])
    p = p + _np_linear(_np_relu(h), w[f"{prefix}.p_mlp.5.weight"])
    return c, q, p


def _numpy_fp64_oracle(
    feats: BioEmu2Features,
    weights_f32: dict[str, np.ndarray],
    cfg: BioEmu2Config,
    coords_np: np.ndarray,
    sigmas_np: np.ndarray,
    *,
    num_steps_recycle: int = 1,
) -> dict[str, np.ndarray]:
    w = {k: v.astype(np.float64) for k, v in weights_f32.items()}
    apm = feats.atom_pad_mask
    is_pad = ~apm
    tpm = feats.token_pad_mask
    pair_mask = tpm[:, :, None] & tpm[:, None, :]
    tia = feats.token_idx_at_atom
    num_tokens = tpm.shape[1]

    enc = "input_embedder.atom_attention_encoder"
    c_atom, q_atom, p_atom = _np_atom_enc_static(feats, w, enc, cfg, structure_prediction=False)
    for idx in range(cfg.atom_encoder_depth):
        q_atom = _np_cond_block(
            q_atom,
            p_atom,
            c_atom,
            apm,
            w,
            f"{enc}.atom_encoder_layers.{idx}.transformer_layer",
            windowed=True,
            w_q=cfg.atoms_per_window_queries,
            w_k=cfg.atoms_per_window_keys,
        )
    a_tok = _np_scatter_mean(
        _np_relu(_np_linear(q_atom, w[f"{enc}.atom_to_token_trans.0.weight"])),
        tia,
        is_pad,
        num_tokens,
    )
    s_inputs = np.concatenate(
        [
            a_tok,
            _np_one_hot(feats.res_type, cfg.num_token_types),
            feats.profile.astype(np.float64),
            feats.deletion_mean.astype(np.float64)[..., None],
            _np_one_hot(feats.pocket_feature, cfg.num_pocket_classes),
        ],
        axis=-1,
    )

    seq = "sequence_embedder"
    s_init = _np_linear(s_inputs, w[f"{seq}.s_init.weight"])
    z_init = (
        _np_linear(s_inputs, w[f"{seq}.z_init_1.weight"])[:, :, None, :]
        + _np_linear(s_inputs, w[f"{seq}.z_init_2.weight"])[:, None, :, :]
    )
    sm_idx = np.maximum(feats.method_feature, 0)
    s_init = s_init + np.where(
        tpm[..., None], w[f"{seq}.method_conditioning.embedding.weight"][sm_idx], 0.0
    )
    pm = w[f"{seq}.method_conditioning.pair_embedding.weight"][sm_idx]
    z_init = z_init + np.where(pair_mask[..., None], pm[:, :, None, :] + pm[:, None, :, :], 0.0)
    z_init = z_init + _np_rel_pos(
        feats.asym_id, feats.entity_id, feats.residue_index, feats.sym_id,
        w, f"{seq}.rel_pos", cfg.r_max, cfg.s_max,
    )
    z_init = z_init + _np_linear(
        feats.token_bonds.astype(np.float64), w[f"{seq}.token_bonds.weight"]
    )

    cc = feats.contact_conditioning.astype(np.float64)
    norm_thr = (feats.contact_threshold.astype(np.float64) - _CONTACT_CUTOFF_MIN) / (
        _CONTACT_CUTOFF_MAX - _CONTACT_CUTOFF_MIN
    )
    cc_four = np.cos(
        2.0
        * np.pi
        * (
            norm_thr[..., None] * w[f"{seq}.contact_conditioning.fourier_embedding.proj.weight"].T
            + w[f"{seq}.contact_conditioning.fourier_embedding.proj.bias"]
        )
    )
    cc_enc = _np_linear(
        np.concatenate([cc[..., 2:], norm_thr[..., None], cc_four], axis=-1),
        w[f"{seq}.contact_conditioning.encoder.weight"],
        w[f"{seq}.contact_conditioning.encoder.bias"],
    )
    unspec, unsel = cc[..., 0:1], cc[..., 1:2]
    cc_out = (
        cc_enc * (1.0 - (unspec + unsel))
        + w[f"{seq}.contact_conditioning.encoding_unspecified"] * unspec
        + w[f"{seq}.contact_conditioning.encoding_unselected"] * unsel
    )
    z_init = z_init + np.where(pair_mask[..., None], cc_out, 0.0)

    msa_raw = np.concatenate(
        [
            feats.msa.astype(np.float64),
            feats.has_deletion.astype(np.float64)[..., None],
            feats.deletion_value.astype(np.float64)[..., None],
            feats.msa_paired.astype(np.float64)[..., None],
        ],
        axis=-1,
    )
    m_base = _np_linear(msa_raw, w[f"{seq}.msa_module.msa_proj.weight"]) + _np_linear(
        s_inputs, w[f"{seq}.msa_module.s_proj.weight"]
    )[:, None, :, :]

    s = np.zeros_like(s_init)
    z = np.zeros_like(z_init)
    for _ in range(num_steps_recycle + 1):
        s = s_init + _np_linear(
            _np_ln(s, w[f"{seq}.s_norm.weight"], w[f"{seq}.s_norm.bias"]),
            w[f"{seq}.s_recycle.weight"],
        )
        z = z_init + _np_linear(
            _np_ln(z, w[f"{seq}.z_norm.weight"], w[f"{seq}.z_norm.bias"]),
            w[f"{seq}.z_recycle.weight"],
        )
        m = m_base.copy()
        for idx in range(cfg.msa_blocks):
            lp = f"{seq}.msa_module.layers.{idx}"
            m = m + _np_pwa(m, z, pair_mask, w, f"{lp}.pair_weighted_averaging")
            m = m + _np_swiglu(m, w, f"{lp}.msa_transition", use_norm=True)
            z = z + _np_opm(m, feats.msa_mask, w, f"{lp}.outer_product_mean")
            z = z + _np_trimul(z, pair_mask, w, f"{lp}.tri_mul_out", outgoing=True)
            z = z + _np_trimul(z, pair_mask, w, f"{lp}.tri_mul_in", outgoing=False)
            z = z + _np_swiglu(z, w, f"{lp}.z_transition", use_norm=True)
        for idx in range(cfg.pairmixer_blocks):
            lp = f"{seq}.pairmixer_module.layers.{idx}"
            z = z + _np_trimul(z, pair_mask, w, f"{lp}.tri_mul_out", outgoing=True)
            z = z + _np_trimul(z, pair_mask, w, f"{lp}.tri_mul_in", outgoing=False)
            z = z + _np_swiglu(z, w, f"{lp}.transition_z", use_norm=True)

    rel_pos = _np_rel_pos(
        feats.asym_id, feats.entity_id, feats.residue_index, feats.sym_id,
        w, "rel_pos", cfg.r_max, cfg.s_max,
    )
    distogram = _np_linear(
        z + np.swapaxes(z, 1, 2),
        w["distogram_module.distogram.weight"],
        w["distogram_module.distogram.bias"],
    )

    pc = "structure_module.pairwise_conditioner"
    z_cond = _np_linear(
        _np_ln(
            np.concatenate([z, rel_pos], axis=-1),
            w[f"{pc}.dim_pairwise_init_proj.0.weight"],
            w[f"{pc}.dim_pairwise_init_proj.0.bias"],
        ),
        w[f"{pc}.dim_pairwise_init_proj.1.weight"],
    )
    for idx in range(cfg.conditioning_transition_layers):
        z_cond = z_cond + _np_swiglu(z_cond, w, f"{pc}.transitions.{idx}", use_norm=True)

    afe = "structure_module.atom_feature_embedder"
    c_st, q_init, p_st = _np_atom_enc_static(
        feats, w, afe, cfg, structure_prediction=True, s_trunk=s, z_trunk=z
    )

    sd = float(cfg.sigma_data)
    sig = sigmas_np.astype(np.float64)
    c_in = (1.0 / np.sqrt(sig * sig + sd * sd))[:, None, None]
    c_out = (sig * sd / np.sqrt(sd * sd + sig * sig))[:, None, None]
    c_skip = (sd * sd / (sig * sig + sd * sd))[:, None, None]
    times = np.log(sig / sd) * 0.25

    coords_f = coords_np.astype(np.float64)
    r_noisy = np.where(feats.atom_mask[..., None], c_in * coords_f, 0.0)

    sc = "structure_module.single_conditioner"
    c = _np_linear(
        _np_ln(
            np.concatenate([s, s_inputs], axis=-1),
            w[f"{sc}.norm_single.weight"],
            w[f"{sc}.norm_single.bias"],
        ),
        w[f"{sc}.single_embed.weight"],
        w[f"{sc}.single_embed.bias"],
    )
    fe = np.cos(
        2.0
        * np.pi
        * (
            times[..., None] * w[f"{sc}.fourier_embed.proj.weight"].T
            + w[f"{sc}.fourier_embed.proj.bias"]
        )
    )
    c = c + _np_linear(
        _np_ln(fe, w[f"{sc}.norm_fourier.weight"], w[f"{sc}.norm_fourier.bias"]),
        w[f"{sc}.fourier_to_single.weight"],
    )[:, None, :]
    dt_f = feats.dt.astype(np.float64).reshape(1, 1)
    scaled_dt = dt_f / w[f"{sc}.dt_embed.taus"][None, :]
    env = np.exp(-scaled_dt)
    phase = 2.0 * np.pi * w[f"{sc}.dt_embed.quality_factors"][None, :, None] * scaled_dt[:, None, :]
    sin_f = (env[:, None, :] * np.sin(phase)).transpose(0, 2, 1).reshape(1, -1)
    cos_f = (env[:, None, :] * np.cos(phase)).transpose(0, 2, 1).reshape(1, -1)
    dt_emb = np.concatenate([env, sin_f, cos_f], axis=-1)
    dt_proj = np.where(
        feats.is_dynamics_conditioned,
        _np_linear(dt_emb, w[f"{sc}.dt_embed_to_single.weight"]),
        0.0,
    )
    c = c + dt_proj[:, None, :]
    for idx in range(cfg.conditioning_transition_layers):
        c = c + _np_swiglu(c, w, f"{sc}.transitions.{idx}", use_norm=True)

    q = q_init + _np_linear(r_noisy, w[f"{afe}.r_to_q_trans.weight"])
    gate = np.sum(
        np.exp(-dt_f / w[f"{afe}.dt_gate_embed.taus"][None, :])
        * np.logaddexp(w[f"{afe}.dt_gate_log_w"], 0.0)[None, :],
        axis=-1,
        keepdims=True,
    )
    cond_contrib = (
        _np_linear(feats.coords_cond.astype(np.float64), w[f"{afe}.cond_to_q_trans.weight"])
        * gate[..., None]
    )
    q = q + np.where(feats.is_dynamics_conditioned[..., None], cond_contrib, 0.0)

    a = _np_linear(
        _np_ln(
            s,
            w["structure_module.s_trunk_to_a.0.weight"],
            w["structure_module.s_trunk_to_a.0.bias"],
        ),
        w["structure_module.s_trunk_to_a.1.weight"],
    )
    a = a + _np_linear(
        _np_gather_center(r_noisy, feats.token_center_atom_index, tpm),
        w["structure_module.r_token_to_a.weight"],
    )

    c_to_q = _np_broadcast_tok_to_atom(c, tia, is_pad)
    mix_dim = cfg.a_s + cfg.atom_s
    for idx in range(cfg.diffusion_transformer_depth):
        lp = f"structure_module.layers.{idx}"
        q = _np_cond_block(
            q, p_st, c_to_q, apm, w, f"{lp}.atom_block.transformer_layer",
            windowed=True, w_q=cfg.atoms_per_window_queries, w_k=cfg.atoms_per_window_keys,
        )
        a = _np_cond_block(a, z_cond, c, tpm, w, f"{lp}.token_block", windowed=False)
        cp = f"{lp}.coupling"
        qc_ln = _np_ln(
            c_to_q, w[f"{cp}.q_coupling_cond.0.weight"], w[f"{cp}.q_coupling_cond.0.bias"]
        )
        qc = _np_linear(
            _np_silu(qc_ln),
            w[f"{cp}.q_coupling_cond.2.weight"],
            w[f"{cp}.q_coupling_cond.2.bias"],
        )
        aq, bq, gq = np.split(qc, [mix_dim, 2 * mix_dim], axis=-1)
        sc_p = _np_linear(
            _np_silu(
                _np_ln(c, w[f"{cp}.s_coupling_cond.0.weight"], w[f"{cp}.s_coupling_cond.0.bias"])
            ),
            w[f"{cp}.s_coupling_cond.2.weight"],
            w[f"{cp}.s_coupling_cond.2.bias"],
        )
        as_, bs_, gs_ = np.split(sc_p, [mix_dim, 2 * mix_dim], axis=-1)
        s_to_q_in = np.concatenate([_np_broadcast_tok_to_atom(a, tia, is_pad), q], axis=-1)
        dq = gq * _np_swiglu(
            _np_ada_ln(s_to_q_in, aq, bq),
            w,
            f"{cp}.s_to_q_mixer",
            use_norm=False,
        )
        q_center = _np_gather_center(q, feats.token_center_atom_index, tpm)
        q_to_s_in = np.concatenate([q_center, a], axis=-1)
        ds = gs_ * _np_swiglu(
            _np_ada_ln(q_to_s_in, as_, bs_),
            w,
            f"{cp}.q_to_s_mixer",
            use_norm=False,
        )
        q, a = q + dq, a + ds

    rp = "structure_module.readout"
    a_hid = _np_broadcast_tok_to_atom(_np_linear(a, w[f"{rp}.s_to_hidden.weight"]), tia, is_pad)
    hid = _np_ln(_np_linear(q, w[f"{rp}.q_to_hidden.weight"]) + a_hid, w[f"{rp}.to_out.0.weight"])
    raw_score = _np_linear(hid, w[f"{rp}.to_out.1.weight"])
    denoised = c_skip * coords_f + c_out * raw_score
    return {
        "s_inputs": s_inputs,
        "s_trunk": s,
        "z_trunk": z,
        "relative_position_encoding": rel_pos,
        "distogram": distogram,
        "z_cond": z_cond,
        "c_atom": c_st,
        "q_init": q_init,
        "p_atom": p_st,
        "raw_score": raw_score,
        "denoised_coords": denoised,
    }


def test_tiny_model_matches_numpy_fp64_oracle() -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=19)
    weights_mx = {k: mx.array(v, dtype=mx.float32) for k, v in weights_np.items()}
    feats = _make_tiny_features(num_atoms_padded=8)
    rng = np.random.default_rng(77)
    coords_np = rng.normal(0.0, 2.0, size=(1, 8, 3)).astype(np.float32)
    sigmas_np = np.array([12.5], dtype=np.float32)

    trunk = compute_trunk_embeddings(feats, weights_mx, cfg, num_steps_recycle=1)
    ctx = compute_static_context(feats, trunk, weights_mx, cfg)
    out = denoise_step(
        feats,
        trunk,
        ctx,
        mx.array(coords_np),
        mx.array(sigmas_np),
        weights_mx,
        cfg,
        multiplicity=1,
    )
    oracle = _numpy_fp64_oracle(feats, weights_np, cfg, coords_np, sigmas_np, num_steps_recycle=1)

    observed = {
        "s_inputs": np.asarray(trunk.s_inputs),
        "s_trunk": np.asarray(trunk.s_trunk),
        "z_trunk": np.asarray(trunk.z_trunk),
        "relative_position_encoding": np.asarray(trunk.relative_position_encoding),
        "distogram": np.asarray(trunk.distogram),
        "z_cond": np.asarray(ctx.z_cond),
        "c_atom": np.asarray(ctx.c_atom),
        "q_init": np.asarray(ctx.q_init),
        "p_atom": np.asarray(ctx.p_atom),
        "raw_score": np.asarray(out.raw_score),
        "denoised_coords": np.asarray(out.denoised_coords),
    }
    for key, ref in oracle.items():
        diff = float(np.max(np.abs(observed[key].astype(np.float64) - ref)))
        assert diff < 1e-4, f"{key} max_abs_diff={diff}"


def test_model_conditioning_and_masking_invariants() -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=23)
    weights_mx = {k: mx.array(v, dtype=mx.float32) for k, v in weights_np.items()}
    feats = _make_tiny_features(num_atoms_padded=8)

    # Pass-0 recycle bias sensitivity.
    trunk0 = compute_trunk_embeddings(feats, weights_mx, cfg, num_steps_recycle=0)
    w_s_bias = dict(weights_mx)
    w_s_bias["sequence_embedder.s_norm.bias"] = weights_mx["sequence_embedder.s_norm.bias"] + 1.0
    trunk_sb = compute_trunk_embeddings(feats, w_s_bias, cfg, num_steps_recycle=0)
    assert float(np.max(np.abs(np.asarray(trunk_sb.s_trunk) - np.asarray(trunk0.s_trunk)))) > 1e-3

    w_z_bias = dict(weights_mx)
    w_z_bias["sequence_embedder.z_norm.bias"] = weights_mx["sequence_embedder.z_norm.bias"] + 1.0
    trunk_zb = compute_trunk_embeddings(feats, w_z_bias, cfg, num_steps_recycle=0)
    assert float(np.max(np.abs(np.asarray(trunk_zb.z_trunk) - np.asarray(trunk0.z_trunk)))) > 1e-3

    # Non-zero token_bonds changes z_trunk but not top-level relative_position_encoding.
    feats_no_bonds = replace(feats, token_bonds=np.zeros_like(feats.token_bonds))
    trunk_nb = compute_trunk_embeddings(feats_no_bonds, weights_mx, cfg, num_steps_recycle=0)
    assert float(np.max(np.abs(np.asarray(trunk0.z_trunk) - np.asarray(trunk_nb.z_trunk)))) > 1e-3
    assert np.array_equal(
        np.asarray(trunk0.relative_position_encoding),
        np.asarray(trunk_nb.relative_position_encoding),
    )

    # atom_mask != atom_pad_mask zeros r_noisy on ~atom_mask.
    mask_diff = feats.atom_mask.copy()
    mask_diff[0, 1] = False
    feats_masked = replace(feats, atom_mask=mask_diff)
    ctx = compute_static_context(feats_masked, trunk0, weights_mx, cfg)
    sigmas = mx.array([10.0], dtype=mx.float32)
    coords_a = np.zeros((1, 8, 3), dtype=np.float32)
    coords_b = coords_a.copy()
    coords_b[0, 1, :] = 1e5
    out_a = denoise_step(feats_masked, trunk0, ctx, mx.array(coords_a), sigmas, weights_mx, cfg)
    out_b = denoise_step(feats_masked, trunk0, ctx, mx.array(coords_b), sigmas, weights_mx, cfg)
    assert np.allclose(np.asarray(out_a.raw_score), np.asarray(out_b.raw_score), atol=1e-5)
    sd2 = cfg.sigma_data * cfg.sigma_data
    c_skip = sd2 / (100.0 + sd2)
    c_out = (10.0 * cfg.sigma_data) / np.sqrt(sd2 + 100.0)
    expected_b = c_skip * coords_b + c_out * np.asarray(out_b.raw_score)
    assert np.allclose(np.asarray(out_b.denoised_coords), expected_b, atol=1e-3)

    # Unconditioned dynamics with dt=NaN matches dt=0.0 and stays finite.
    feats_dyn_zero = replace(
        feats,
        is_dynamics_conditioned=np.array([[False]], dtype=bool),
        dt=np.array([[0.0]], dtype=np.float32),
    )
    feats_dyn_nan = replace(
        feats,
        is_dynamics_conditioned=np.array([[False]], dtype=bool),
        dt=np.array([[np.nan]], dtype=np.float32),
    )
    out_zero = denoise_step(
        feats_dyn_zero, trunk0, ctx, mx.array(coords_a), sigmas, weights_mx, cfg
    )
    out_nan = denoise_step(
        feats_dyn_nan, trunk0, ctx, mx.array(coords_a), sigmas, weights_mx, cfg
    )
    assert np.all(np.isfinite(np.asarray(out_nan.raw_score)))
    assert np.all(np.isfinite(np.asarray(out_nan.denoised_coords)))
    assert np.allclose(np.asarray(out_nan.raw_score), np.asarray(out_zero.raw_score), atol=1e-6)
    assert np.allclose(
        np.asarray(out_nan.denoised_coords), np.asarray(out_zero.denoised_coords), atol=1e-6
    )


def test_tiny_model_padding_invariance() -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=29)
    weights_mx = {k: mx.array(v, dtype=mx.float32) for k, v in weights_np.items()}
    feats8 = _make_tiny_features(num_atoms_padded=8, pad_junk=True, seed=31)
    feats12 = _make_tiny_features(num_atoms_padded=12, pad_junk=True, seed=31)

    rng = np.random.default_rng(55)
    real_coords = rng.normal(0.0, 2.0, size=(1, 6, 3)).astype(np.float32)
    coords8 = np.full((1, 8, 3), 500.0, dtype=np.float32)
    coords12 = np.full((1, 12, 3), -500.0, dtype=np.float32)
    coords8[:, :6, :] = real_coords
    coords12[:, :6, :] = real_coords
    sigmas = mx.array([8.0], dtype=mx.float32)

    t8 = compute_trunk_embeddings(feats8, weights_mx, cfg, num_steps_recycle=1)
    c8 = compute_static_context(feats8, t8, weights_mx, cfg)
    o8 = denoise_step(feats8, t8, c8, mx.array(coords8), sigmas, weights_mx, cfg)

    t12 = compute_trunk_embeddings(feats12, weights_mx, cfg, num_steps_recycle=1)
    c12 = compute_static_context(feats12, t12, weights_mx, cfg)
    o12 = denoise_step(feats12, t12, c12, mx.array(coords12), sigmas, weights_mx, cfg)

    assert np.max(np.abs(np.asarray(t8.s_inputs) - np.asarray(t12.s_inputs))) < 1e-4
    assert np.max(np.abs(np.asarray(t8.s_trunk) - np.asarray(t12.s_trunk))) < 1e-4
    assert np.max(np.abs(np.asarray(t8.z_trunk) - np.asarray(t12.z_trunk))) < 1e-4
    assert np.max(np.abs(np.asarray(t8.distogram) - np.asarray(t12.distogram))) < 1e-4
    assert np.max(np.abs(np.asarray(c8.z_cond) - np.asarray(c12.z_cond))) < 1e-4
    assert np.max(np.abs(np.asarray(c8.c_atom[:, :6]) - np.asarray(c12.c_atom[:, :6]))) < 1e-4
    assert np.max(np.abs(np.asarray(c8.q_init[:, :6]) - np.asarray(c12.q_init[:, :6]))) < 1e-4
    assert np.max(np.abs(np.asarray(o8.raw_score[:, :6]) - np.asarray(o12.raw_score[:, :6]))) < 1e-4
    o8_den = np.asarray(o8.denoised_coords[:, :6])
    o12_den = np.asarray(o12.denoised_coords[:, :6])
    assert np.max(np.abs(o8_den - o12_den)) < 1e-4


def test_edm_sampler_determinism_injection_and_memory_release() -> None:
    cfg = _tiny_config()
    weights_np = _make_synthetic_weights_np(cfg, seed=41)
    weights_mx = {k: mx.array(v, dtype=mx.float32) for k, v in weights_np.items()}
    feats = _make_tiny_features(num_atoms_padded=8)
    trunk = compute_trunk_embeddings(feats, weights_mx, cfg, num_steps_recycle=0)
    ctx = compute_static_context(feats, trunk, weights_mx, cfg)

    run1 = run_edm_sampler(feats, trunk, ctx, weights_mx, cfg, num_samples=2, seed=123, num_steps=2)
    run2 = run_edm_sampler(feats, trunk, ctx, weights_mx, cfg, num_samples=2, seed=123, num_steps=2)
    assert run1.num_steps == 2
    assert len(run1.step_active_memory_bytes) == 2
    assert np.array_equal(np.asarray(run1.coords), np.asarray(run2.coords))

    rng = np.random.default_rng(321)
    injected = {
        "init_noise": rng.standard_normal((1, 8, 3), dtype=np.float32),
        "quat_gauss": rng.standard_normal((1, 1, 4), dtype=np.float32),
        "trans_gauss": rng.standard_normal((1, 1, 1, 3), dtype=np.float32),
        "eps_gauss": rng.standard_normal((1, 1, 8, 3), dtype=np.float32),
    }
    step_scale = 1.5
    noise_scale = 1.0
    gamma_0 = 0.8
    gamma_min = -1.0

    unaligned = run_edm_sampler(
        feats,
        trunk,
        ctx,
        weights_mx,
        cfg,
        num_samples=1,
        num_steps=1,
        step_scale=step_scale,
        noise_scale=noise_scale,
        gamma_0=gamma_0,
        gamma_min=gamma_min,
        alignment_reverse_diff=False,
        injected_noise=injected,
    )
    aligned = run_edm_sampler(
        feats,
        trunk,
        ctx,
        weights_mx,
        cfg,
        num_samples=1,
        num_steps=1,
        step_scale=step_scale,
        noise_scale=noise_scale,
        gamma_0=gamma_0,
        gamma_min=gamma_min,
        alignment_reverse_diff=True,
        injected_noise=injected,
    )

    sigmas = np.asarray(
        edm_sample_schedule(1, cfg.sigma_min, cfg.sigma_max, cfg.sigma_data, rho=7),
        dtype=np.float32,
    )
    sigma_tm, sigma_t = float(sigmas[0]), float(sigmas[1])
    gamma = gamma_0 if sigma_t > gamma_min else 0.0
    t_hat = sigma_tm * (1.0 + gamma)
    noise_std = noise_scale * float(np.sqrt(max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0)))
    atom_mask_f = mx.array(feats.atom_mask.astype(np.float32))
    coords0 = mx.array(sigma_tm * injected["init_noise"], dtype=mx.float32)
    rot, trans = compute_random_augmentation_from_noise(
        mx.array(injected["quat_gauss"][0]),
        mx.array(injected["trans_gauss"][0]),
        s_trans=1.0,
    )
    noisy = augment_coordinates(coords0, rot, trans, atom_mask_f) + mx.array(
        noise_std * injected["eps_gauss"][0], dtype=mx.float32
    )
    denoised = denoise_step(
        feats, trunk, ctx, noisy, mx.full((1,), t_hat, dtype=mx.float32), weights_mx, cfg
    ).denoised_coords
    manual = noisy + step_scale * (sigma_t - t_hat) * ((noisy - denoised) / t_hat)

    assert np.max(np.abs(np.asarray(unaligned.coords) - np.asarray(manual))) < 1e-4
    assert np.all(np.isfinite(np.asarray(aligned.coords)))
    assert float(np.max(np.abs(np.asarray(aligned.coords) - np.asarray(unaligned.coords)))) > 1e-4

    del run1, run2, unaligned, aligned, trunk, ctx, weights_mx
    gc.collect()
    assert release_mlx_memory() == 0


def _load_demo_module() -> Any:
    demo_path = Path(__file__).resolve().parents[1] / "scripts" / "demo_bioemu2_chignolin.py"
    spec = importlib.util.spec_from_file_location("demo_bioemu2_chignolin_under_test", demo_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_smoke_gate_evaluation() -> None:
    demo = _load_demo_module()
    evaluate_gates = demo._evaluate_smoke_gates
    det_atol = demo.SMOKE_DETERMINISM_ATOL
    pad_atol = demo.SMOKE_PADDING_ATOL
    cpu_atol = demo.SMOKE_CPU_GPU_ATOL
    cpu_trunk_rtol = demo.SMOKE_CPU_GPU_TRUNK_RTOL

    base_smoke = {
        "trunk_all_finite": True,
        "denoise_all_finite": True,
        "one_step_sampler_all_finite": True,
        "padding_invariance_all_finite": True,
        "determinism_max_abs_diff": 0.0,
        "determinism_raw_score_max_abs_diff": 0.0,
        "trunk_s_max_abs_diff": 0.0,
        "trunk_z_max_abs_diff": 0.0,
        "padding_invariance_max_abs_diff": 0.0,
        "padding_invariance_raw_score_max_abs_diff": 0.0,
    }
    passed, failures, tolerances = evaluate_gates(base_smoke, compare_cpu=False)
    assert passed is True
    assert failures == []
    assert tolerances == {
        "determinism_atol": det_atol,
        "padding_atol": pad_atol,
        "cpu_gpu_atol": cpu_atol,
        "cpu_gpu_trunk_rtol": cpu_trunk_rtol,
    }

    cpu_smoke = dict(base_smoke)
    cpu_smoke.update(
        {
            "cpu_vs_gpu_all_finite": True,
            "cpu_vs_gpu_trunk_s_max_abs_diff": 0.0,
            "cpu_vs_gpu_trunk_z_max_abs_diff": 0.03125,
            "cpu_vs_gpu_trunk_s_rel_diff": 0.0,
            "cpu_vs_gpu_trunk_z_rel_diff": 1.06e-6,
            "cpu_vs_gpu_denoise_max_abs_diff": 0.0,
            "cpu_vs_gpu_raw_score_max_abs_diff": 0.0,
        }
    )
    passed_cpu, failures_cpu, tolerances_cpu = evaluate_gates(cpu_smoke, compare_cpu=True)
    assert passed_cpu is True
    assert failures_cpu == []
    assert tolerances_cpu == tolerances

    for finite_key in (
        "trunk_all_finite",
        "denoise_all_finite",
        "one_step_sampler_all_finite",
        "padding_invariance_all_finite",
    ):
        bad = dict(base_smoke)
        bad[finite_key] = False
        ok, errs, _ = evaluate_gates(bad, compare_cpu=False)
        assert ok is False
        assert errs

    nan_case = dict(base_smoke)
    nan_case["padding_invariance_max_abs_diff"] = float("nan")
    ok, errs, _ = evaluate_gates(nan_case, compare_cpu=False)
    assert ok is False
    assert errs

    for key, bad_val in (
        ("determinism_max_abs_diff", det_atol * 10.0),
        ("determinism_raw_score_max_abs_diff", det_atol * 10.0),
        ("trunk_s_max_abs_diff", pad_atol * 10.0),
        ("trunk_z_max_abs_diff", pad_atol * 10.0),
        ("padding_invariance_max_abs_diff", pad_atol * 10.0),
        ("padding_invariance_raw_score_max_abs_diff", pad_atol * 10.0),
    ):
        bad = dict(base_smoke)
        bad[key] = bad_val
        ok, errs, _ = evaluate_gates(bad, compare_cpu=False)
        assert ok is False
        assert errs

    bad_cpu_finite = dict(cpu_smoke)
    bad_cpu_finite["cpu_vs_gpu_all_finite"] = False
    ok, errs, _ = evaluate_gates(bad_cpu_finite, compare_cpu=True)
    assert ok is False
    assert errs
    ok_skip_cpu, errs_skip_cpu, _ = evaluate_gates(bad_cpu_finite, compare_cpu=False)
    assert ok_skip_cpu is True
    assert errs_skip_cpu == []

    for key, bad_val in (
        ("cpu_vs_gpu_trunk_s_rel_diff", cpu_trunk_rtol * 10.0),
        ("cpu_vs_gpu_trunk_z_rel_diff", cpu_trunk_rtol * 10.0),
        ("cpu_vs_gpu_denoise_max_abs_diff", cpu_atol * 10.0),
        ("cpu_vs_gpu_raw_score_max_abs_diff", cpu_atol * 10.0),
        ("cpu_vs_gpu_trunk_z_max_abs_diff", float("nan")),
    ):
        bad = dict(cpu_smoke)
        bad[key] = bad_val
        ok, errs, _ = evaluate_gates(bad, compare_cpu=True)
        assert ok is False
        assert errs


@pytest.mark.data
@pytest.mark.gpu
def test_real_weight_gate_a_padding_invariance_metal(tmp_path: Path) -> None:
    model_dir = Path(__file__).resolve().parents[1] / "results" / "models" / "bioemu2-preview"
    ckpt_path = model_dir / "checkpoint.ckpt"
    cfg_path = model_dir / "config.yaml"
    if not ckpt_path.is_file() or not cfg_path.is_file():
        pytest.skip("BioEmu-2 preview checkpoint or config not present locally")

    previous_device = mx.default_device()
    gpu = mx.Device(mx.gpu, 0)
    try:
        mx.set_default_device(gpu)
        mx.set_default_stream(mx.new_stream(gpu))
        mx.eval(mx.array([1.0], dtype=mx.float32) + 1.0)
    except Exception:  # noqa: BLE001
        mx.set_default_device(previous_device)
        mx.set_default_stream(mx.new_stream(previous_device))
        pytest.skip("Metal GPU unavailable")

    try:
        cfg = load_bioemu2_config(cfg_path)
        loaded = load_bioemu2_checkpoint(ckpt_path, cfg)
        weights = loaded.weights

        feats96 = build_chignolin_features(mode="structure", padded_atoms=96)
        feats128 = build_chignolin_features(mode="structure", padded_atoms=128)
        rng = np.random.default_rng(0)
        real_coords = rng.normal(0.0, 2.0, size=(1, CHIGNOLIN_NUM_ATOMS, 3)).astype(np.float32)
        coords96 = np.zeros((1, 96, 3), dtype=np.float32)
        coords128 = np.zeros((1, 128, 3), dtype=np.float32)
        coords96[:, :CHIGNOLIN_NUM_ATOMS, :] = real_coords
        coords128[:, :CHIGNOLIN_NUM_ATOMS, :] = real_coords
        sigmas = mx.array([16.0], dtype=mx.float32)

        trunk96 = compute_trunk_embeddings(feats96, weights, cfg, num_steps_recycle=1)
        ctx96 = compute_static_context(feats96, trunk96, weights, cfg)
        out96 = denoise_step(
            feats96, trunk96, ctx96, mx.array(coords96), sigmas, weights, cfg, multiplicity=1
        )
        t96_s = np.asarray(trunk96.s_trunk)
        t96_z = np.asarray(trunk96.z_trunk)
        o96_raw = np.asarray(out96.raw_score)[:, :CHIGNOLIN_NUM_ATOMS, :]
        o96_den = np.asarray(out96.denoised_coords)[:, :CHIGNOLIN_NUM_ATOMS, :]
        del out96

        sampler_diag = run_edm_sampler(
            feats96,
            trunk96,
            ctx96,
            weights,
            cfg,
            num_samples=1,
            seed=0,
            num_steps=10,
            step_scale=1.5,
        )
        sampled_coords = np.asarray(
            sampler_diag.coords[0, :CHIGNOLIN_NUM_ATOMS, :], dtype=np.float64
        )
        del sampler_diag, trunk96, ctx96

        assert np.all(np.isfinite(sampled_coords))
        centered_coords = sampled_coords - sampled_coords.mean(axis=0, keepdims=True)
        pdb_path = tmp_path / "chignolin_smoke.pdb"
        write_heavy_atom_pdb(pdb_path, feats96, centered_coords)
        assert pdb_path.is_file()
        lines = pdb_path.read_text(encoding="utf-8").splitlines()
        atom_lines = [line for line in lines if line.startswith("ATOM  ")]
        ter_lines = [line for line in lines if line.startswith("TER   ")]
        end_lines = [line for line in lines if line == "END"]
        assert len(atom_lines) == CHIGNOLIN_NUM_ATOMS
        assert len(ter_lines) == 1
        assert len(end_lines) == 1
        parsed_coords = np.array(
            [[float(line[30:38]), float(line[38:46]), float(line[46:54])] for line in atom_lines],
            dtype=np.float64,
        )
        assert np.all(np.isfinite(parsed_coords))
        geom = evaluate_protein_geometry(feats96, centered_coords)
        assert geom["all_finite"] is True
        assert geom["num_atoms"] == CHIGNOLIN_NUM_ATOMS

        trunk128 = compute_trunk_embeddings(feats128, weights, cfg, num_steps_recycle=1)
        ctx128 = compute_static_context(feats128, trunk128, weights, cfg)
        out128 = denoise_step(
            feats128, trunk128, ctx128, mx.array(coords128), sigmas, weights, cfg, multiplicity=1
        )
        t128_s = np.asarray(trunk128.s_trunk)
        t128_z = np.asarray(trunk128.z_trunk)
        o128_raw = np.asarray(out128.raw_score)[:, :CHIGNOLIN_NUM_ATOMS, :]
        o128_den = np.asarray(out128.denoised_coords)[:, :CHIGNOLIN_NUM_ATOMS, :]
        del trunk128, ctx128, out128, sigmas, weights, loaded

        for arr in (t96_s, t96_z, o96_raw, o96_den, t128_s, t128_z, o128_raw, o128_den):
            assert np.all(np.isfinite(arr))
        assert np.max(np.abs(t96_s - t128_s)) < 1e-4
        assert np.max(np.abs(t96_z - t128_z)) < 1e-4
        assert np.max(np.abs(o96_raw - o128_raw)) < 1e-4
        assert np.max(np.abs(o96_den - o128_den)) < 1e-4
    finally:
        gc.collect()
        assert release_mlx_memory() == 0
        assert mx.get_cache_memory() == 0
        mx.set_default_device(previous_device)
        mx.set_default_stream(mx.new_stream(previous_device))


def test_edm_schedule_follows_the_karras_formula():
    """sigma^(1/rho) must fall linearly from sigma_max to sigma_min (Karras 2022, eq. 5)."""

    # With rho = 2, sigma_max = 81, sigma_min = 1 and five steps, the roots are 9, 7, 5, 3
    # and 1. The data scale of 0.5 halves every value.
    short = np.asarray(edm_sample_schedule(5, 1.0, 81.0, 0.5, rho=2))
    np.testing.assert_allclose(short, [40.5, 24.5, 12.5, 4.5, 0.5, 0.0], rtol=1.0e-6)
    # With rho = 7 the roots are 3, 2 and 1.
    default = np.asarray(edm_sample_schedule(3, 1.0, 2187.0, 1.0))
    np.testing.assert_allclose(default, [2187.0, 128.0, 1.0, 0.0], rtol=1.0e-6)
