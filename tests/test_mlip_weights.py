"""CPU tests for safe AceFF-2.0 checkpoint conversion and MLIP package loading."""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import runpy
import stat
import subprocess
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._artifact_identity import ArtifactIntegrityError
from mlx_atomistic.mlip_weights import (
    COULOMB_DAMPING_CUTOFF,
    MLIP_ARTIFACT_KIND,
    MLIP_CHECKPOINTS,
    MLIP_PACKAGE_SCHEMA_VERSION,
    SUPPORTED_ELEMENTS,
    SUPPORTED_TOTAL_CHARGES,
    LoadedMLIPPackage,
    _OpaqueStub,
    _preflight_pickle,
    export_mlip_safetensors_package,
    load_aceff2_zip_checkpoint,
    load_mlip_safetensors_package,
    normalize_aceff2_checkpoint,
    normalize_aceff2_resp_checkpoint,
)
from mlx_atomistic.tensornet2 import TensorNet2Config


class _FakePersistentRef:
    def __init__(self, payload: tuple[str, str, str, str, int]) -> None:
        self.payload = payload


def _make_global_pickle_bytes(
    root: dict[str, Any],
    *,
    protocol: int = 2,
) -> bytes:
    """Serialize a synthetic checkpoint dict using explicit GLOBAL/STACK_GLOBAL tokens."""
    buf = io.BytesIO()

    class _CustomPickler(pickle._Pickler):  # type: ignore[misc]
        def save_global(self, obj: Any, name: str | None = None) -> None:
            if isinstance(obj, _GlobalProxy):
                self._emit_global(obj.module, obj.name)
                return
            super().save_global(obj, name)

        def _emit_global(self, module: str, name: str) -> None:
            if self.proto >= 4:
                self.save(module)
                self.save(name)
                self.write(pickle.STACK_GLOBAL)
            else:
                self.write(
                    pickle.GLOBAL
                    + module.encode("utf-8")
                    + b"\n"
                    + name.encode("utf-8")
                    + b"\n"
                )
            self.memoize(_GlobalProxy(module, name))

        def persistent_id(self, obj: Any) -> Any:
            if isinstance(obj, _FakePersistentRef):
                mod, sname, skey, loc, numel = obj.payload
                return ("storage", _GlobalProxy(mod, sname), skey, loc, numel)
            return None

        def save(self, obj: Any, save_persistent_id: bool = True) -> None:
            if isinstance(obj, _GlobalProxy):
                self._emit_global(obj.module, obj.name)
                return
            if isinstance(obj, _CallSpec):
                self._emit_global(obj.module, obj.name)
                self.save(obj.args)
                self.write(pickle.REDUCE)
                self.memoize(obj)
                return
            super().save(obj, save_persistent_id)

    _CustomPickler(buf, protocol=protocol).dump(root)
    return buf.getvalue()


class _GlobalProxy:
    def __init__(self, module: str, name: str) -> None:
        self.module = module
        self.name = name


class _CallSpec:
    def __init__(self, module: str, name: str, args: tuple[Any, ...]) -> None:
        self.module = module
        self.name = name
        self.args = args


def _tensor_call(
    storage_name: str,
    key: str,
    numel: int,
    offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    *,
    storage_module: str = "torch",
    use_parameter: bool = False,
) -> _CallSpec:
    storage_ref = _FakePersistentRef((storage_module, storage_name, key, "cpu", numel))
    inner = _CallSpec(
        "torch._utils",
        "_rebuild_tensor_v2",
        (storage_ref, offset, size, stride, False, OrderedDict()),
    )
    if use_parameter:
        return _CallSpec("torch._utils", "_rebuild_parameter", (inner, False, OrderedDict()))
    return inner


def _base_hyper_parameters(
    *,
    model: str = "tensornetv2_alt",
    num_layers: int = 1,
    output_mlp_num_layers: int = 0,
    include_check_errors: bool = True,
    repulsion: bool = False,
) -> dict[str, Any]:
    hp: dict[str, Any] = {
        "model": model,
        "precision": 32,
        "embedding_dimension": 6,
        "num_layers": num_layers,
        "num_rbf": 4,
        "rbf_type": "expnorm",
        "trainable_rbf": False,
        "activation": "silu",
        "cutoff_lower": 0.0,
        "cutoff_upper": 5.0,
        "max_z": 16,
        "equivariance_invariance_group": "O(3)",
        "q_dim": 2,
        "output_model": "ScalarPlusWeightedCoulomb",
        "output_mlp_num_layers": output_mlp_num_layers,
        "reduce_op": "add",
        "q_weights": [0.1, 0.2, 1.0],
        "standardize": False,
        "remove_ref_energy": True,
        "prior_model": ["Atomref", {"Atomref": {"enable": False}}],
        "prior_args": [{"max_z": 16, "trainable": False, "enable": False}],
        "repulsion": repulsion,
    }
    if include_check_errors:
        hp["check_errors"] = True
    return hp


def _minimal_arrays(
    *,
    num_layers: int = 1,
    output_mlp_num_layers: int = 0,
    legacy_output: bool = False,
    include_box: bool = False,
    include_prior: bool = True,
    include_repulsion: bool = False,
    prefix: str = "model.",
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    arrs: dict[str, np.ndarray] = {
        f"{prefix}mean": np.array(0.25, dtype=np.float32),
        f"{prefix}std": np.array(1.5, dtype=np.float32),
        f"{prefix}representation_model.distance_expansion.means": np.linspace(
            0.0, 1.0, 4, dtype=np.float32
        ),
        f"{prefix}representation_model.distance_expansion.betas": np.ones(4, dtype=np.float32),
    }
    if include_box:
        arrs[f"{prefix}representation_model.distance.box"] = np.eye(3, dtype=np.float32)

    for idx in (1, 2, 3):
        arrs[f"{prefix}representation_model.tensor_embedding.distance_proj{idx}.weight"] = (
            rng.standard_normal((6, 4)).astype(np.float32)
        )
        arrs[f"{prefix}representation_model.tensor_embedding.distance_proj{idx}.bias"] = (
            rng.standard_normal((6,)).astype(np.float32)
        )
    arrs[f"{prefix}representation_model.tensor_embedding.emb.weight"] = rng.standard_normal(
        (16, 6)
    ).astype(np.float32)
    arrs[f"{prefix}representation_model.tensor_embedding.emb2.weight"] = rng.standard_normal(
        (6, 12)
    ).astype(np.float32)
    arrs[f"{prefix}representation_model.tensor_embedding.emb2.bias"] = rng.standard_normal(
        (6,)
    ).astype(np.float32)
    for idx in (0, 1, 2):
        arrs[f"{prefix}representation_model.tensor_embedding.linears_tensor.{idx}.weight"] = (
            rng.standard_normal((6, 6)).astype(np.float32)
        )
    arrs[f"{prefix}representation_model.tensor_embedding.linears_scalar.0.weight"] = (
        rng.standard_normal((12, 6)).astype(np.float32)
    )
    arrs[f"{prefix}representation_model.tensor_embedding.linears_scalar.0.bias"] = (
        rng.standard_normal((12,)).astype(np.float32)
    )
    arrs[f"{prefix}representation_model.tensor_embedding.linears_scalar.1.weight"] = (
        np.arange(12 * 5, dtype=np.float32).reshape(12, 5)
    )
    arrs[f"{prefix}representation_model.tensor_embedding.linears_scalar.1.bias"] = np.arange(
        12, dtype=np.float32
    )
    arrs[f"{prefix}representation_model.tensor_embedding.init_norm.weight"] = np.ones(
        6, dtype=np.float32
    )
    arrs[f"{prefix}representation_model.tensor_embedding.init_norm.bias"] = np.zeros(
        6, dtype=np.float32
    )

    def _add_charge_predict(base: str) -> None:
        arrs[f"{base}.q_norm.weight"] = np.ones(18, dtype=np.float32)
        arrs[f"{base}.q_norm.bias"] = np.zeros(18, dtype=np.float32)
        for mlp_idx, shape in ((0, (6, 18)), (2, (6, 6)), (4, (4, 6))):
            arrs[f"{base}.q_mlp.layers.{mlp_idx}.weight"] = rng.standard_normal(shape).astype(
                np.float32
            )
            arrs[f"{base}.q_mlp.layers.{mlp_idx}.bias"] = rng.standard_normal(
                (shape[0],)
            ).astype(np.float32)

    _add_charge_predict(f"{prefix}representation_model.charge_predict_0")
    for layer_idx in range(num_layers):
        for s_idx, shape in ((0, (6, 4)), (1, (12, 6)), (2, (12, 12))):
            w_key = f"{prefix}representation_model.layers.{layer_idx}.linears_scalar.{s_idx}.weight"
            b_key = f"{prefix}representation_model.layers.{layer_idx}.linears_scalar.{s_idx}.bias"
            arrs[w_key] = np.arange(shape[0] * shape[1], dtype=np.float32).reshape(shape)
            arrs[b_key] = np.arange(shape[0], dtype=np.float32)
        for t_idx in range(6):
            t_key = f"{prefix}representation_model.layers.{layer_idx}.linears_tensor.{t_idx}.weight"
            arrs[t_key] = rng.standard_normal((6, 6)).astype(np.float32)
        _add_charge_predict(f"{prefix}representation_model.charge_predicts.{layer_idx}")

    arrs[f"{prefix}representation_model.linear.weight"] = rng.standard_normal((6, 18)).astype(
        np.float32
    )
    arrs[f"{prefix}representation_model.linear.bias"] = rng.standard_normal((6,)).astype(
        np.float32
    )
    arrs[f"{prefix}representation_model.out_norm.weight"] = np.ones(18, dtype=np.float32)
    arrs[f"{prefix}representation_model.out_norm.bias"] = np.zeros(18, dtype=np.float32)

    arrs[f"{prefix}output_model.qweights"] = np.array([0.1, 0.1, 0.2, 0.2, 1.0, 1.0], np.float32)
    for k in range(output_mlp_num_layers + 2):
        idx = k * 2
        key_base = (
            f"{prefix}output_model.output_network.{idx}"
            if legacy_output and idx in (0, 2)
            else f"{prefix}output_model.output_network.layers.{idx}"
        )
        out_dim = 1 if k == output_mlp_num_layers + 1 else 6
        arrs[f"{key_base}.weight"] = rng.standard_normal((out_dim, 6)).astype(np.float32)
        arrs[f"{key_base}.bias"] = rng.standard_normal((out_dim,)).astype(np.float32)

    if include_prior:
        arrs[f"{prefix}prior_model.0.initial_atomref"] = np.array(
            [[0.0], [-16.007281954614726]], dtype=np.float64
        )
        arrs[f"{prefix}prior_model.0.atomref.weight"] = np.array(
            [[0.0], [-16.007281954614726]], dtype=np.float64
        )
    if include_repulsion:
        arrs[f"{prefix}repulsion.alpha"] = np.array([1.25], dtype=np.float32)
    return arrs


def _dtype_to_storage(dtype: np.dtype[Any]) -> str:
    mapping = {
        np.dtype("float32"): "FloatStorage",
        np.dtype("float64"): "DoubleStorage",
        np.dtype("float16"): "HalfStorage",
        np.dtype("int64"): "LongStorage",
        np.dtype("int32"): "IntStorage",
        np.dtype("int16"): "ShortStorage",
        np.dtype("int8"): "CharStorage",
        np.dtype("uint8"): "ByteStorage",
        np.dtype("bool"): "BoolStorage",
    }
    return mapping[dtype]


def _write_synthetic_ckpt(
    path: Path,
    arrays: dict[str, np.ndarray],
    hyper_parameters: dict[str, Any],
    *,
    byteorder: str = "little",
    prefix: str = "archive",
    protocol: int = 2,
    extra_top_level: dict[str, Any] | None = None,
    use_parameter_for: set[str] | None = None,
) -> tuple[int, str]:
    endian = "<" if byteorder == "little" else ">"
    state_dict: OrderedDict[str, _CallSpec] = OrderedDict()
    data_entries: dict[str, bytes] = {}
    for idx, (name, arr) in enumerate(arrays.items()):
        key = str(idx)
        storage_name = _dtype_to_storage(arr.dtype)
        src_dtype = (
            arr.dtype
            if arr.dtype.itemsize == 1
            else np.dtype(f"{endian}{arr.dtype.kind}{arr.dtype.itemsize}")
        )
        encoded = np.array(arr, dtype=src_dtype, copy=True, order="C")
        data_entries[f"{prefix}/data/{key}"] = encoded.tobytes()
        strides = tuple(s // arr.dtype.itemsize for s in encoded.strides)
        state_dict[name] = _tensor_call(
            storage_name,
            key,
            encoded.size,
            0,
            encoded.shape,
            strides,
            use_parameter=bool(use_parameter_for and name in use_parameter_for),
        )

    root: dict[str, Any] = {
        "state_dict": state_dict,
        "hyper_parameters": hyper_parameters,
    }
    if extra_top_level:
        root.update(extra_top_level)
    pkl_bytes = _make_global_pickle_bytes(root, protocol=protocol)

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{prefix}/byteorder", byteorder.encode("ascii"))
        zf.writestr(f"{prefix}/data.pkl", pkl_bytes)
        for entry_name, payload in data_entries.items():
            zf.writestr(entry_name, payload)

    raw_bytes = path.read_bytes()
    return len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest()


def test_torch_is_never_imported() -> None:
    assert "torch" not in sys.modules


def test_normalize_legacy_alias_remix_and_backfill() -> None:
    arrays = _minimal_arrays(legacy_output=True, include_box=False, include_prior=True)
    orig_w = arrays["model.representation_model.tensor_embedding.linears_scalar.1.weight"].copy()
    orig_b = arrays["model.representation_model.tensor_embedding.linears_scalar.1.bias"].copy()
    orig_layer0_w = arrays["model.representation_model.layers.0.linears_scalar.1.weight"].copy()
    hp = _base_hyper_parameters(model="tensornet-nqe", include_check_errors=True)

    normalized, config = normalize_aceff2_checkpoint(
        {"state_dict": arrays, "hyper_parameters": hp},
        compatibility_load={"mode": "synthetic-legacy"},
    )

    assert config["model"] == "tensornet2"
    assert config["raw_model"] == "tensornet-nqe"
    assert config["coulomb_damping_cutoff"] == COULOMB_DAMPING_CUTOFF
    assert config["supported_elements"] == list(SUPPORTED_ELEMENTS)
    assert config["supported_total_charges"] == list(SUPPORTED_TOTAL_CHARGES)
    assert config["energy_unit"] == "eV"
    assert config["length_unit"] == "angstrom"
    assert config["mean"] == pytest.approx(0.25)
    assert config["std"] == pytest.approx(1.5)
    assert config["conversion"]["legacy_layout_remapped"] is True
    assert config["conversion"]["backfilled_buffers"] == ["representation_model.distance.box"]
    assert (
        config["conversion"]["renamed_keys"]["model.output_model.output_network.0.weight"]
        == "output_model.output_network.layers.0.weight"
    )
    assert (
        config["conversion"]["renamed_keys"]["model.output_model.output_network.2.bias"]
        == "output_model.output_network.layers.2.bias"
    )
    assert config["conversion"]["compatibility_load"] == {"mode": "synthetic-legacy"}
    assert "prior_model.0.initial_atomref" in normalized
    assert "prior_model.0.atomref.weight" in normalized
    assert "prior_model.0.initial_atomref" in config["conversion"]["downcast_float64_keys"]
    np.testing.assert_array_equal(
        normalized["representation_model.distance.box"], np.zeros((3, 3), dtype=np.float32)
    )

    expected_w = orig_w.reshape(4, 3, 5).transpose(1, 0, 2).reshape(12, 5)
    expected_b = orig_b.reshape(4, 3).transpose(1, 0).reshape(12)
    np.testing.assert_array_equal(
        normalized["representation_model.tensor_embedding.linears_scalar.1.weight"],
        expected_w,
    )
    np.testing.assert_array_equal(
        normalized["representation_model.tensor_embedding.linears_scalar.1.bias"],
        expected_b,
    )
    # Other linears_scalar layers must never be remixed.
    np.testing.assert_array_equal(
        normalized["representation_model.layers.0.linears_scalar.1.weight"],
        orig_layer0_w,
    )
    # Linear weights stay in PyTorch (out, in) shape.
    assert normalized["representation_model.linear.weight"].shape == (6, 18)


def test_normalize_without_check_errors_skips_remix() -> None:
    arrays = _minimal_arrays(include_box=True)
    orig_w = arrays["model.representation_model.tensor_embedding.linears_scalar.1.weight"].copy()
    orig_b = arrays["model.representation_model.tensor_embedding.linears_scalar.1.bias"].copy()
    hp = _base_hyper_parameters(model="tensornetv2_alt", include_check_errors=False)

    normalized, config = normalize_aceff2_checkpoint(
        {"state_dict": arrays, "hyper_parameters": hp}
    )

    assert config["model"] == "tensornet2"
    assert config["conversion"]["legacy_layout_remapped"] is False
    assert config["conversion"]["backfilled_buffers"] == []
    np.testing.assert_array_equal(
        normalized["representation_model.tensor_embedding.linears_scalar.1.weight"],
        orig_w,
    )
    np.testing.assert_array_equal(
        normalized["representation_model.tensor_embedding.linears_scalar.1.bias"],
        orig_b,
    )


def test_remix_rejects_dim_not_divisible_by_3() -> None:
    arrays = _minimal_arrays()
    arrays["model.representation_model.tensor_embedding.linears_scalar.1.weight"] = np.zeros(
        (10, 5), dtype=np.float32
    )
    hp = _base_hyper_parameters(include_check_errors=True)
    with pytest.raises(ValueError, match="not divisible by 3"):
        normalize_aceff2_checkpoint({"state_dict": arrays, "hyper_parameters": hp})


def test_missing_extra_and_repulsion_keys_rejected() -> None:
    hp = _base_hyper_parameters(repulsion=False)

    missing = _minimal_arrays()
    del missing["model.representation_model.linear.bias"]
    with pytest.raises(ValueError, match="missing required keys"):
        normalize_aceff2_checkpoint({"state_dict": missing, "hyper_parameters": hp})

    extra = _minimal_arrays()
    extra["model.unknown_tensor"] = np.zeros((2,), dtype=np.float32)
    with pytest.raises(ValueError, match="unexpected keys"):
        normalize_aceff2_checkpoint({"state_dict": extra, "hyper_parameters": hp})

    rep_off = _minimal_arrays(include_repulsion=True)
    with pytest.raises(ValueError, match="repulsion=False"):
        normalize_aceff2_checkpoint({"state_dict": rep_off, "hyper_parameters": hp})

    hp_rep_on = _base_hyper_parameters(repulsion=True)
    norm_on, cfg_on = normalize_aceff2_checkpoint(
        {"state_dict": rep_off, "hyper_parameters": hp_rep_on}
    )
    assert cfg_on["repulsion"] is True
    assert "repulsion.alpha" in norm_on


def test_roundtrip_export_load_symlink_and_no_zip_or_pickle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = tmp_path / "synthetic.ckpt"
    arrays = _minimal_arrays(legacy_output=True, include_box=False)
    hp = _base_hyper_parameters(model="tensornetv2_alt", include_check_errors=True)
    size, sha = _write_synthetic_ckpt(
        ckpt,
        arrays,
        hp,
        protocol=4,
        use_parameter_for={"model.representation_model.linear.weight"},
        extra_top_level={
            "optimizer_states": [_CallSpec("torch.optim.adam", "Adam", ())],
            "callbacks": {"early": _CallSpec("pytorch_lightning.callbacks", "EarlyStopping", ())},
        },
    )

    pkg_dir = tmp_path / "pkg"
    manifest = export_mlip_safetensors_package(
        ckpt,
        pkg_dir,
        expected_sha256=sha,
        expected_byte_size=size,
        source_metadata={"repo": "synthetic/test"},
    )
    assert manifest["artifact_kind"] == MLIP_ARTIFACT_KIND
    assert manifest["artifact_schema_version"] == MLIP_PACKAGE_SCHEMA_VERSION

    link_dir = tmp_path / "pkg-link"
    link_dir.symlink_to(pkg_dir)

    # Prove runtime loading never invokes zipfile or pickle.
    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"forbidden runtime call: {args!r} {kwargs!r}")

    monkeypatch.setattr(zipfile, "ZipFile", _forbidden)
    monkeypatch.setattr(pickle, "Unpickler", _forbidden)

    loaded = load_mlip_safetensors_package(link_dir)
    assert isinstance(loaded, LoadedMLIPPackage)
    assert loaded.package_dir == pkg_dir.resolve()
    assert loaded.config["source"]["repo"] == "synthetic/test"
    assert loaded.config["source"]["sha256"] == sha
    assert loaded.config["source"]["byte_size"] == size
    assert loaded.weights["representation_model.linear.weight"].shape == (6, 18)
    assert loaded.weights["mean"].shape == ()
    assert loaded.weights["mean"].dtype == mx.float32
    assert loaded.weights["std"].shape == ()
    assert loaded.weights["std"].dtype == mx.float32
    assert loaded.weights["prior_model.0.initial_atomref"].dtype == mx.float32
    assert "torch" not in sys.modules

    # Internal payload symlink must still be rejected.
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps(loaded.config), encoding="utf-8")
    (pkg_dir / "config.json").unlink()
    (pkg_dir / "config.json").symlink_to(secret)
    with pytest.raises(ArtifactIntegrityError, match="regular file"):
        load_mlip_safetensors_package(link_dir)


def test_noncontiguous_stride_endian_empty_untyped_and_bfloat16(tmp_path: Path) -> None:
    ckpt = tmp_path / "exotic.ckpt"
    # Big-endian transposed float32 matrix of shape (2, 3) stored as (3, 2).
    mat = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=">f4")
    transposed_bytes = mat.tobytes()
    # BFloat16 values for 1.0 (0x3F80) and -2.0 (0xC000) in big-endian uint16.
    bf16_u16 = np.array([0x3F80, 0xC000], dtype=">u2")
    untyped = np.array([10, 20, 30, 40], dtype=np.uint8)

    state_dict = OrderedDict(
        [
            ("strided", _tensor_call("FloatStorage", "0", 6, 0, (3, 2), (1, 3))),
            ("offset_neg", _tensor_call("FloatStorage", "0", 6, 5, (3,), (-2,))),
            ("empty_t", _tensor_call("FloatStorage", "0", 6, 2, (0, 3), (3, 1))),
            ("bf16", _tensor_call("BFloat16Storage", "1", 2, 0, (2,), (1,))),
            (
                "untyped",
                _tensor_call(
                    "UntypedStorage",
                    "2",
                    4,
                    0,
                    (2, 2),
                    (2, 1),
                    storage_module="torch.storage",
                ),
            ),
        ]
    )
    pkl_bytes = _make_global_pickle_bytes(
        {"state_dict": state_dict, "hyper_parameters": {}},
        protocol=2,
    )
    with zipfile.ZipFile(ckpt, "w") as zf:
        zf.writestr("archive/byteorder", b"big")
        zf.writestr("archive/data.pkl", pkl_bytes)
        zf.writestr("archive/data/0", transposed_bytes)
        zf.writestr("archive/data/1", bf16_u16.tobytes())
        zf.writestr("archive/data/2", untyped.tobytes())

    raw = load_aceff2_zip_checkpoint(ckpt, expected_sha256=None, expected_byte_size=None)
    sd = raw["state_dict"]
    np.testing.assert_array_equal(sd["strided"], np.array([[1, 4], [2, 5], [3, 6]], np.float32))
    assert sd["strided"].flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(sd["offset_neg"], np.array([6.0, 4.0, 2.0], np.float32))
    assert sd["empty_t"].shape == (0, 3)
    assert sd["empty_t"].dtype == np.float32
    assert raw["_bfloat16_keys"] == ["bf16"]
    np.testing.assert_array_equal(sd["bf16"], np.array([0x3F80, 0xC000], dtype=np.uint16))
    bf16_mx = mx.array(sd["bf16"], dtype=mx.uint16).view(mx.bfloat16)
    assert bf16_mx.dtype == mx.bfloat16
    assert bf16_mx.astype(mx.float32).tolist() == [1.0, -2.0]
    np.testing.assert_array_equal(sd["untyped"], np.array([[10, 20], [30, 40]], dtype=np.uint8))


def test_bfloat16_safetensors_export_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "bf16.ckpt"
    arrays = _minimal_arrays(include_box=True)
    hp = _base_hyper_parameters(include_check_errors=False)
    state_dict: OrderedDict[str, _CallSpec] = OrderedDict()
    data_entries: dict[str, bytes] = {}
    bf16_key = "model.representation_model.distance_expansion.betas"
    for idx, (name, arr) in enumerate(arrays.items()):
        key = str(idx)
        if name == bf16_key:
            u16 = np.array([0x3F80, 0x4000, 0x4040, 0x4080], dtype="<u2")
            data_entries[f"archive/data/{key}"] = u16.tobytes()
            state_dict[name] = _tensor_call("BFloat16Storage", key, 4, 0, (4,), (1,))
        else:
            enc = np.ascontiguousarray(arr)
            data_entries[f"archive/data/{key}"] = enc.tobytes()
            strides = tuple(s // enc.dtype.itemsize for s in enc.strides)
            state_dict[name] = _tensor_call(
                _dtype_to_storage(enc.dtype), key, enc.size, 0, enc.shape, strides
            )
    pkl_bytes = _make_global_pickle_bytes({"state_dict": state_dict, "hyper_parameters": hp})
    with zipfile.ZipFile(ckpt, "w") as zf:
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data.pkl", pkl_bytes)
        for k, v in data_entries.items():
            zf.writestr(k, v)

    pkg = tmp_path / "bf16_pkg"
    export_mlip_safetensors_package(ckpt, pkg, expected_sha256=None, expected_byte_size=None)
    loaded = load_mlip_safetensors_package(pkg)
    betas = loaded.weights["representation_model.distance_expansion.betas"]
    assert betas.dtype == mx.bfloat16
    assert betas.astype(mx.float32).tolist() == [1.0, 2.0, 3.0, 4.0]


def test_security_hash_and_size_rejected(tmp_path: Path) -> None:
    ckpt = tmp_path / "pin.ckpt"
    ckpt.write_bytes(b"not-even-a-zip")
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_aceff2_zip_checkpoint(ckpt, expected_sha256="0" * 64, expected_byte_size=999)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_aceff2_zip_checkpoint(ckpt, expected_sha256="0" * 64, expected_byte_size=14)


@pytest.mark.parametrize(
    "bad_name",
    ["../evil", "/abs/path", "archive\\back", "archive/../escape"],
)
def test_security_zip_path_traversal_rejected(tmp_path: Path, bad_name: str) -> None:
    ckpt = tmp_path / "traversal.ckpt"
    with zipfile.ZipFile(ckpt, "w") as zf:
        zf.writestr(bad_name, b"x")
    with pytest.raises(ValueError, match="(escapes|Unsafe|canonical)"):
        load_aceff2_zip_checkpoint(ckpt, expected_sha256=None, expected_byte_size=None)


def test_security_zip_symlink_duplicate_prefixes_and_bomb(tmp_path: Path) -> None:
    sym = tmp_path / "sym.ckpt"
    with zipfile.ZipFile(sym, "w") as zf:
        info = zipfile.ZipInfo("archive/link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        load_aceff2_zip_checkpoint(sym, expected_sha256=None, expected_byte_size=None)

    dup = tmp_path / "dup.ckpt"
    with zipfile.ZipFile(dup, "w") as zf:
        zf.writestr("archive/data.pkl", b"a")
        zf.writestr("archive/data.pkl", b"b")
    with pytest.raises(ValueError, match="Duplicate"):
        load_aceff2_zip_checkpoint(dup, expected_sha256=None, expected_byte_size=None)

    multi = tmp_path / "multi.ckpt"
    with zipfile.ZipFile(multi, "w") as zf:
        zf.writestr("a/data.pkl", b"a")
        zf.writestr("b/byteorder", b"little")
    with pytest.raises(ValueError, match="one top-level prefix"):
        load_aceff2_zip_checkpoint(multi, expected_sha256=None, expected_byte_size=None)

    bomb = tmp_path / "bomb.ckpt"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data.pkl", b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="compression ratio"):
        load_aceff2_zip_checkpoint(bomb, expected_sha256=None, expected_byte_size=None)

    enc = tmp_path / "enc.ckpt"
    with zipfile.ZipFile(enc, "w") as zf:
        zf.writestr("archive/data.pkl", b"secret")
    raw_zip = bytearray(enc.read_bytes())
    cd_offset = raw_zip.index(b"PK\x01\x02")
    raw_zip[cd_offset + 8] |= 0x1
    enc.write_bytes(bytes(raw_zip))
    with pytest.raises(ValueError, match="Encrypted"):
        load_aceff2_zip_checkpoint(enc, expected_sha256=None, expected_byte_size=None)


@pytest.mark.parametrize(
    "payload,match",
    [
        (b"\x80\x06N.", "protocol"),
        (b"\x80\x02\x82\x00.", "Banned pickle opcode"),
        (b"\x80\x02(ios\nsystem\n.", "Banned|Disallowed|Malformed"),
        (b"\x80\x02N.. ", "STOP"),
        (b"\x80\x02N", "STOP"),
    ],
)
def test_security_preflight_pickle_rejects_bad_opcodes(payload: bytes, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _preflight_pickle(payload)


def test_security_arbitrary_global_and_opaque_stub_rejected(tmp_path: Path) -> None:
    evil = tmp_path / "evil.ckpt"
    pkl = _make_global_pickle_bytes(
        {"boom": _CallSpec("os", "system", ("echo pwned",))},
        protocol=4,
    )
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data.pkl", pkl)
    with pytest.raises(Exception, match="Disallowed pickle global: os.system"):
        load_aceff2_zip_checkpoint(evil, expected_sha256=None, expected_byte_size=None)

    stub_ckpt = tmp_path / "stub_sd.ckpt"
    pkl_stub = _make_global_pickle_bytes(
        {
            "state_dict": {"bad": _CallSpec("torch.optim.adam", "Adam", ())},
            "hyper_parameters": _base_hyper_parameters(),
        },
        protocol=2,
    )
    with zipfile.ZipFile(stub_ckpt, "w") as zf:
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data.pkl", pkl_stub)
    with pytest.raises(ValueError, match="opaque stub"):
        load_aceff2_zip_checkpoint(stub_ckpt, expected_sha256=None, expected_byte_size=None)

    with pytest.raises(ValueError, match="opaque stub"):
        normalize_aceff2_checkpoint(
            {
                "state_dict": _minimal_arrays(),
                "hyper_parameters": {
                    **_base_hyper_parameters(),
                    "prior_args": [_OpaqueStub()],
                },
            }
        )


def test_security_out_of_bounds_offset_stride_and_truncated_buffer(tmp_path: Path) -> None:
    def _make(name: str, spec: _CallSpec, raw_data: bytes) -> Path:
        p = tmp_path / name
        pkl = _make_global_pickle_bytes(
            {"state_dict": {"t": spec}, "hyper_parameters": {}},
            protocol=2,
        )
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("archive/byteorder", b"little")
            zf.writestr("archive/data.pkl", pkl)
            zf.writestr("archive/data/0", raw_data)
        return p

    overflow = _make(
        "overflow.ckpt",
        _tensor_call("FloatStorage", "0", 4, 2, (3,), (1,)),
        np.zeros(4, dtype=np.float32).tobytes(),
    )
    with pytest.raises(ValueError, match="out of range"):
        load_aceff2_zip_checkpoint(overflow, expected_sha256=None, expected_byte_size=None)

    underflow = _make(
        "underflow.ckpt",
        _tensor_call("FloatStorage", "0", 4, 1, (3,), (-1,)),
        np.zeros(4, dtype=np.float32).tobytes(),
    )
    with pytest.raises(ValueError, match="out of range"):
        load_aceff2_zip_checkpoint(underflow, expected_sha256=None, expected_byte_size=None)

    truncated = _make(
        "truncated.ckpt",
        _tensor_call("FloatStorage", "0", 4, 0, (4,), (1,)),
        np.zeros(2, dtype=np.float32).tobytes(),
    )
    with pytest.raises(ValueError, match="Storage size mismatch"):
        load_aceff2_zip_checkpoint(truncated, expected_sha256=None, expected_byte_size=None)


def test_converter_cli_roundtrip(tmp_path: Path) -> None:
    ckpt = tmp_path / "cli.ckpt"
    size, sha = _write_synthetic_ckpt(
        ckpt,
        _minimal_arrays(),
        _base_hyper_parameters(),
    )
    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/convert_aceff2_weights.py",
            "--ckpt",
            str(ckpt),
            "--output",
            str(out_dir),
            "--expected-sha256",
            sha,
            "--expected-byte-size",
            str(size),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(proc.stdout)
    assert manifest["complete"] is True
    loaded = load_mlip_safetensors_package(out_dir)
    assert loaded.config["model"] == "tensornet2"


def _resp_hyper_parameters(**changes: Any) -> dict[str, Any]:
    """Return the released RESP settings with a hidden width of 6."""
    hp: dict[str, Any] = {
        "model": "tensornet2",
        "output_model": "ScalarPlusCoulombZBL",
        "precision": 32,
        "embedding_dimension": 6,
        "num_layers": 2,
        "mp_dim": [4, 2],
        "num_rbf": 5,
        "rbf_type": "expnorm",
        "trainable_rbf": False,
        "activation": "silu",
        "cutoff_lower": 0.0,
        "cutoff_upper": 5.0,
        "max_z": 16,
        "equivariance_invariance_group": "O(3)",
        "q_dim": 1,
        "charge_predict_update_mode": "residual",
        "charge_predict_feature_mode": "X",
        "extra_tensor_embedding": False,
        "atom_filter": -1,
        "box_vecs": None,
        "output_mlp_num_layers": 1,
        "reduce_op": "add",
        "standardize": False,
        "remove_ref_energy": True,
        "check_errors": True,
        "prior_model": [{"Atomref": {"enable": False}}, {"Atomref": {"enable": False}}],
        "prior_args": [{"max_z": 10, "trainable": False, "enable": False}],
    }
    return hp | changes


def _resp_arrays() -> dict[str, np.ndarray]:
    """Return random tensors with the RESP layout, written out by hand."""
    shapes: dict[str, tuple[int, ...]] = {
        "mean": (),
        "std": (),
        "prior_model.0.initial_atomref": (10, 1),
        "prior_model.0.atomref.weight": (10, 1),
        "representation_model.distance.box": (3, 3),
        "representation_model.distance_expansion.means": (5,),
        "representation_model.distance_expansion.betas": (5,),
        "representation_model.tensor_embedding.emb.weight": (16, 6),
        "representation_model.tensor_embedding.init_norm.weight": (6,),
        "representation_model.tensor_embedding.init_norm.bias": (6,),
        "representation_model.out_norm.weight": (18,),
        "representation_model.out_norm.bias": (18,),
    }
    linears: dict[str, tuple[int, int]] = {
        "representation_model.tensor_embedding.emb2": (6, 12),
        "representation_model.tensor_embedding.distance_proj1": (6, 5),
        "representation_model.tensor_embedding.distance_proj2": (6, 5),
        "representation_model.tensor_embedding.distance_proj3": (6, 5),
        "representation_model.tensor_embedding.linears_scalar.0": (12, 6),
        "representation_model.tensor_embedding.linears_scalar.1": (18, 12),
        "representation_model.layers.0.linears_scalar.0": (4, 7),
        "representation_model.layers.0.linears_scalar.1": (8, 4),
        "representation_model.layers.0.linears_scalar.2": (12, 8),
        "representation_model.layers.1.linears_scalar.0": (2, 7),
        "representation_model.layers.1.linears_scalar.1": (4, 2),
        "representation_model.layers.1.linears_scalar.2": (6, 4),
        "representation_model.linear": (6, 18),
        "output_model.output_network.layers.0": (3, 6),
        "output_model.output_network.layers.2": (3, 3),
        "output_model.output_network.layers.4": (1, 3),
    }
    for head in ("charge_predict_0", "charge_predicts.0", "charge_predicts.1"):
        shapes[f"representation_model.{head}.q_norm.weight"] = (6,)
        shapes[f"representation_model.{head}.q_norm.bias"] = (6,)
        linears[f"representation_model.{head}.q_mlp.layers.0"] = (6, 6)
        linears[f"representation_model.{head}.q_mlp.layers.2"] = (6, 6)
        linears[f"representation_model.{head}.q_mlp.layers.4"] = (2, 6)
    for name, shape in linears.items():
        shapes[f"{name}.weight"] = shape
        shapes[f"{name}.bias"] = shape[:1]
    for index in range(3):
        shapes[f"representation_model.tensor_embedding.linears_tensor.{index}.weight"] = (6, 6)
        for layer, width in enumerate((4, 2)):
            prefix = f"representation_model.layers.{layer}.linears_tensor"
            shapes[f"{prefix}.{index}.weight"] = (width, 6)
            shapes[f"{prefix}.{index + 3}.weight"] = (6, width)
    rng = np.random.default_rng(7)
    return {
        f"model.{name}": np.asarray(rng.standard_normal(shape), dtype=np.float32)
        for name, shape in shapes.items()
    }


def test_resp_conversion_keeps_every_tensor_unchanged(tmp_path: Path) -> None:
    arrays = _resp_arrays()
    assert len(arrays) == 83
    ckpt = tmp_path / "resp.ckpt"
    size, sha = _write_synthetic_ckpt(ckpt, arrays, _resp_hyper_parameters())
    manifest = export_mlip_safetensors_package(
        ckpt,
        tmp_path / "out",
        checkpoint="aceff-2-resp-1",
        expected_sha256=sha,
        expected_byte_size=size,
    )
    loaded = load_mlip_safetensors_package(tmp_path / "out")

    assert {f"model.{name}" for name in loaded.weights} == set(arrays)
    for name, array in loaded.weights.items():
        # This includes linears_scalar.1, which AceFF-2.0 reorders when check_errors is set.
        assert np.array(array).tobytes() == arrays[f"model.{name}"].tobytes(), name

    config = loaded.config
    assert config["model"] == manifest["identity"]["model"] == "tensornet2_resp"
    assert config["raw_model"] == "tensornet2"
    assert config["mp_dim"] == [4, 2]
    assert config["mean"] == float(arrays["model.mean"])
    assert config["std"] == float(arrays["model.std"])
    assert config["coulomb_damping_cutoff"] == 4.6
    settings = _resp_hyper_parameters()
    changed = {"model": "tensornet2_resp"}
    for key in settings.keys() - {"check_errors"}:
        assert config[key] == changed.get(key, settings[key]), key
    conversion = config["conversion"]
    assert conversion["converter_schema_version"] == "aceff2-resp-safetensors-v1"
    assert manifest["identity"]["converter_schema_version"] == "aceff2-resp-safetensors-v1"
    assert conversion["check_errors_in_source"] is True
    assert conversion["legacy_layout_remapped"] is False
    assert conversion["renamed_keys"] == {name: name.removeprefix("model.") for name in arrays}
    assert config["source"] == {
        "repo": "Acellera/AceFF-2-RESP-1",
        "filename": "aceff-2-resp-1.ckpt",
        "revision": "a817481a271f45ac7c9aa1848a8eae067aceb95a",
        "byte_size": size,
        "sha256": sha,
    }
    assert not {"q_weights", "coulomb_cutoff", "repulsion"} & set(config)
    # The name in config.json selects the equations. The AceFF-2.0 name must not fit.
    assert TensorNet2Config.from_mapping(config).is_resp
    with pytest.raises(ValueError, match="output_model"):
        TensorNet2Config.from_mapping({**config, "model": "tensornet2"})


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"output_model": "ScalarPlusWeightedCoulomb"}, "requires output_model"),
        ({"q_dim": 2}, "requires q_dim"),
        ({"q_dim": True}, "requires q_dim"),
        ({"precision": 64}, "requires precision"),
        ({"rbf_type": "gauss"}, "requires rbf_type"),
        ({"trainable_rbf": True}, "requires trainable_rbf"),
        ({"activation": "tanh"}, "requires activation"),
        ({"cutoff_lower": 0.5}, "requires cutoff_lower"),
        ({"cutoff_upper": 6.0}, "requires cutoff_upper"),
        ({"equivariance_invariance_group": "SO(3)"}, "requires equivariance_invariance_group"),
        ({"atom_filter": 0}, "requires atom_filter"),
        ({"box_vecs": [[9.0, 0.0, 0.0]]}, "requires box_vecs"),
        ({"reduce_op": "mean"}, "requires reduce_op"),
        ({"standardize": True}, "requires standardize"),
        ({"prior_model": [{"Atomref": {"enable": True}}]}, "requires prior_model"),
        ({"prior_args": [{"max_z": 10, "enable": True}]}, "one disabled entry in prior_args"),
        ({"prior_args": [{"max_z": 10, "enable": False}] * 2}, "one disabled entry in prior_args"),
        ({"charge_predict_update_mode": "replace"}, "requires charge_predict_update_mode"),
        ({"charge_predict_feature_mode": "IAS"}, "requires charge_predict_feature_mode"),
        ({"extra_tensor_embedding": True}, "requires extra_tensor_embedding"),
        ({"mp_dim": 4}, "mp_dim must list"),
        ({"mp_dim": [4]}, "mp_dim must list"),
        ({"mp_dim": [4, 7]}, "mp_dim must list"),
        ({"mp_dim": [2, 4]}, "has shape"),
    ],
)
def test_resp_rejects_other_settings(changes: dict[str, Any], match: str) -> None:
    raw = {"state_dict": _resp_arrays(), "hyper_parameters": _resp_hyper_parameters(**changes)}
    with pytest.raises(ValueError, match=match):
        normalize_aceff2_resp_checkpoint(raw)


def test_resp_requires_every_fixed_setting() -> None:
    settings = _resp_hyper_parameters()
    del settings["box_vecs"]
    with pytest.raises(ValueError, match="requires the setting box_vecs"):
        normalize_aceff2_resp_checkpoint(
            {"state_dict": _resp_arrays(), "hyper_parameters": settings}
        )


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        ("model.representation_model.distance.box", None, "missing required keys"),
        ("model.repulsion.alpha", np.ones(1, np.float32), "unexpected keys"),
        ("representation_model.linear.bias", np.ones(6, np.float32), "unexpected keys"),
        ("model.representation_model.linear.bias", np.ones(5, np.float32), "has shape"),
        ("model.representation_model.linear.bias", np.ones(6, np.float64), "must be float32"),
        ("model.representation_model.linear.bias", np.full(6, np.nan, np.float32), "Non-finite"),
    ],
)
def test_resp_rejects_other_tensors(name: str, value: np.ndarray | None, match: str) -> None:
    arrays = _resp_arrays()
    if value is None:
        del arrays[name]
    else:
        arrays[name] = value
    with pytest.raises(ValueError, match=match):
        normalize_aceff2_resp_checkpoint(
            {"state_dict": arrays, "hyper_parameters": _resp_hyper_parameters()}
        )


def test_checkpoint_selection_is_explicit(tmp_path: Path) -> None:
    resp = tmp_path / "resp.ckpt"
    legacy = tmp_path / "aceff2.ckpt"
    _write_synthetic_ckpt(resp, _resp_arrays(), _resp_hyper_parameters())
    _write_synthetic_ckpt(legacy, _minimal_arrays(), _base_hyper_parameters())
    unpinned: dict[str, Any] = {"expected_sha256": None, "expected_byte_size": None}
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="requires model='tensornet2'"):
        export_mlip_safetensors_package(legacy, output, checkpoint="aceff-2-resp-1", **unpinned)
    with pytest.raises(ValueError, match="q_weights"):
        export_mlip_safetensors_package(resp, output, **unpinned)
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        export_mlip_safetensors_package(resp, output, checkpoint="tensornet2", **unpinned)
    with pytest.raises(ValueError, match="omit compatibility_load"):
        export_mlip_safetensors_package(
            resp, output, checkpoint="aceff-2-resp-1", compatibility_load={}, **unpinned
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("checkpoint", "repo", "filename", "revision", "byte_size", "sha256"),
    [
        (
            "aceff-2.0",
            "Acellera/AceFF-2.0",
            "aceff_v2.0.ckpt",
            "67ad6a3b06ee9b44cfbac3bc32117dd6276e9122",
            12_047_031,
            "877af6bf84cc69d6d5cbd377a61cfc19c45fb87a00583f7c867e2f9d244cc8fd",
        ),
        (
            "aceff-2-resp-1",
            "Acellera/AceFF-2-RESP-1",
            "aceff-2-resp-1.ckpt",
            "a817481a271f45ac7c9aa1848a8eae067aceb95a",
            6_316_859,
            "8d2e8e81a30f9f4d16d0b7a75056a8560f2f22251ffb9ad3ebb0e0544769c155",
        ),
    ],
)
def test_pins_apply_unless_they_are_replaced(
    tmp_path: Path,
    checkpoint: str,
    repo: str,
    filename: str,
    revision: str,
    byte_size: int,
    sha256: str,
) -> None:
    pinned = MLIP_CHECKPOINTS[checkpoint]
    assert (pinned.repo, pinned.filename, pinned.revision) == (repo, filename, revision)
    assert (pinned.byte_size, pinned.sha256) == (byte_size, sha256)

    main = runpy.run_path("scripts/convert_aceff2_weights.py")["main"]
    wrong_size, wrong_content = tmp_path / "size.ckpt", tmp_path / "content.ckpt"
    wrong_size.write_bytes(b"x")
    with wrong_content.open("wb") as stream:
        stream.truncate(byte_size)
    output = tmp_path / "out"
    for source, match in ((wrong_size, f"expected {byte_size}, got 1"), (wrong_content, sha256)):
        with pytest.raises(ValueError, match=match):
            export_mlip_safetensors_package(source, output, checkpoint=checkpoint)
        with pytest.raises(ValueError, match=match):
            main(["--model", checkpoint, "--ckpt", str(source), "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("checkpoint", [None, "aceff-2-resp-1"])
def test_cli_records_the_selected_source(tmp_path: Path, checkpoint: str | None) -> None:
    main = runpy.run_path("scripts/convert_aceff2_weights.py")["main"]
    ckpt, output = tmp_path / "in.ckpt", tmp_path / "out"
    if checkpoint is None:
        size, sha = _write_synthetic_ckpt(ckpt, _minimal_arrays(), _base_hyper_parameters())
    else:
        size, sha = _write_synthetic_ckpt(ckpt, _resp_arrays(), _resp_hyper_parameters())
    selected = [] if checkpoint is None else ["--model", checkpoint]
    checks = ["--expected-sha256", sha, "--expected-byte-size", str(size)]
    assert main([*selected, "--ckpt", str(ckpt), "--output", str(output), *checks]) == 0
    pinned = MLIP_CHECKPOINTS[checkpoint or "aceff-2.0"]
    source = load_mlip_safetensors_package(output).config["source"]
    assert (source["repo"], source["filename"]) == (pinned.repo, pinned.filename)
    assert source["revision"] == pinned.revision
    assert (source["byte_size"], source["sha256"]) == (size, sha)

    replaced = tmp_path / "replaced"
    arguments = [*selected, "--ckpt", str(ckpt), "--output", str(replaced), *checks]
    assert main([*arguments, "--source-revision", "local"]) == 0
    source = load_mlip_safetensors_package(replaced).config["source"]
    assert (source["repo"], source["revision"]) == (pinned.repo, "local")


@pytest.mark.data
@pytest.mark.parametrize(
    ("checkpoint", "folder"), [("aceff-2.0", "aceff_2_0"), ("aceff-2-resp-1", "aceff_2_resp_1")]
)
def test_installed_package_matches_a_fresh_conversion(
    tmp_path: Path, checkpoint: str, folder: str
) -> None:
    root = Path(__file__).resolve().parents[1] / "results" / "models" / folder
    pinned = MLIP_CHECKPOINTS[checkpoint]
    ckpt = root / "original" / pinned.filename
    if not ckpt.is_file() or not (root / "mlx-fp32").is_dir():
        pytest.skip(f"{checkpoint} is not installed under results/models/{folder}")
    export_mlip_safetensors_package(ckpt, tmp_path / "out", checkpoint=checkpoint)
    fresh = load_mlip_safetensors_package(tmp_path / "out")
    installed = load_mlip_safetensors_package(root / "mlx-fp32")
    assert fresh.config == installed.config
    assert fresh.weights.keys() == installed.weights.keys()
    for name, array in fresh.weights.items():
        assert np.array_equal(np.array(array), np.array(installed.weights[name])), name

    if checkpoint == "aceff-2-resp-1":
        source = load_aceff2_zip_checkpoint(
            ckpt, expected_sha256=pinned.sha256, expected_byte_size=pinned.byte_size
        )["state_dict"]
        assert len(source) == len(fresh.weights) == 83
        assert sum(array.size for array in source.values()) == 517_306
        for name, array in fresh.weights.items():
            assert np.array(array).tobytes() == np.asarray(source[f"model.{name}"]).tobytes(), name
        assert fresh.config["mp_dim"] == [64, 32]
