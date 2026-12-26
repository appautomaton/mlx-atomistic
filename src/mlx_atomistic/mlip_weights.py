"""Safe weight conversion and runtime loading for MLX MLIP packages.

Runtime loading reads only checksummed ``model.safetensors`` and ``config.json``
generations via native MLX APIs. It never imports or invokes ``zipfile``,
``pickle``, or ``torch``.

Offline conversion supports the pinned checkpoints in ``MLIP_CHECKPOINTS``, which are
AceFF-2.0 and AceFF-2-RESP-1. It uses a narrow, non-executing tensor reader that
enforces byte-size and SHA-256 pinning before opening the ZIP archive, hardens ZIP
member checks, pre-flights pickle opcodes with ``pickletools.genops``, and restricts
unpickling to explicit container, storage, and tensor reconstruction tokens.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import stat
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import (
    ArtifactIntegrityError,
    AtomicGeneration,
    confined_path,
    inspect_generation,
)

ACEFF2_CHECKPOINT_REPO = "Acellera/AceFF-2.0"
ACEFF2_CHECKPOINT_FILENAME = "aceff_v2.0.ckpt"
ACEFF2_CHECKPOINT_REVISION = "67ad6a3b06ee9b44cfbac3bc32117dd6276e9122"
ACEFF2_CHECKPOINT_BYTE_SIZE = 12_047_031
ACEFF2_CHECKPOINT_SHA256 = "877af6bf84cc69d6d5cbd377a61cfc19c45fb87a00583f7c867e2f9d244cc8fd"

MLIP_ARTIFACT_KIND = "mlx_atomistic.mlip_package"
MLIP_PACKAGE_SCHEMA_VERSION = "mlx-atomistic.mlip-package.v1"
CONVERTER_SCHEMA_VERSION = "aceff2-safetensors-v1"

SUPPORTED_ELEMENTS: tuple[int, ...] = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
SUPPORTED_TOTAL_CHARGES: tuple[int, ...] = (-2, -1, 0, 1, 2)
COULOMB_DAMPING_CUTOFF = 4.6
RESP_CONVERTER_SCHEMA_VERSION = "aceff2-resp-safetensors-v1"

_MAX_ZIP_ENTRIES = 1024
_MAX_SINGLE_ENTRY_BYTES = 256 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
_MAX_PICKLE_BYTES = 16 * 1024 * 1024
_MAX_COMPRESSION_RATIO = 100.0
_MAX_PICKLE_OPCODES = 500_000
_MAX_PICKLE_PROTOCOL = 5
_MAX_TENSOR_NUMEL = 64 * 1024 * 1024
_MAX_STORAGE_BYTES = 256 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024

_STORAGE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_LEGACY_OUTPUT_RE = re.compile(r"^output_model\.output_network\.([02])\.(weight|bias)$")
_PRIOR_KEY_RE = re.compile(r"^prior_model\.\d+\.[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$")
_REPULSION_KEY_RE = re.compile(r"^repulsion\.[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$")

# Stands for the size and digest pinned for the selected checkpoint.
_PINNED = object()

# The settings of AceFF-2-RESP-1 that select its equations. A checkpoint with another
# value needs a different forward pass. The released code never reads the two charge
# modes, so only their stored values are known to work.
_RESP_FIXED_SETTINGS: dict[str, Any] = {
    "model": "tensornet2",
    "output_model": "ScalarPlusCoulombZBL",
    "precision": 32,
    "rbf_type": "expnorm",
    "trainable_rbf": False,
    "activation": "silu",
    "cutoff_lower": 0.0,
    "cutoff_upper": 5.0,
    "equivariance_invariance_group": "O(3)",
    "q_dim": 1,
    "charge_predict_update_mode": "residual",
    "charge_predict_feature_mode": "X",
    "extra_tensor_embedding": False,
    "atom_filter": -1,
    "box_vecs": None,
    "reduce_op": "add",
    "standardize": False,
    "prior_model": [{"Atomref": {"enable": False}}, {"Atomref": {"enable": False}}],
}

_MODEL_ALIASES: dict[str, str] = {
    "tensornet2": "tensornet2",
    "tensornetv2_alt": "tensornet2",
    "tensornet-nqe": "tensornet2",
}

_REMIX_KEYS: tuple[str, ...] = (
    "representation_model.tensor_embedding.linears_scalar.1.weight",
    "representation_model.tensor_embedding.linears_scalar.1.bias",
)

_BANNED_PICKLE_OPCODES: frozenset[str] = frozenset(
    {"EXT1", "EXT2", "EXT4", "INST", "OBJ"}
)

_NON_PAYLOAD_PREFIXES: tuple[str, ...] = (
    "pytorch_lightning.",
    "lightning.",
    "lightning_fabric.",
    "torch.optim.",
    "torch.nn.modules.",
    "torchmetrics.",
)

_REQUIRED_HPARAM_KEYS: tuple[str, ...] = (
    "model",
    "embedding_dimension",
    "num_layers",
    "num_rbf",
    "rbf_type",
    "activation",
    "cutoff_lower",
    "cutoff_upper",
    "max_z",
    "q_dim",
    "output_model",
    "output_mlp_num_layers",
    "q_weights",
)

_OPTIONAL_HPARAM_KEYS: tuple[str, ...] = (
    "precision",
    "trainable_rbf",
    "equivariance_invariance_group",
    "reduce_op",
    "coulomb_cutoff",
    "coulomb_epsilon_solvent",
    "standardize",
    "remove_ref_energy",
    "prior_model",
    "prior_args",
    "repulsion",
    "check_errors",
)


@dataclass(frozen=True)
class MLIPCheckpoint:
    """One pinned upstream checkpoint and the architecture it contains.

    Attributes:
        architecture: Model name written to ``config.json``. The RESP checkpoint
            stores ``"tensornet2"`` as its own model name, so the file cannot select
            its architecture.
        repo: Hugging Face repository.
        filename: File name in the repository.
        revision: Full commit hash of the repository.
        byte_size: Exact file size in bytes.
        sha256: SHA-256 hex digest of the file.
    """

    architecture: str
    repo: str
    filename: str
    revision: str
    byte_size: int
    sha256: str


MLIP_CHECKPOINTS: dict[str, MLIPCheckpoint] = {
    "aceff-2.0": MLIPCheckpoint(
        architecture="tensornet2",
        repo=ACEFF2_CHECKPOINT_REPO,
        filename=ACEFF2_CHECKPOINT_FILENAME,
        revision=ACEFF2_CHECKPOINT_REVISION,
        byte_size=ACEFF2_CHECKPOINT_BYTE_SIZE,
        sha256=ACEFF2_CHECKPOINT_SHA256,
    ),
    "aceff-2-resp-1": MLIPCheckpoint(
        architecture="tensornet2_resp",
        repo="Acellera/AceFF-2-RESP-1",
        filename="aceff-2-resp-1.ckpt",
        revision="a817481a271f45ac7c9aa1848a8eae067aceb95a",
        byte_size=6_316_859,
        sha256="8d2e8e81a30f9f4d16d0b7a75056a8560f2f22251ffb9ad3ebb0e0544769c155",
    ),
}


@dataclass(frozen=True)
class LoadedMLIPPackage:
    """Validated MLX MLIP package loaded from a safetensors generation.

    Attributes:
        config: Parsed ``config.json`` metadata dictionary.
        weights: Mapping from canonical parameter name to MLX array.
        manifest: Verified ``artifact-manifest.json`` dictionary.
        package_dir: Resolved directory containing the package generation.
    """

    config: dict[str, Any]
    weights: dict[str, mx.array]
    manifest: dict[str, Any]
    package_dir: Path


@dataclass(frozen=True)
class _StorageToken:
    name: str
    kind: str
    itemsize: int
    dtype_code: str


_STORAGE_TOKENS: dict[str, _StorageToken] = {
    "FloatStorage": _StorageToken("FloatStorage", "float32", 4, "f4"),
    "DoubleStorage": _StorageToken("DoubleStorage", "float64", 8, "f8"),
    "HalfStorage": _StorageToken("HalfStorage", "float16", 2, "f2"),
    "BFloat16Storage": _StorageToken("BFloat16Storage", "bfloat16", 2, "u2"),
    "LongStorage": _StorageToken("LongStorage", "int64", 8, "i8"),
    "IntStorage": _StorageToken("IntStorage", "int32", 4, "i4"),
    "ShortStorage": _StorageToken("ShortStorage", "int16", 2, "i2"),
    "CharStorage": _StorageToken("CharStorage", "int8", 1, "i1"),
    "ByteStorage": _StorageToken("ByteStorage", "uint8", 1, "u1"),
    "BoolStorage": _StorageToken("BoolStorage", "bool", 1, "?"),
    "UntypedStorage": _StorageToken("UntypedStorage", "untyped", 1, "u1"),
}


class _NamespaceStub:
    """Inert stand-in for ``argparse.Namespace`` during safe unpickling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args
        self.__dict__.update(kwargs)

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _AttributeDict(dict[str, Any]):
    """Inert stand-in for Lightning ``AttributeDict``."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class _OpaqueStub:
    """Inert sentinel for non-payload Lightning training state."""

    def __new__(cls, *args: Any, **kwargs: Any) -> _OpaqueStub:
        del args, kwargs
        return object.__new__(cls)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def __call__(self, *args: Any, **kwargs: Any) -> _OpaqueStub:
        del args, kwargs
        return self

    def __setstate__(self, state: Any) -> None:
        del state

    def __repr__(self) -> str:
        return f"<_OpaqueStub {type(self).__name__}>"


def _opaque_stub_type(module: str, name: str) -> type[_OpaqueStub]:
    label = f"{module}.{name}"
    return type(
        "_OpaqueStubType",
        (_OpaqueStub,),
        {"__repr__": lambda _self: f"<_OpaqueStub {label}>"},
    )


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


def _rebuild_tensor_v2(
    storage: Any,
    offset: Any,
    size: Any,
    stride: Any,
    requires_grad: Any,
    backward_hooks: Any,
) -> _TensorSpec:
    if not isinstance(storage, _StorageRef):
        raise ValueError(f"Expected storage reference in _rebuild_tensor_v2, got {type(storage)}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"Invalid tensor storage offset: {offset!r}")
    if not isinstance(size, (tuple, list)) or not all(
        isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in size
    ):
        raise ValueError(f"Invalid tensor size: {size!r}")
    if not isinstance(stride, (tuple, list)) or len(stride) != len(size) or not all(
        isinstance(step, int) and not isinstance(step, bool) for step in stride
    ):
        raise ValueError(f"Invalid tensor stride: {stride!r}")
    size_tuple = tuple(int(dim) for dim in size)
    stride_tuple = tuple(int(step) for step in stride)
    numel = 1
    for dim in size_tuple:
        numel *= dim
        if numel > _MAX_TENSOR_NUMEL:
            raise ValueError(f"Tensor exceeds maximum allowed element count: {size_tuple}")
    return _TensorSpec(
        storage=storage,
        offset=offset,
        size=size_tuple,
        stride=stride_tuple,
        requires_grad=bool(requires_grad),
        backward_hooks=backward_hooks,
    )


def _rebuild_parameter(
    data: Any,
    requires_grad: Any,
    backward_hooks: Any,
) -> Any:
    del requires_grad, backward_hooks
    return data


def _resolve_allowed_global(
    module: str, name: str, inert_types: Mapping[tuple[str, str], type] | None = None
) -> Any:
    import pickle

    pair = (module, name)
    if inert_types is not None and pair in inert_types:
        return inert_types[pair]
    if pair == ("collections", "OrderedDict"):
        return OrderedDict
    if pair == ("builtins", "dict"):
        return dict
    if pair == ("builtins", "list"):
        return list
    if pair == ("builtins", "tuple"):
        return tuple
    if pair == ("builtins", "set"):
        return set
    if pair == ("builtins", "frozenset"):
        return frozenset
    if pair == ("builtins", "slice"):
        return slice
    if pair == ("argparse", "Namespace"):
        return _NamespaceStub
    if pair in {
        ("lightning_fabric.utilities.data", "AttributeDict"),
        ("pytorch_lightning.utilities.parsing", "AttributeDict"),
        ("lightning.fabric.utilities.data", "AttributeDict"),
    }:
        return _AttributeDict
    if pair == ("torch._utils", "_rebuild_tensor_v2"):
        return _rebuild_tensor_v2
    if pair == ("torch._utils", "_rebuild_parameter"):
        return _rebuild_parameter
    if pair == ("torch", "Size"):
        return tuple
    if pair == ("torch", "device"):
        return _opaque_stub_type(module, name)
    if module == "torch" and name in _STORAGE_TOKENS:
        return _STORAGE_TOKENS[name]
    if module == "torch.storage" and name == "UntypedStorage":
        return _STORAGE_TOKENS["UntypedStorage"]
    if any(module.startswith(prefix) or f"{module}." == prefix for prefix in _NON_PAYLOAD_PREFIXES):
        return _opaque_stub_type(module, name)
    raise pickle.UnpicklingError(f"Disallowed pickle global: {module}.{name}")


def _preflight_pickle(
    payload: bytes, inert_types: Mapping[tuple[str, str], type] | None = None
) -> None:
    import pickletools

    if len(payload) > _MAX_PICKLE_BYTES:
        raise ValueError(f"Pickle payload exceeds {_MAX_PICKLE_BYTES} bytes: {len(payload)}")
    opcode_count = 0
    stop_count = 0
    last_op_name = ""
    last_stop_pos = -1
    try:
        for opcode, arg, pos in pickletools.genops(payload):
            opcode_count += 1
            if opcode_count > _MAX_PICKLE_OPCODES:
                raise ValueError(f"Pickle opcode count exceeds {_MAX_PICKLE_OPCODES}")
            name = opcode.name
            if name in _BANNED_PICKLE_OPCODES:
                raise ValueError(f"Banned pickle opcode detected: {name}")
            if name == "PROTO" and isinstance(arg, int) and arg > _MAX_PICKLE_PROTOCOL:
                raise ValueError(f"Unsupported pickle protocol: {arg}")
            if name == "GLOBAL":
                if not isinstance(arg, str) or " " not in arg:
                    raise ValueError(f"Malformed GLOBAL opcode operand: {arg!r}")
                module, attr = arg.split(" ", 1)
                _resolve_allowed_global(module, attr, inert_types)
            if name == "STOP":
                stop_count += 1
                last_stop_pos = -1 if pos is None else pos
            last_op_name = name
    except Exception as error:
        if isinstance(error, ValueError):
            raise
        raise ValueError(f"Malformed pickle stream: {error}") from error
    if stop_count != 1 or last_op_name != "STOP" or last_stop_pos + 1 != len(payload):
        raise ValueError(
            f"Pickle stream must end with exactly one STOP opcode (found {stop_count})"
        )


def _make_unpickler(
    payload: bytes, inert_types: Mapping[tuple[str, str], type] | None = None
) -> Any:
    import pickle

    class _AllowlistUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            return _resolve_allowed_global(module, name, inert_types)

        def persistent_load(self, pid: Any) -> _StorageRef:
            if not isinstance(pid, tuple) or len(pid) != 5:
                raise pickle.UnpicklingError(f"Invalid persistent_load tuple: {pid!r}")
            tag, storage_type, key, location, numel = pid
            if tag != "storage":
                raise pickle.UnpicklingError(f"Unsupported persistent_load tag: {tag!r}")
            if not isinstance(storage_type, _StorageToken):
                raise pickle.UnpicklingError(f"Disallowed storage token: {storage_type!r}")
            if not isinstance(key, str) or not _STORAGE_KEY_RE.fullmatch(key):
                raise pickle.UnpicklingError(f"Invalid storage key: {key!r}")
            if location is not None and not isinstance(location, (str, dict)):
                raise pickle.UnpicklingError(f"Invalid storage location: {location!r}")
            if isinstance(numel, bool) or not isinstance(numel, int) or numel < 0:
                raise pickle.UnpicklingError(f"Invalid storage element count: {numel!r}")
            if numel > _MAX_TENSOR_NUMEL:
                raise pickle.UnpicklingError(f"Storage exceeds element limit: {numel}")
            if numel * storage_type.itemsize > _MAX_STORAGE_BYTES:
                raise pickle.UnpicklingError(
                    f"Storage exceeds byte limit: {numel * storage_type.itemsize}"
                )
            return _StorageRef(token=storage_type, key=key, location=location, numel=numel)

    return _AllowlistUnpickler(io.BytesIO(payload))


def _validate_and_hash_open_file(
    handle: Any,
    *,
    expected_sha256: str | None,
    expected_byte_size: int | None,
    source_path: Path,
) -> tuple[int, str]:
    file_stat = os.fstat(handle.fileno())
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError(f"Checkpoint path must be a regular file: {source_path}")
    actual_size = file_stat.st_size
    if expected_byte_size is not None and actual_size != expected_byte_size:
        raise ValueError(
            f"Checkpoint byte size mismatch for {source_path}: "
            f"expected {expected_byte_size}, got {actual_size}"
        )
    digest = hashlib.sha256()
    bytes_read = 0
    while True:
        chunk = handle.read(_HASH_CHUNK_BYTES)
        if not chunk:
            break
        bytes_read += len(chunk)
        if expected_byte_size is not None and bytes_read > expected_byte_size:
            raise ValueError(
                f"Checkpoint exceeded expected byte size {expected_byte_size}: {source_path}"
            )
        digest.update(chunk)
    if expected_byte_size is not None and bytes_read != expected_byte_size:
        raise ValueError(
            f"Checkpoint byte size mismatch after read for {source_path}: "
            f"expected {expected_byte_size}, got {bytes_read}"
        )
    observed_sha256 = digest.hexdigest()
    if expected_sha256 is not None:
        normalized_expected = expected_sha256.strip().lower()
        if observed_sha256 != normalized_expected:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {source_path}: "
                f"expected {normalized_expected}, got {observed_sha256}"
            )
    handle.seek(0)
    return bytes_read, observed_sha256


def _validate_zip_member_name(name: str) -> PurePosixPath:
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


def _read_bounded_zip_entry(zf: Any, info: Any, max_bytes: int) -> bytes:
    with zf.open(info, "r") as member:
        data = member.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"ZIP entry {info.filename!r} exceeds size limit {max_bytes}")
    return data


def _as_contiguous_array(
    array: np.ndarray,
    *,
    dtype: np.dtype[Any] | type[Any] | None = None,
) -> np.ndarray:
    if dtype is None:
        return np.array(array, copy=True, order="C")
    return np.array(array, dtype=dtype, copy=True, order="C")


def _materialize_tensor(
    spec: _TensorSpec,
    zf: Any,
    entry_map: Mapping[str, Any],
    prefix: str,
    byteorder: str,
) -> tuple[np.ndarray, bool]:
    ref = spec.storage
    token = ref.token
    entry_name = f"{prefix}/data/{ref.key}"
    info = entry_map.get(entry_name)
    if info is None:
        raise ValueError(f"Missing tensor storage entry in checkpoint: {entry_name}")
    expected_bytes = ref.numel * token.itemsize
    if expected_bytes > _MAX_STORAGE_BYTES:
        raise ValueError(f"Tensor storage entry {entry_name} exceeds {_MAX_STORAGE_BYTES} bytes")
    if info.file_size != expected_bytes:
        raise ValueError(
            f"Storage size mismatch for {entry_name}: "
            f"declared {ref.numel} * {token.itemsize} = {expected_bytes} bytes, "
            f"ZIP entry has {info.file_size}"
        )

    is_empty = any(dim == 0 for dim in spec.size)
    if is_empty:
        if spec.offset > ref.numel:
            raise ValueError(
                f"Empty tensor offset {spec.offset} exceeds storage length {ref.numel}"
            )
        native_dtype = np.dtype(token.dtype_code)
        return np.zeros(spec.size, dtype=native_dtype), token.kind == "bfloat16"

    min_idx = spec.offset
    max_idx = spec.offset
    for dim, step in zip(spec.size, spec.stride, strict=True):
        delta = (dim - 1) * step
        if delta < 0:
            min_idx += delta
        else:
            max_idx += delta
    if min_idx < 0 or max_idx >= ref.numel:
        raise ValueError(
            f"Tensor view bounds [{min_idx}, {max_idx}] out of range for "
            f"storage length {ref.numel} (key={ref.key})"
        )

    raw_bytes = _read_bounded_zip_entry(zf, info, expected_bytes)
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"Truncated storage entry {entry_name}: expected {expected_bytes}, got {len(raw_bytes)}"
        )

    if token.itemsize == 1:
        source_dtype = np.dtype(token.dtype_code)
    else:
        endian = "<" if byteorder == "little" else ">"
        source_dtype = np.dtype(f"{endian}{token.dtype_code}")
    native_dtype = np.dtype(token.dtype_code)
    base = np.frombuffer(raw_bytes, dtype=source_dtype)
    byte_strides = tuple(step * token.itemsize for step in spec.stride)
    view = np.lib.stride_tricks.as_strided(
        base[spec.offset :],
        shape=spec.size,
        strides=byte_strides,
    )
    array = _as_contiguous_array(view, dtype=native_dtype)
    return array, token.kind == "bfloat16"


def _assert_no_opaque_stubs(value: Any, path: str, _seen: set[int] | None = None) -> None:
    if _seen is None:
        _seen = set()
    if isinstance(value, _OpaqueStub):
        raise ValueError(f"Disallowed opaque stub found at {path}: {value!r}")
    if isinstance(value, (dict, OrderedDict)):
        obj_id = id(value)
        if obj_id in _seen:
            return
        _seen.add(obj_id)
        for key, item in value.items():
            _assert_no_opaque_stubs(key, f"{path}.<key:{key!r}>", _seen)
            _assert_no_opaque_stubs(item, f"{path}.{key}", _seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        obj_id = id(value)
        if obj_id in _seen:
            return
        _seen.add(obj_id)
        for idx, item in enumerate(value):
            _assert_no_opaque_stubs(item, f"{path}[{idx}]", _seen)


@dataclass(frozen=True)
class _TorchArchive:
    """Decoded metadata of an open PyTorch ZIP checkpoint, with access to its tensors."""

    root: dict[str, Any]
    byteorder: str
    byte_size: int
    sha256: str
    zip_file: Any
    entries: Mapping[str, Any]
    prefix: str

    def read_tensor(self, spec: _TensorSpec) -> tuple[np.ndarray, bool]:
        """Return the array and whether its elements are ``bfloat16`` bit patterns."""
        return _materialize_tensor(spec, self.zip_file, self.entries, self.prefix, self.byteorder)


@contextmanager
def _open_torch_archive(
    path: str | Path,
    *,
    expected_sha256: str | None,
    expected_byte_size: int | None,
    inert_types: Mapping[tuple[str, str], type] | None = None,
) -> Iterator[_TorchArchive]:
    """Verify a PyTorch ZIP checkpoint and decode its metadata without running its code.

    The size and digest are checked before the ZIP archive is opened. ``inert_types`` maps
    extra pickle globals to classes that only record their arguments.
    """
    import zipfile

    source_path = Path(path)
    with source_path.open("rb") as handle:
        byte_size, sha256 = _validate_and_hash_open_file(
            handle,
            expected_sha256=expected_sha256,
            expected_byte_size=expected_byte_size,
            source_path=source_path,
        )
        try:
            zf = zipfile.ZipFile(handle, "r")
        except zipfile.BadZipFile as error:
            raise ValueError(f"Checkpoint is not a valid ZIP archive: {source_path}") from error

        with zf:
            infos = zf.infolist()
            if not infos:
                raise ValueError("Checkpoint ZIP archive is empty")
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise ValueError(
                    f"Checkpoint ZIP entry count {len(infos)} exceeds limit {_MAX_ZIP_ENTRIES}"
                )

            seen_names: set[str] = set()
            prefixes: set[str] = set()
            entry_map: dict[str, Any] = {}
            total_uncompressed = 0

            for info in infos:
                if info.filename in seen_names:
                    raise ValueError(f"Duplicate ZIP entry detected: {info.filename!r}")
                seen_names.add(info.filename)
                if info.flag_bits & 0x1:
                    raise ValueError(f"Encrypted ZIP entry rejected: {info.filename!r}")
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise ValueError(f"ZIP symlink entry rejected: {info.filename!r}")
                logical = _validate_zip_member_name(info.filename)
                prefixes.add(logical.parts[0])
                if info.is_dir():
                    continue
                if info.file_size < 0 or info.file_size > _MAX_SINGLE_ENTRY_BYTES:
                    raise ValueError(
                        f"ZIP entry {info.filename!r} exceeds size limit: {info.file_size}"
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        f"Total uncompressed ZIP size exceeds {_MAX_TOTAL_UNCOMPRESSED_BYTES}"
                    )
                if info.file_size > 0:
                    if info.compress_size <= 0:
                        raise ValueError(
                            f"Invalid zero compressed size for ZIP entry {info.filename!r}"
                        )
                    if (
                        info.file_size > 1024
                        and (info.file_size / info.compress_size) > _MAX_COMPRESSION_RATIO
                    ):
                        raise ValueError(
                            f"ZIP entry {info.filename!r} exceeds compression ratio limit "
                            f"({_MAX_COMPRESSION_RATIO})"
                        )
                entry_map[logical.as_posix()] = info

            if len(prefixes) != 1:
                raise ValueError(
                    "Checkpoint ZIP must have exactly one top-level prefix, "
                    f"found {sorted(prefixes)}"
                )
            prefix = next(iter(prefixes))
            pkl_name = f"{prefix}/data.pkl"
            byteorder_name = f"{prefix}/byteorder"
            if pkl_name not in entry_map:
                raise ValueError(f"Checkpoint ZIP missing required entry: {pkl_name}")
            if byteorder_name not in entry_map:
                raise ValueError(f"Checkpoint ZIP missing required entry: {byteorder_name}")

            byteorder_raw = _read_bounded_zip_entry(zf, entry_map[byteorder_name], 16)
            byteorder = byteorder_raw.decode("ascii", errors="strict").strip()
            if byteorder not in {"little", "big"}:
                raise ValueError(f"Unsupported checkpoint byteorder: {byteorder!r}")

            pkl_bytes = _read_bounded_zip_entry(zf, entry_map[pkl_name], _MAX_PICKLE_BYTES)
            _preflight_pickle(pkl_bytes, inert_types)
            raw = _make_unpickler(pkl_bytes, inert_types).load()
            if not isinstance(raw, dict):
                raise ValueError(f"Checkpoint root object must be a dict, got {type(raw)}")
            yield _TorchArchive(
                root=raw,
                byteorder=byteorder,
                byte_size=byte_size,
                sha256=sha256,
                zip_file=zf,
                entries=entry_map,
                prefix=prefix,
            )


def load_aceff2_zip_checkpoint(
    path: str | Path,
    *,
    expected_sha256: str | None = ACEFF2_CHECKPOINT_SHA256,
    expected_byte_size: int | None = ACEFF2_CHECKPOINT_BYTE_SIZE,
) -> dict[str, Any]:
    """Read an AceFF PyTorch ZIP checkpoint without Torch or arbitrary pickle.

    Verifies exact byte size and SHA-256 on the opened file handle before
    opening it as a ZIP archive. Enforces hardened ZIP checks, runs a
    ``pickletools.genops`` pre-flight pass, and unpickles with an allowlist-only
    unpickler. Materializes ``state_dict`` tensors as contiguous native-endian
    NumPy arrays (storing ``BFloat16Storage`` elements as ``uint16`` bit patterns
    and recording their keys under ``_bfloat16_keys``).

    Args:
        path: Path to the checkpoint file.
        expected_sha256: Expected SHA-256 hex digest. Defaults to the pinned
            AceFF-2.0 checkpoint digest. For AceFF-2-RESP-1 pass the value in
            ``MLIP_CHECKPOINTS``. Pass ``None`` only for synthetic tests.
        expected_byte_size: Expected exact file size in bytes. Defaults to the
            pinned AceFF-2.0 checkpoint size, with the same rule for AceFF-2-RESP-1.
            Pass ``None`` only for synthetic tests.

    Returns:
        Dictionary containing ``state_dict`` (NumPy arrays), ``hyper_parameters``,
        ``byteorder``, ``_bfloat16_keys``, and ``_source``.

    Raises:
        ValueError: If integrity, ZIP safety, pickle safety, or tensor bounds
            validation fails.
    """
    with _open_torch_archive(
        path, expected_sha256=expected_sha256, expected_byte_size=expected_byte_size
    ) as archive:
        raw = archive.root
        if "state_dict" not in raw or not isinstance(raw["state_dict"], (dict, OrderedDict)):
            raise ValueError("Checkpoint missing valid state_dict mapping")
        if "hyper_parameters" not in raw or not isinstance(
            raw["hyper_parameters"], (dict, OrderedDict)
        ):
            raise ValueError("Checkpoint missing valid hyper_parameters mapping")

        _assert_no_opaque_stubs(raw["state_dict"], "state_dict")
        hp = raw["hyper_parameters"]
        for key in _REQUIRED_HPARAM_KEYS:
            if key in hp:
                _assert_no_opaque_stubs(hp[key], f"hyper_parameters.{key}")
        for key in _OPTIONAL_HPARAM_KEYS:
            if key in hp:
                _assert_no_opaque_stubs(hp[key], f"hyper_parameters.{key}")

        specs = [spec for spec in raw["state_dict"].values() if isinstance(spec, _TensorSpec)]
        # Views can expand a small storage into a much larger contiguous tensor.
        # Materialization holds all outputs plus one raw storage read.
        output_bytes = sum(math.prod(spec.size) * spec.storage.token.itemsize for spec in specs)
        staging_bytes = max(
            (spec.storage.numel * spec.storage.token.itemsize for spec in specs), default=0
        )
        _admission.admit(additional_bytes=output_bytes + staging_bytes)

        materialized: dict[str, np.ndarray] = {}
        bfloat16_keys: list[str] = []
        for key, value in raw["state_dict"].items():
            if not isinstance(key, str):
                raise ValueError(f"state_dict key must be str, got {type(key)}")
            if not isinstance(value, _TensorSpec):
                raise ValueError(
                    f"state_dict entry {key!r} is not a tensor spec (got {type(value)})"
                )
            arr, is_bf16 = archive.read_tensor(value)
            materialized[key] = arr
            if is_bf16:
                bfloat16_keys.append(key)

    return {
        "state_dict": materialized,
        "hyper_parameters": dict(raw["hyper_parameters"]),
        "byteorder": archive.byteorder,
        "_bfloat16_keys": sorted(bfloat16_keys),
        "_source": {
            "byte_size": archive.byte_size,
            "sha256": archive.sha256,
        },
    }


def _remix_linear(array: np.ndarray, key: str) -> np.ndarray:
    """Remap ``linears_scalar.1`` from interleaved ``(a//3, 3)`` to split ``(3, a//3)`` layout."""
    if array.ndim == 2:
        a, b = array.shape
        if a % 3 != 0:
            raise ValueError(
                f"Cannot apply remix_linear to {key}: first dimension {a} is not divisible by 3"
            )
        return np.ascontiguousarray(array.reshape(a // 3, 3, b).transpose(1, 0, 2).reshape(a, b))
    if array.ndim == 1:
        (a,) = array.shape
        if a % 3 != 0:
            raise ValueError(
                f"Cannot apply remix_linear to {key}: dimension {a} is not divisible by 3"
            )
        return np.ascontiguousarray(array.reshape(a // 3, 3).transpose(1, 0).reshape(a))
    raise ValueError(f"Unexpected rank for remix_linear on {key}: shape={array.shape}")


def _expected_core_keys(
    *,
    num_layers: int,
    output_model: str,
    output_mlp_num_layers: int,
) -> set[str]:
    if num_layers < 0:
        raise ValueError(f"num_layers must be non-negative, got {num_layers}")
    if output_mlp_num_layers < 0:
        raise ValueError(f"output_mlp_num_layers must be non-negative, got {output_mlp_num_layers}")
    keys = {
        "mean",
        "std",
        "representation_model.distance.box",
        "representation_model.distance_expansion.means",
        "representation_model.distance_expansion.betas",
        "representation_model.tensor_embedding.distance_proj1.weight",
        "representation_model.tensor_embedding.distance_proj1.bias",
        "representation_model.tensor_embedding.distance_proj2.weight",
        "representation_model.tensor_embedding.distance_proj2.bias",
        "representation_model.tensor_embedding.distance_proj3.weight",
        "representation_model.tensor_embedding.distance_proj3.bias",
        "representation_model.tensor_embedding.emb.weight",
        "representation_model.tensor_embedding.emb2.weight",
        "representation_model.tensor_embedding.emb2.bias",
        "representation_model.tensor_embedding.linears_tensor.0.weight",
        "representation_model.tensor_embedding.linears_tensor.1.weight",
        "representation_model.tensor_embedding.linears_tensor.2.weight",
        "representation_model.tensor_embedding.linears_scalar.0.weight",
        "representation_model.tensor_embedding.linears_scalar.0.bias",
        "representation_model.tensor_embedding.linears_scalar.1.weight",
        "representation_model.tensor_embedding.linears_scalar.1.bias",
        "representation_model.tensor_embedding.init_norm.weight",
        "representation_model.tensor_embedding.init_norm.bias",
        "representation_model.charge_predict_0.q_norm.weight",
        "representation_model.charge_predict_0.q_norm.bias",
        "representation_model.charge_predict_0.q_mlp.layers.0.weight",
        "representation_model.charge_predict_0.q_mlp.layers.0.bias",
        "representation_model.charge_predict_0.q_mlp.layers.2.weight",
        "representation_model.charge_predict_0.q_mlp.layers.2.bias",
        "representation_model.charge_predict_0.q_mlp.layers.4.weight",
        "representation_model.charge_predict_0.q_mlp.layers.4.bias",
        "representation_model.linear.weight",
        "representation_model.linear.bias",
        "representation_model.out_norm.weight",
        "representation_model.out_norm.bias",
    }
    for layer_idx in range(num_layers):
        for s_idx in (0, 1, 2):
            keys.add(f"representation_model.layers.{layer_idx}.linears_scalar.{s_idx}.weight")
            keys.add(f"representation_model.layers.{layer_idx}.linears_scalar.{s_idx}.bias")
        for t_idx in range(6):
            keys.add(f"representation_model.layers.{layer_idx}.linears_tensor.{t_idx}.weight")
        keys.add(f"representation_model.charge_predicts.{layer_idx}.q_norm.weight")
        keys.add(f"representation_model.charge_predicts.{layer_idx}.q_norm.bias")
        for mlp_idx in (0, 2, 4):
            keys.add(f"representation_model.charge_predicts.{layer_idx}.q_mlp.layers.{mlp_idx}.weight")
            keys.add(f"representation_model.charge_predicts.{layer_idx}.q_mlp.layers.{mlp_idx}.bias")
    if output_model == "ScalarPlusWeightedCoulomb":
        keys.add("output_model.qweights")
    for mlp_layer in range(output_mlp_num_layers + 2):
        idx = mlp_layer * 2
        keys.add(f"output_model.output_network.layers.{idx}.weight")
        keys.add(f"output_model.output_network.layers.{idx}.bias")
    return keys


def _require_json_compatible(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"Non-finite float at {path}: {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [_require_json_compatible(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, (dict, OrderedDict)):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object key must be str at {path}: {k!r}")
            out[k] = _require_json_compatible(v, f"{path}.{k}")
        return out
    raise ValueError(f"Non-JSON-compatible value at {path}: {type(value).__name__}")


def _extract_scalar_float(array: np.ndarray, key: str) -> float:
    if array.ndim > 1 or array.size != 1:
        raise ValueError(f"Expected scalar buffer for {key}, got shape {array.shape}")
    value = float(np.asarray(array).reshape(()).item())
    if not np.isfinite(value):
        raise ValueError(f"Non-finite scalar buffer value for {key}: {value!r}")
    return value


def _require_int(hp: Mapping[str, Any], key: str, *, default: int | None = None) -> int:
    if key not in hp:
        if default is None:
            raise ValueError(f"Missing required hyperparameter: {key}")
        return default
    value = hp[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Hyperparameter {key!r} must be int, got {value!r}")
    return value


def _require_float(hp: Mapping[str, Any], key: str) -> float:
    if key not in hp:
        raise ValueError(f"Missing required hyperparameter: {key}")
    value = hp[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Hyperparameter {key!r} must be numeric, got {value!r}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Hyperparameter {key!r} must be finite, got {value!r}")
    return result


def _optional_float(hp: Mapping[str, Any], key: str) -> float | None:
    value = hp.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Hyperparameter {key!r} must be numeric or None, got {value!r}")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Hyperparameter {key!r} must be finite, got {value!r}")
    return result


def normalize_aceff2_checkpoint(
    raw: Mapping[str, Any],
    *,
    compatibility_load: Mapping[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Normalize a decoded AceFF-2.0 checkpoint into canonical MLX package layout.

    Strips the leading ``model.`` prefix, aliases ``tensornetv2_alt`` and
    ``tensornet-nqe`` to ``tensornet2``, renames pre-PR#314 output MLP keys,
    backfills a zero ``(3, 3)`` ``representation_model.distance.box`` buffer if
    absent, and applies ``remix_linear`` solely to
    ``representation_model.tensor_embedding.linears_scalar.1.{weight,bias}``
    when ``check_errors`` is present in ``raw["hyper_parameters"]``.

    Linear weights remain in PyTorch ``(out, in)`` shape. All ``prior_model.*``
    arrays and ``mean``/``std`` buffers are preserved, and exact Python float
    values for ``mean`` and ``std`` are copied into ``config``.

    Args:
        raw: Decoded checkpoint mapping containing ``state_dict`` and
            ``hyper_parameters``.
        compatibility_load: Optional metadata dictionary describing legacy
            compatibility settings recorded under ``config["conversion"]``.

    Returns:
        Tuple of ``(normalized_arrays, canonical_config)``.

    Raises:
        ValueError: If required hyperparameters are missing, an opaque stub
            appears in payload or config, keys are missing or unexpected,
            ``repulsion.*`` appears while ``repulsion=False``, or
            ``remix_linear`` receives an incompatible dimension.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected checkpoint mapping, got {type(raw)}")
    if "state_dict" not in raw or not isinstance(raw["state_dict"], Mapping):
        raise ValueError("Checkpoint missing state_dict mapping")
    if "hyper_parameters" not in raw or not isinstance(raw["hyper_parameters"], Mapping):
        raise ValueError("Checkpoint missing hyper_parameters mapping")

    raw_sd = raw["state_dict"]
    raw_hp = raw["hyper_parameters"]
    _assert_no_opaque_stubs(dict(raw_sd), "state_dict")
    for key in _REQUIRED_HPARAM_KEYS:
        if key in raw_hp:
            _assert_no_opaque_stubs(raw_hp[key], f"hyper_parameters.{key}")
    for key in _OPTIONAL_HPARAM_KEYS:
        if key in raw_hp:
            _assert_no_opaque_stubs(raw_hp[key], f"hyper_parameters.{key}")

    raw_model = raw_hp.get("model")
    if not isinstance(raw_model, str) or raw_model not in _MODEL_ALIASES:
        raise ValueError(f"Unsupported AceFF-2.0 model identifier: {raw_model!r}")
    canonical_model = _MODEL_ALIASES[raw_model]

    num_layers = _require_int(raw_hp, "num_layers")
    output_mlp_num_layers = _require_int(raw_hp, "output_mlp_num_layers")
    output_model = raw_hp.get("output_model")
    if not isinstance(output_model, str) or not output_model:
        raise ValueError(f"Invalid output_model hyperparameter: {output_model!r}")
    repulsion = bool(raw_hp.get("repulsion", False))

    q_weights_raw = raw_hp.get("q_weights")
    if not isinstance(q_weights_raw, (list, tuple)) or not q_weights_raw:
        raise ValueError(f"Invalid q_weights hyperparameter: {q_weights_raw!r}")
    q_weights = [float(item) for item in q_weights_raw]
    if not all(np.isfinite(item) for item in q_weights):
        raise ValueError(f"Non-finite value in q_weights: {q_weights!r}")

    has_check_errors = "check_errors" in raw_hp
    bfloat16_keys_in = set(raw.get("_bfloat16_keys", ()))

    normalized: dict[str, np.ndarray] = {}
    renamed_keys: dict[str, str] = {}
    bfloat16_keys_out: list[str] = []
    downcast_float64_keys: list[str] = []

    for orig_key, orig_value in raw_sd.items():
        if not isinstance(orig_key, str):
            raise ValueError(f"state_dict key must be str, got {type(orig_key)}")
        arr = _as_contiguous_array(orig_value)
        stripped = orig_key[6:] if orig_key.startswith("model.") else orig_key
        target = stripped
        legacy_match = _LEGACY_OUTPUT_RE.fullmatch(stripped)
        if legacy_match is not None:
            layer_idx, param_name = legacy_match.groups()
            target = f"output_model.output_network.layers.{layer_idx}.{param_name}"
        if target != orig_key:
            renamed_keys[orig_key] = target
        if target in normalized:
            raise ValueError(f"Duplicate key after normalization: {target!r}")
        if has_check_errors and target in _REMIX_KEYS:
            arr = _remix_linear(arr, target)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite floating-point values in tensor {target!r}")
        if arr.dtype == np.float64:
            downcast_float64_keys.append(target)
        if orig_key in bfloat16_keys_in or target in bfloat16_keys_in:
            bfloat16_keys_out.append(target)
        normalized[target] = arr

    backfilled_buffers: list[str] = []
    if "representation_model.distance.box" not in normalized:
        normalized["representation_model.distance.box"] = np.zeros((3, 3), dtype=np.float32)
        backfilled_buffers.append("representation_model.distance.box")

    expected_core = _expected_core_keys(
        num_layers=num_layers,
        output_model=output_model,
        output_mlp_num_layers=output_mlp_num_layers,
    )
    missing = sorted(expected_core - set(normalized))
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {missing}")

    extra: list[str] = []
    for key in sorted(normalized):
        if key in expected_core:
            continue
        if _PRIOR_KEY_RE.fullmatch(key):
            continue
        if key.startswith("repulsion."):
            if not repulsion:
                raise ValueError(f"Found repulsion key {key!r} while repulsion=False")
            if _REPULSION_KEY_RE.fullmatch(key):
                continue
        extra.append(key)
    if extra:
        raise ValueError(f"Checkpoint contains unexpected keys: {extra}")

    mean_value = _extract_scalar_float(normalized["mean"], "mean")
    std_value = _extract_scalar_float(normalized["std"], "std")

    raw_source = raw.get("_source")
    source_record: dict[str, Any] = {
        "repo": ACEFF2_CHECKPOINT_REPO,
        "filename": ACEFF2_CHECKPOINT_FILENAME,
        "revision": ACEFF2_CHECKPOINT_REVISION,
        "byte_size": raw_source.get("byte_size") if isinstance(raw_source, Mapping) else None,
        "sha256": raw_source.get("sha256") if isinstance(raw_source, Mapping) else None,
    }

    legacy_layout_remapped = bool(
        has_check_errors
        or any(_LEGACY_OUTPUT_RE.fullmatch(k[6:] if k.startswith("model.") else k) for k in raw_sd)
    )
    conversion: dict[str, Any] = {
        "legacy_layout_remapped": legacy_layout_remapped,
        "renamed_keys": dict(sorted(renamed_keys.items())),
        "backfilled_buffers": sorted(backfilled_buffers),
        "converter_schema_version": CONVERTER_SCHEMA_VERSION,
        "bfloat16_keys": sorted(bfloat16_keys_out),
        "downcast_float64_keys": sorted(downcast_float64_keys),
    }
    if compatibility_load is not None:
        conversion["compatibility_load"] = _require_json_compatible(
            dict(compatibility_load), "conversion.compatibility_load"
        )

    config: dict[str, Any] = {
        "model": canonical_model,
        "raw_model": raw_model,
        "precision": _require_json_compatible(raw_hp.get("precision", 32), "precision"),
        "embedding_dimension": _require_int(raw_hp, "embedding_dimension"),
        "num_layers": num_layers,
        "num_rbf": _require_int(raw_hp, "num_rbf"),
        "rbf_type": str(raw_hp["rbf_type"]),
        "trainable_rbf": bool(raw_hp.get("trainable_rbf", False)),
        "activation": str(raw_hp["activation"]),
        "cutoff_lower": _require_float(raw_hp, "cutoff_lower"),
        "cutoff_upper": _require_float(raw_hp, "cutoff_upper"),
        "max_z": _require_int(raw_hp, "max_z"),
        "equivariance_invariance_group": str(raw_hp.get("equivariance_invariance_group", "O(3)")),
        "q_dim": _require_int(raw_hp, "q_dim"),
        "output_model": output_model,
        "output_mlp_num_layers": output_mlp_num_layers,
        "reduce_op": str(raw_hp.get("reduce_op", "add")),
        "q_weights": q_weights,
        "coulomb_cutoff": _optional_float(raw_hp, "coulomb_cutoff"),
        "coulomb_epsilon_solvent": _optional_float(raw_hp, "coulomb_epsilon_solvent"),
        "coulomb_damping_cutoff": COULOMB_DAMPING_CUTOFF,
        "standardize": bool(raw_hp.get("standardize", False)),
        "mean": mean_value,
        "std": std_value,
        "remove_ref_energy": bool(raw_hp.get("remove_ref_energy", False)),
        "prior_model": _require_json_compatible(raw_hp.get("prior_model"), "prior_model"),
        "prior_args": _require_json_compatible(raw_hp.get("prior_args"), "prior_args"),
        "repulsion": repulsion,
        "supported_elements": list(SUPPORTED_ELEMENTS),
        "supported_total_charges": list(SUPPORTED_TOTAL_CHARGES),
        "energy_unit": "eV",
        "length_unit": "angstrom",
        "source": _require_json_compatible(source_record, "source"),
        "conversion": conversion,
    }
    return normalized, config


def _expected_resp_shapes(
    *,
    hidden: int,
    mp_dims: list[int],
    num_rbf: int,
    max_z: int,
    output_mlp_num_layers: int,
    atomref_max_z: int,
) -> dict[str, tuple[int, ...]]:
    """Return the name and shape of every tensor in a RESP checkpoint."""

    shapes: dict[str, tuple[int, ...]] = {
        "mean": (),
        "std": (),
        "prior_model.0.initial_atomref": (atomref_max_z, 1),
        "prior_model.0.atomref.weight": (atomref_max_z, 1),
    }

    def linear(prefix: str, inputs: int, outputs: int, *, bias: bool = True) -> None:
        shapes[f"{prefix}.weight"] = (outputs, inputs)
        if bias:
            shapes[f"{prefix}.bias"] = (outputs,)

    def norm(prefix: str, features: int) -> None:
        shapes[f"{prefix}.weight"] = shapes[f"{prefix}.bias"] = (features,)

    def charge_head(prefix: str) -> None:
        # The input is one norm of the whole tensor. The outputs are a charge and a weight.
        norm(f"{prefix}.q_norm", hidden)
        linear(f"{prefix}.q_mlp.layers.0", hidden, hidden)
        linear(f"{prefix}.q_mlp.layers.2", hidden, hidden)
        linear(f"{prefix}.q_mlp.layers.4", hidden, 2)

    rep = "representation_model"
    shapes[f"{rep}.distance.box"] = (3, 3)
    shapes[f"{rep}.distance_expansion.means"] = (num_rbf,)
    shapes[f"{rep}.distance_expansion.betas"] = (num_rbf,)
    embedding = f"{rep}.tensor_embedding"
    shapes[f"{embedding}.emb.weight"] = (max_z, hidden)
    linear(f"{embedding}.emb2", 2 * hidden, hidden)
    for index in (1, 2, 3):
        linear(f"{embedding}.distance_proj{index}", num_rbf, hidden)
    for index in range(3):
        linear(f"{embedding}.linears_tensor.{index}", hidden, hidden, bias=False)
    linear(f"{embedding}.linears_scalar.0", hidden, 2 * hidden)
    linear(f"{embedding}.linears_scalar.1", 2 * hidden, 3 * hidden)
    norm(f"{embedding}.init_norm", hidden)
    charge_head(f"{rep}.charge_predict_0")
    for layer, width in enumerate(mp_dims):
        prefix = f"{rep}.layers.{layer}"
        # Two edge inputs carry the charges of the two atoms.
        linear(f"{prefix}.linears_scalar.0", num_rbf + 2, width)
        linear(f"{prefix}.linears_scalar.1", width, 2 * width)
        linear(f"{prefix}.linears_scalar.2", 2 * width, 3 * width)
        for index in range(3):
            linear(f"{prefix}.linears_tensor.{index}", hidden, width, bias=False)
            linear(f"{prefix}.linears_tensor.{index + 3}", width, hidden, bias=False)
        charge_head(f"{rep}.charge_predicts.{layer}")
    norm(f"{rep}.out_norm", 3 * hidden)
    linear(f"{rep}.linear", 3 * hidden, hidden)
    widths = [hidden, *[hidden // 2] * (output_mlp_num_layers + 1), 1]
    for index, (inputs, outputs) in enumerate(zip(widths, widths[1:], strict=False)):
        linear(f"output_model.output_network.layers.{2 * index}", inputs, outputs)
    return shapes


def normalize_aceff2_resp_checkpoint(
    raw: Mapping[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Normalize a decoded AceFF-2-RESP-1 checkpoint into the MLX package layout.

    Only the leading ``model.`` of each name is removed. Every tensor keeps its
    values, and the set of names and shapes must match the architecture exactly.

    The checkpoint contains ``check_errors``. For AceFF-2.0 that key means that one
    embedding layer needs reordering. The released RESP code does not reorder it, and
    doing so inverts the sign of the predicted charges.

    Args:
        raw: Decoded checkpoint mapping containing ``state_dict`` and
            ``hyper_parameters``.

    Returns:
        Tuple of ``(normalized_arrays, canonical_config)``.

    Raises:
        ValueError: If a setting is outside the released configuration, or a tensor is
            missing, unexpected, not finite, not FP32 or has another shape.
    """

    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected checkpoint mapping, got {type(raw)}")
    raw_sd = raw.get("state_dict")
    raw_hp = raw.get("hyper_parameters")
    if not isinstance(raw_sd, Mapping) or not isinstance(raw_hp, Mapping):
        raise ValueError("Checkpoint must contain state_dict and hyper_parameters mappings")
    for key, expected in _RESP_FIXED_SETTINGS.items():
        if key not in raw_hp:
            raise ValueError(f"AceFF-2-RESP-1 requires the setting {key}")
        actual = raw_hp[key]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"AceFF-2-RESP-1 requires {key}={expected!r}, got {actual!r}")

    hidden = _require_int(raw_hp, "embedding_dimension")
    num_layers = _require_int(raw_hp, "num_layers")
    num_rbf = _require_int(raw_hp, "num_rbf")
    max_z = _require_int(raw_hp, "max_z")
    output_mlp_num_layers = _require_int(raw_hp, "output_mlp_num_layers")
    mp_dims = raw_hp.get("mp_dim")
    if (
        not isinstance(mp_dims, list)
        or len(mp_dims) != num_layers
        or any(type(width) is not int or not 0 < width <= hidden for width in mp_dims)
    ):
        raise ValueError(
            f"mp_dim must list one width from 1 to {hidden} for each of "
            f"{num_layers} layers, got {mp_dims!r}"
        )
    prior_args = _require_json_compatible(raw_hp.get("prior_args"), "prior_args")
    if (
        not isinstance(prior_args, list)
        or len(prior_args) != 1
        or not isinstance(prior_args[0], dict)
        or prior_args[0].get("enable") is not False
    ):
        raise ValueError(f"Expected one disabled entry in prior_args, got {prior_args!r}")

    expected_shapes = _expected_resp_shapes(
        hidden=hidden,
        mp_dims=mp_dims,
        num_rbf=num_rbf,
        max_z=max_z,
        output_mlp_num_layers=output_mlp_num_layers,
        atomref_max_z=_require_int(prior_args[0], "max_z"),
    )
    names = {f"model.{key}": key for key in expected_shapes}
    missing = sorted(set(names) - set(raw_sd))
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {missing}")
    extra = sorted(str(key) for key in set(raw_sd) - set(names))
    if extra:
        raise ValueError(f"Checkpoint contains unexpected keys: {extra}")
    normalized: dict[str, np.ndarray] = {}
    for source_name, key in names.items():
        array = _as_contiguous_array(raw_sd[source_name])
        if array.shape != expected_shapes[key]:
            raise ValueError(
                f"Tensor {key!r} has shape {array.shape}, expected {expected_shapes[key]}"
            )
        if array.dtype != np.float32:
            raise ValueError(f"Tensor {key!r} must be float32, got {array.dtype}")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Non-finite floating-point values in tensor {key!r}")
        normalized[key] = array

    pinned = MLIP_CHECKPOINTS["aceff-2-resp-1"]
    raw_source = raw.get("_source")
    observed = raw_source if isinstance(raw_source, Mapping) else {}
    config: dict[str, Any] = {
        **{key: _require_json_compatible(raw_hp[key], key) for key in _RESP_FIXED_SETTINGS},
        "model": pinned.architecture,
        "raw_model": raw_hp["model"],
        "embedding_dimension": hidden,
        "num_layers": num_layers,
        "mp_dim": list(mp_dims),
        "num_rbf": num_rbf,
        "max_z": max_z,
        "output_mlp_num_layers": output_mlp_num_layers,
        "coulomb_damping_cutoff": COULOMB_DAMPING_CUTOFF,
        "mean": _extract_scalar_float(normalized["mean"], "mean"),
        "std": _extract_scalar_float(normalized["std"], "std"),
        "remove_ref_energy": bool(raw_hp.get("remove_ref_energy", False)),
        "prior_args": prior_args,
        "supported_elements": list(SUPPORTED_ELEMENTS),
        "supported_total_charges": list(SUPPORTED_TOTAL_CHARGES),
        "energy_unit": "eV",
        "length_unit": "angstrom",
        "source": {
            "repo": pinned.repo,
            "filename": pinned.filename,
            "revision": pinned.revision,
            "byte_size": observed.get("byte_size"),
            "sha256": observed.get("sha256"),
        },
        "conversion": {
            "converter_schema_version": RESP_CONVERTER_SCHEMA_VERSION,
            "check_errors_in_source": "check_errors" in raw_hp,
            "legacy_layout_remapped": False,
            "renamed_keys": names,
            "backfilled_buffers": [],
            "bfloat16_keys": [],
            "downcast_float64_keys": [],
        },
    }
    return normalized, config


def _numpy_to_mx_for_safetensors(
    key: str,
    array: np.ndarray,
    *,
    is_bfloat16: bool,
) -> mx.array:
    if array.size == 0:
        raise ValueError(f"Cannot export empty tensor to safetensors: {key!r} shape={array.shape}")
    if is_bfloat16:
        if array.dtype != np.uint16:
            raise ValueError(f"BFloat16 tensor {key!r} must be stored as uint16, got {array.dtype}")
        return mx.array(_as_contiguous_array(array), dtype=mx.uint16).view(mx.bfloat16)
    if array.dtype == np.float64:
        return mx.array(_as_contiguous_array(array, dtype=np.float32), dtype=mx.float32)
    if array.dtype == np.float32:
        return mx.array(_as_contiguous_array(array), dtype=mx.float32)
    if array.dtype == np.float16:
        return mx.array(_as_contiguous_array(array), dtype=mx.float16)
    if array.dtype in {
        np.int64,
        np.int32,
        np.int16,
        np.int8,
        np.uint8,
        np.uint16,
        np.bool_,
    }:
        return mx.array(_as_contiguous_array(array))
    raise ValueError(f"Unsupported dtype for safetensors export on {key!r}: {array.dtype}")


def export_mlip_safetensors_package(
    ckpt_path: str | Path,
    destination: str | Path,
    *,
    checkpoint: str = "aceff-2.0",
    expected_sha256: str | None | object = _PINNED,
    expected_byte_size: int | None | object = _PINNED,
    source_metadata: Mapping[str, Any] | None = None,
    compatibility_load: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a pinned AceFF checkpoint and atomically publish an MLX package.

    Writes ``model.safetensors`` (via native ``mx.save_safetensors``),
    ``config.json``, and ``artifact-manifest.json`` into ``destination`` using
    ``AtomicGeneration``.

    Args:
        ckpt_path: Path to the source checkpoint file.
        destination: Absent target directory for the published generation.
        checkpoint: Entry of ``MLIP_CHECKPOINTS`` that ``ckpt_path`` contains.
        expected_sha256: Expected SHA-256 hex digest of ``ckpt_path``. Defaults to
            the pinned digest. Pass ``None`` only for synthetic tests.
        expected_byte_size: Expected exact byte size of ``ckpt_path``. Defaults to
            the pinned size. Pass ``None`` only for synthetic tests.
        source_metadata: Optional metadata merged into ``config["source"]``.
        compatibility_load: Optional legacy compatibility metadata recorded in
            ``config["conversion"]``. Only AceFF-2.0 accepts it.

    Returns:
        Completed ``artifact-manifest.json`` dictionary.

    Raises:
        FileExistsError: If ``destination`` already exists.
        ValueError: If ``checkpoint`` is unknown, or validation or safetensors
            serialization fails.
    """
    if checkpoint not in MLIP_CHECKPOINTS:
        raise ValueError(
            f"Unknown checkpoint {checkpoint!r}, expected one of {sorted(MLIP_CHECKPOINTS)}"
        )
    pinned = MLIP_CHECKPOINTS[checkpoint]
    resp = pinned.architecture == "tensornet2_resp"
    if resp and compatibility_load is not None:
        raise ValueError("AceFF-2-RESP-1 has no legacy layout, so omit compatibility_load")
    raw = load_aceff2_zip_checkpoint(
        ckpt_path,
        expected_sha256=pinned.sha256 if expected_sha256 is _PINNED else expected_sha256,
        expected_byte_size=(
            pinned.byte_size if expected_byte_size is _PINNED else expected_byte_size
        ),
    )
    if resp:
        arrays, config = normalize_aceff2_resp_checkpoint(raw)
    else:
        arrays, config = normalize_aceff2_checkpoint(raw, compatibility_load=compatibility_load)
    if source_metadata is not None:
        merged_source = dict(config["source"])
        validated_source = _require_json_compatible(dict(source_metadata), "source_metadata")
        for key, value in validated_source.items():
            merged_source[key] = value
        # Preserve verified digest and size from the actual bytes read.
        merged_source["byte_size"] = raw["_source"]["byte_size"]
        merged_source["sha256"] = raw["_source"]["sha256"]
        config["source"] = merged_source

    bf16_keys = set(config["conversion"]["bfloat16_keys"])
    mx_weights = {
        key: _numpy_to_mx_for_safetensors(key, array, is_bfloat16=key in bf16_keys)
        for key, array in sorted(arrays.items())
    }
    converter_schema_version = config["conversion"]["converter_schema_version"]
    safetensors_meta = {
        "schema_version": MLIP_PACKAGE_SCHEMA_VERSION,
        "model": str(config["model"]),
        "converter_schema_version": converter_schema_version,
    }
    identity = {
        "model": config["model"],
        "converter_schema_version": converter_schema_version,
        "source_sha256": config["source"]["sha256"],
        "source_byte_size": config["source"]["byte_size"],
    }
    with AtomicGeneration(
        destination=Path(destination),
        artifact_kind=MLIP_ARTIFACT_KIND,
        artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
        identity=identity,
        metadata={"raw_model": config["raw_model"]},
    ) as generation:
        weights_path = generation.path("model.safetensors")
        mx.save_safetensors(str(weights_path), mx_weights, metadata=safetensors_meta)
        generation.write_json("config.json", config)
        return generation.publish()


def load_mlip_safetensors_package(package_dir: str | Path) -> LoadedMLIPPackage:
    """Load a verified MLX MLIP safetensors package without ZIP or pickle.

    Resolves a symlinked ``package_dir`` root once, then delegates full manifest
    and internal payload validation (including rejection of internal symlinks)
    to ``inspect_generation``.

    Args:
        package_dir: Directory or symlink to a published MLIP generation.

    Returns:
        ``LoadedMLIPPackage`` containing parsed config, MLX weights, manifest,
        and resolved package path.

    Raises:
        ArtifactIntegrityError: If manifest, checksums, or confinement fail.
        FileNotFoundError: If ``package_dir`` or required payloads are absent.
        ValueError: If package kind, schema version, or payloads are invalid.
    """
    resolved = Path(package_dir).expanduser().resolve(strict=True)
    manifest = inspect_generation(resolved)
    if manifest.get("artifact_kind") != MLIP_ARTIFACT_KIND:
        raise ArtifactIntegrityError(
            f"Unsupported MLIP package artifact kind: {manifest.get('artifact_kind')!r}"
        )
    if manifest.get("artifact_schema_version") != MLIP_PACKAGE_SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            "Unsupported MLIP package schema version: "
            f"{manifest.get('artifact_schema_version')!r}"
        )

    config_path = confined_path(resolved, "config.json", must_exist=True)
    if config_path.is_symlink() or not config_path.is_file():
        raise ArtifactIntegrityError("MLIP package config.json must be a regular file")
    try:
        config = json.loads(config_path.read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ArtifactIntegrityError("MLIP package config.json is not valid JSON") from error
    if not isinstance(config, dict):
        raise ValueError("MLIP package config.json must decode to a JSON object")

    weights_path = confined_path(resolved, "model.safetensors", must_exist=True)
    if weights_path.is_symlink() or not weights_path.is_file():
        raise ArtifactIntegrityError("MLIP package model.safetensors must be a regular file")
    # Native tensor payload. The process footprint includes other live models.
    _admission.admit(additional_bytes=weights_path.stat().st_size)
    loaded = mx.load(str(weights_path), format="safetensors", return_metadata=True)
    if not isinstance(loaded, tuple) or len(loaded) != 2 or not isinstance(loaded[0], dict):
        raise ValueError("Unexpected result from mx.load(..., return_metadata=True)")
    weights = loaded[0]
    if not weights:
        raise ValueError("MLIP package model.safetensors contains no tensors")
    return LoadedMLIPPackage(
        config=config,
        weights=weights,
        manifest=manifest,
        package_dir=resolved,
    )
