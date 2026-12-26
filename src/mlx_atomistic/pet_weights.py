"""Convert and load pinned PET checkpoints without PyTorch.

Every supported checkpoint has an entry in `PET_CHECKPOINTS`. The entry pins the upstream
file, its settings and tensor totals, and the converted parameters. A file or package that
differs from its entry is rejected, and there is no option to skip a check. Only the energy
model is kept. The direct force and stress heads and the uncertainty wrapper are dropped by
name.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import (
    AtomicGeneration,
    canonical_json_bytes,
    sha256_bytes,
)
from mlx_atomistic.mlip_weights import (
    MLIP_ARTIFACT_KIND,
    MLIP_PACKAGE_SCHEMA_VERSION,
    _open_torch_archive,
    _TensorSpec,
    _TorchArchive,
    load_mlip_safetensors_package,
)
from mlx_atomistic.pet import PETConfig

PET_CONVERTER_SCHEMA_VERSION = "pet-safetensors-v1"

# Settings shared by the supported PET-MAD checkpoints.
_PET_MAD_SETTINGS: dict[str, Any] = {
    "cutoff_width": 1.0,
    "num_heads": 8,
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "transformer_type": "PreLN",
    "featurizer_type": "feedforward",
    "zbl": False,
    "long_range": {
        "enable": False,
        "use_ewald": False,
        "smearing": 1.4,
        "kspace_resolution": 1.33,
        "interpolation_nodes": 5,
    },
    "cutoff_function": "Bump",
    "adaptive_cutoff_method": "solver",
    "cutoff_width_adaptive": 1.0,
    "attention_temperature": 1.0,
    "system_conditioning": False,
    "max_charge": 10,
    "max_spin_multiplicity": 10,
}

_INDEX_TABLE = "backend.species_to_species_index"
_SCALE_BUFFER = "scaler.energy_scaler_buffer"
_COMPOSITION_BUFFER = "additive_models.0.energy_composition_buffer"
_NSP_BUFFER = "additive_models.0.energy/nsp_composition_buffer"
# Direct outputs and their number of components.
_DIRECT_OUTPUTS = {"non_conservative_force": 3, "non_conservative_stress": 9}
_SCALE_NAMES = frozenset(
    {
        "additive_models.0.dummy_buffer",
        _COMPOSITION_BUFFER,
        "additive_models.0.model.type_to_index",
        "scaler.dummy_buffer",
        "scaler.model.type_to_index",
        *(
            f"scaler.{target}{part}_scaler_buffer"
            for target in ("energy", *_DIRECT_OUTPUTS)
            for part in ("", "_per_target", "_per_property")
        ),
    }
)
_UNCERTAINTY_NAMES = frozenset(
    {
        *(
            f"{matrix}_{target}_uncertainty"
            for matrix in ("covariance", "cholesky", "multiplier")
            for target in ("energy", *(f"mtt::aux::{name}" for name in _DIRECT_OUTPUTS))
        ),
        *(f"llpr_ensemble_layers.{target}.weight" for target in ("energy", *_DIRECT_OUTPUTS)),
    }
)
_V2_UNCERTAINTY_NAMES = frozenset(
    f"targets.{target}.{suffix}"
    for target in ("energy", *_DIRECT_OUTPUTS)
    for suffix in (
        "multipliers",
        "covariances.0.covariance",
        "covariances.0.cholesky",
        "ensemble_layers.0.weight",
    )
)


@dataclass(frozen=True)
class PETCheckpoint:
    """One pinned upstream checkpoint with everything that is known about it.

    Attributes:
        repo: Hugging Face repository.
        filename: File path in the repository.
        revision: Full commit hash of the repository.
        byte_size: Exact file size in bytes.
        sha256: SHA-256 hex digest of the file.
        model_version: Version number of the PET model in the file.
        wrapper_version: Version number of the uncertainty wrapper around it.
        settings: Every model setting in the file.
        atomic_types: Supported atomic numbers.
        groups: Tensor count and byte total of the ``energy``, ``direct``,
            ``uncertainty``, and ``scale`` tensors.
        content_sha256: SHA-256 hex digest of the converted parameters, energy scale, and
            composition energies.
    """

    repo: str
    filename: str
    revision: str
    byte_size: int
    sha256: str
    model_version: int
    wrapper_version: int
    settings: Mapping[str, Any]
    atomic_types: tuple[int, ...]
    groups: Mapping[str, tuple[int, int]]
    content_sha256: str

    def source(self) -> dict[str, Any]:
        """Return the record of the source file that a package stores."""

        names = ("repo", "filename", "revision", "byte_size", "sha256")
        return {name: getattr(self, name) for name in names}


PET_CHECKPOINTS: dict[str, PETCheckpoint] = {
    "pet-mad-xs-v1.6.0": PETCheckpoint(
        repo="lab-cosmo/upet",
        filename="models/pet-mad-xs-v1.6.0.ckpt",
        revision="ee840128e3f6d8bf1bc47963950939174643ee41",
        byte_size=21_309_163,
        sha256="d38a16b115f6f1f5a8e9d0f0aeed22272eea7f26b3773d46b052c970f58853a8",
        model_version=16,
        wrapper_version=4,
        settings={
            **_PET_MAD_SETTINGS,
            "cutoff": 7.5,
            "num_neighbors_adaptive": 16,
            "d_pet": 128,
            "d_node": 512,
            "d_head": 128,
            "d_feedforward": 256,
            "num_gnn_layers": 2,
            "num_attention_layers": 1,
        },
        atomic_types=tuple(range(1, 103)),
        groups={
            "energy": (78, 17_018_688),
            "direct": (24, 933_984),
            "uncertainty": (12, 3_276_812),
            "scale": (14, 17_284),
        },
        content_sha256="91f9836097e6b8ba33b9076c189b66fc4c8f93ad8d590ae6bb587a2c1c57947b",
    ),
    "pet-mad-s-v1.6.0": PETCheckpoint(
        repo="lab-cosmo/upet",
        filename="models/pet-mad-s-v1.6.0.ckpt",
        revision="ee840128e3f6d8bf1bc47963950939174643ee41",
        byte_size=113_487_103,
        sha256="3f52e97c459b2a28a94fc49b8a2f9a92551231a0ea4f5b5db2396f12d8ffa1e9",
        model_version=16,
        wrapper_version=4,
        settings={
            **_PET_MAD_SETTINGS,
            "cutoff": 8.0,
            "num_neighbors_adaptive": 24,
            "d_pet": 256,
            "d_node": 1024,
            "d_head": 256,
            "d_feedforward": 512,
            "num_gnn_layers": 3,
            "num_attention_layers": 1,
        },
        atomic_types=tuple(range(1, 103)),
        groups={
            "energy": (110, 99_994_432),
            "direct": (24, 3_702_880),
            "uncertainty": (12, 9_699_340),
            "scale": (14, 17_284),
        },
        content_sha256="187511d3fea42a3f4a7843cd4618e9edd117863ebccde5b2480e48dffd3ee918",
    ),
    "pet-mad-m-v1.6.0": PETCheckpoint(
        repo="lab-cosmo/upet",
        filename="models/pet-mad-m-v1.6.0.ckpt",
        revision="ee840128e3f6d8bf1bc47963950939174643ee41",
        byte_size=453_897_678,
        sha256="044418af7fcaf7dc6e65f5587d2afede2835f13e680dd296b399220ff786f8e4",
        model_version=16,
        wrapper_version=4,
        settings={
            **_PET_MAD_SETTINGS,
            "cutoff": 8.5,
            "num_neighbors_adaptive": 32,
            "d_pet": 384,
            "d_node": 1536,
            "d_head": 384,
            "d_feedforward": 768,
            "num_gnn_layers": 3,
            "num_attention_layers": 2,
        },
        atomic_types=tuple(range(1, 103)),
        groups={
            "energy": (167, 426_213_184),
            "direct": (24, 8_306_784),
            "uncertainty": (12, 19_267_596),
            "scale": (14, 17_284),
        },
        content_sha256="058d5f17a173690b848dda895faf98b1bc49f2247d9cb8d2f3d6133f7f3a303e",
    ),
}


def _mad2_checkpoint(
    size: str,
    *,
    targets: tuple[int, int],
    byte_size: int,
    sha256: str,
    uncertainty_bytes: int,
    content_sha256: str,
) -> PETCheckpoint:
    """V2 retains the per-size network dimensions and changes the cutoff and readout metadata."""
    base = PET_CHECKPOINTS[f"pet-mad-{size}-v1.6.0"]
    return PETCheckpoint(
        repo=base.repo,
        filename=f"models/pet-mad-{size}-v2.0.0.ckpt",
        revision="b97bebf0b793719509d1fa1ab3954862172bfa06",
        byte_size=byte_size,
        sha256=sha256,
        model_version=21,
        wrapper_version=7,
        settings={
            **base.settings,
            "smooth_attention_cutoff": True,
            "variable_num_neighbors_adaptive": list(targets),
            "head_type": "per_target",
            "num_head_layers": 2,
            "readout_type": None,
        },
        atomic_types=base.atomic_types,
        groups={
            "energy": base.groups["energy"],
            "direct": base.groups["direct"],
            "uncertainty": (12, uncertainty_bytes),
            "scale": (3, 4_838),
        },
        content_sha256=content_sha256,
    )


PET_CHECKPOINTS.update(
    {
        "pet-mad-xs-v2.0.0": _mad2_checkpoint(
            "xs",
            targets=(8, 32),
            byte_size=22_147_971,
            sha256="348811a39685ab92e773233252bc1c2e839b5e7e638e5584904a3b4412a8a283",
            uncertainty_bytes=4_063_244,
            content_sha256="485bc7f9cc3958f368f37b5526c54d5e0a0caf844c9ee33a9c1b664a99617451",
        ),
        "pet-mad-s-v2.0.0": _mad2_checkpoint(
            "s",
            targets=(16, 64),
            byte_size=116_684_404,
            sha256="60d9eababc90ecd084395659ff55a9b276f4ef47aad2ef48eb83cbb4ff24add8",
            uncertainty_bytes=12_845_068,
            content_sha256="2afd36a77d48fba778e11adb687890ca0b8ecf2ba04af150ef0ffff46a8cfa7d",
        ),
        "pet-mad-m-v2.0.0": _mad2_checkpoint(
            "m",
            targets=(24, 72),
            byte_size=461_027_843,
            sha256="926ac5c36930079f75f431e0be456a15aa337ba2430d94e68869c06f2bdcf753",
            uncertainty_bytes=26_345_484,
            content_sha256="711e8499bb6968bb09f156500899f749dc0fce5a6489c3e6b898f795d4beb62e",
        ),
    }
)


@dataclass(frozen=True)
class PETWeights:
    """Verified parameters of one PET energy model.

    The energy of atom ``i`` is ``energy_scale * y_i + composition_energies[row]``, where
    ``y_i`` is the network output and ``row`` is the position of its element in
    ``config.atomic_types``.

    Attributes:
        checkpoint: Name of the entry in `PET_CHECKPOINTS`.
        config: Model settings.
        arrays: FP32 network parameters by name.
        energy_scale: Factor of the network output in eV.
        composition_energies: FP64 reference energy of each element in eV.
        nsp_composition_energies: Alternate non-spin-polarized reference energies
            in eV when the checkpoint supplies a separate table.
    """

    checkpoint: str
    config: PETConfig
    arrays: dict[str, np.ndarray]
    energy_scale: float
    composition_energies: np.ndarray
    nsp_composition_energies: np.ndarray | None = None


class _Record:
    """Keep the arguments and state of an upstream object without constructing it."""

    def __new__(cls, *args: Any) -> _Record:
        record = object.__new__(cls)
        record.args = args
        record.state = None
        return record

    def __init__(self, *args: Any) -> None:
        del args

    def __setstate__(self, state: Any) -> None:
        self.state = state


_INERT_TYPES = {
    ("torch", "ScriptObject"): _Record,
    ("metatrain.utils.data.dataset", "DatasetInfo"): _Record,
    ("metatrain.utils.data.target_info", "TargetInfo"): _Record,
}


def _v2_unique_tensors(state: dict[str, Any], metadata: set[str]) -> dict[str, _TensorSpec]:
    """Verify the v2 reference aliases without loading any parameter twice."""

    tensors = {k: v for k, v in state.items() if k not in metadata and "/nsp" not in k}
    aliases = {
        k.replace(target, target + "/nsp"): v
        for k, v in tensors.items()
        for target in ("energy", *_DIRECT_OUTPUTS)
        if f".{target}." in k
    }
    if state.keys() != tensors.keys() | aliases.keys() | metadata or any(
        state[k] != spec for k, spec in aliases.items()
    ):
        raise ValueError("PET v2 reference heads must share their network tensors")
    return tensors


def _v2_maps(component: dict[str, Any], name: str, group: str) -> dict[str, _TensorSpec]:
    """Unwrap the two reference conventions from metatrain's tensor maps."""

    _require_equal(name, _identity(component), [name, 3])
    state = _item(component, "best_model_state_dict", dict)
    maps = _item(_item(state, "model._extra_state", dict), group, dict)
    values = {}
    for key in ("energy", "energy/nsp"):
        entry = _item(maps, key, tuple)
        if len(entry) != 3 or entry[0] != "metatensor.TensorMap":
            raise ValueError(f"invalid {name} tensor map for {key}")
        values[key] = entry[1]
    return values


def _v2_parts(root: dict[str, Any]) -> tuple[dict, dict, dict, dict]:
    """Normalize the nested v2 checkpoint at the file boundary."""

    wrapper = _item(root, "core", dict)
    wrapped = _item(wrapper, "wrapped_model_checkpoint", dict)
    for section in (root, wrapped):
        _require_equal("container", section.get("model_ckpt_version"), 1)
    if (
        root.get("additive_models") != []
        or root.get("scaler") is not None
        or wrapped.get("extenders") != []
    ):
        raise ValueError("unsupported outer PET v2 terms")
    model = _item(wrapped, "core", dict)
    tensors = _v2_unique_tensors(
        _item(model, "best_model_state_dict", dict),
        {"_extra_state", "_mts_helper", "finetune_config"},
    )
    uncertainty = _v2_unique_tensors(
        _item(wrapper, "model_state_dict", dict), {"_extra_state", "_mts_helper"}
    )
    terms = _item(wrapped, "additive_models", list)
    if len(terms) != 1:
        raise ValueError("expected one PET v2 composition model")
    composition = _v2_maps(terms[0], "composition", "weights")
    scales = _v2_maps(_item(wrapped, "scaler", dict), "scaler", "scales")
    if scales["energy"] != scales["energy/nsp"]:
        raise ValueError("PET v2 reference variants must share one energy scale")
    tensors[_SCALE_BUFFER] = scales["energy"]
    tensors[_COMPOSITION_BUFFER] = composition["energy"]
    tensors[_NSP_BUFFER] = composition["energy/nsp"]
    return wrapper, model, tensors, uncertainty


def load_pet_checkpoint(path: str | Path, checkpoint: str = "pet-mad-xs-v1.6.0") -> PETWeights:
    """Read and verify a pinned upstream checkpoint file.

    Args:
        path: Path to the checkpoint file.
        checkpoint: Entry of `PET_CHECKPOINTS` that the file must match.

    Returns:
        The parameters of the energy model.

    Raises:
        ValueError: If the entry is unknown or the file differs from it.
    """

    pinned = _pinned(checkpoint)
    with _open_torch_archive(
        path,
        expected_sha256=pinned.sha256,
        expected_byte_size=pinned.byte_size,
        inert_types=_INERT_TYPES,
    ) as archive:
        v2 = pinned.wrapper_version == 7
        if v2:
            wrapper, model, tensors, uncertainty = _v2_parts(archive.root)
        else:
            wrapper = archive.root
            model = _item(wrapper, "wrapped_model_checkpoint", dict)
            tensors = _item(model, "best_model_state_dict", dict)
            uncertainty = _item(wrapper, "model_state_dict", dict)
        _require_equal("wrapper", _identity(wrapper), ["llpr", pinned.wrapper_version])
        _require_equal("model", _identity(model), ["pet", pinned.model_version])
        data = _item(model, "model_data", dict)
        dataset = _item(data, "dataset_info", _Record).state
        if not isinstance(dataset, dict):
            raise ValueError("checkpoint dataset_info has no state")
        _require_equal("length unit", dataset.get("length_unit"), "angstrom")
        energy_target = _item(_item(dataset, "targets", dict), "energy", _Record).state
        _require_equal("energy unit", _item(energy_target, "unit", str), "eV")
        config = _checked_config(
            pinned,
            _item(data, "model_hypers", dict),
            _item(dataset, "_atomic_types", list),
        )
        shapes = _check_inventory(pinned, config, tensors, uncertainty)

        # The verified energy group is retained. The largest raw tensor storage
        # is staging for one read, and the scale group covers decoded buffers.
        staging_bytes = max(spec.storage.numel * spec.storage.token.itemsize
                            for spec in tensors.values())
        _admission.admit(
            additional_bytes=pinned.groups["energy"][1] + pinned.groups["scale"][1] + staging_bytes
        )
        table, _ = archive.read_tensor(tensors[_INDEX_TABLE])
        expected_table = np.full(max(config.atomic_types) + 1, -1)
        expected_table[list(config.atomic_types)] = np.arange(len(config.atomic_types))
        if not np.array_equal(table, expected_table):
            raise ValueError("the element table does not follow the order of atomic_types")
        arrays = {
            name: archive.read_tensor(tensors[f"backend.{name}"])[0] for name in sorted(shapes)
        }
        storage_dtype = "<f4" if v2 else "<f8"
        samples, scale = _read_tensor_map(
            archive, tensors[_SCALE_BUFFER], "atomic_type", storage_dtype
        )
        if samples != [-1]:
            raise ValueError("the energy scale must be one value for all elements")

        def reference(name: str) -> np.ndarray:
            rows, values = _read_tensor_map(archive, tensors[name], "center_type", storage_dtype)
            if rows != list(config.atomic_types):
                raise ValueError("composition energies do not follow the order of atomic_types")
            return values

        composition = reference(_COMPOSITION_BUFFER)
        nsp = reference(_NSP_BUFFER) if v2 else None
    return _checked_weights(checkpoint, config, arrays, float(scale[0]), composition, nsp)


def _package_identity(checkpoint: str) -> dict[str, str]:
    return {
        "model": "pet",
        "checkpoint": checkpoint,
        "converter_schema_version": PET_CONVERTER_SCHEMA_VERSION,
        "source_sha256": PET_CHECKPOINTS[checkpoint].sha256,
    }


def export_pet_package(
    ckpt_path: str | Path,
    destination: str | Path,
    checkpoint: str = "pet-mad-xs-v1.6.0",
) -> dict[str, Any]:
    """Convert a pinned checkpoint and publish an MLX package atomically.

    The package holds ``model.safetensors`` with the FP32 network parameters,
    ``config.json`` with the settings, the FP64 scale and composition energies, and a
    digest of each tensor, and ``artifact-manifest.json``. Two conversions of the same
    file give identical bytes.

    Args:
        ckpt_path: Path to the upstream checkpoint file.
        destination: Directory to create. It must not exist.
        checkpoint: Entry of `PET_CHECKPOINTS` that the file must match.

    Returns:
        The published manifest.

    Raises:
        FileExistsError: If ``destination`` exists.
        ValueError: If the file differs from its entry.
    """

    weights = load_pet_checkpoint(ckpt_path, checkpoint)
    metadata = {
        "schema_version": MLIP_PACKAGE_SCHEMA_VERSION,
        "model": "pet",
        "converter_schema_version": PET_CONVERTER_SCHEMA_VERSION,
    }
    with AtomicGeneration(
        destination=Path(destination),
        artifact_kind=MLIP_ARTIFACT_KIND,
        artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
        identity=_package_identity(checkpoint),
    ) as generation:
        mx.save_safetensors(
            str(generation.path("model.safetensors")),
            {name: mx.array(array) for name, array in weights.arrays.items()},
            metadata=metadata,
        )
        generation.write_json("config.json", _package_config(weights))
        return generation.publish()


def load_pet_package(package_dir: str | Path) -> PETWeights:
    """Load a converted package and verify it against its registry entry.

    Args:
        package_dir: Directory written by `export_pet_package`.

    Returns:
        The parameters of the energy model.

    Raises:
        ArtifactIntegrityError: If a file does not match the manifest.
        ValueError: If the package differs from its entry in `PET_CHECKPOINTS`.
    """

    package = load_mlip_safetensors_package(package_dir)
    stored = package.config
    checkpoint = _item(stored, "checkpoint", str)
    pinned = _pinned(checkpoint)
    config = _checked_config(
        pinned, _item(stored, "settings", dict), _item(stored, "atomic_types", list)
    )

    def reference(key: str) -> np.ndarray:
        values = _item(stored, key, list)
        if any(type(value) is not float for value in values):
            raise ValueError(f"{key} must be floating-point numbers")
        return np.array(values, dtype=np.float64)

    # The safetensors arrays may be lazy before making a NumPy copy.
    _admission.admit(additional_bytes=2 * sum(array.nbytes for array in package.weights.values()))
    weights = _checked_weights(
        checkpoint,
        config,
        {name: np.array(array) for name, array in sorted(package.weights.items())},
        _item(stored, "energy_scale", float),
        reference("composition_energies"),
        reference("nsp_composition_energies") if pinned.wrapper_version == 7 else None,
    )
    expected = _package_config(weights)
    changed = sorted(
        name
        for name in stored.keys() | expected.keys()
        if canonical_json_bytes(stored.get(name)) != canonical_json_bytes(expected.get(name))
    )
    if changed:
        raise ValueError(f"package config.json has other values than expected for {changed}")
    _require_equal(
        "package identity", package.manifest.get("identity"), _package_identity(checkpoint)
    )
    return weights


def _package_config(weights: PETWeights) -> dict[str, Any]:
    """Return the complete ``config.json`` of a package."""

    pinned = PET_CHECKPOINTS[weights.checkpoint]
    return {
        "model": "pet",
        "checkpoint": weights.checkpoint,
        "source": pinned.source(),
        "settings": pinned.settings,
        "atomic_types": list(pinned.atomic_types),
        "units": {"length": "angstrom", "energy": "eV"},
        "energy_scale": weights.energy_scale,
        "composition_energies": weights.composition_energies.tolist(),
        **_alternate_reference(weights.nsp_composition_energies),
        "tensor_sha256": _digests(weights.arrays),
        "conversion": {
            "converter_schema_version": PET_CONVERTER_SCHEMA_VERSION,
            "dropped": {name: list(pinned.groups[name]) for name in ("direct", "uncertainty")},
        },
    }


def _pinned(checkpoint: str) -> PETCheckpoint:
    if checkpoint not in PET_CHECKPOINTS:
        raise ValueError(
            f"unknown checkpoint {checkpoint!r}, expected one of {sorted(PET_CHECKPOINTS)}"
        )
    return PET_CHECKPOINTS[checkpoint]


def _item(mapping: Any, name: str, kind: type) -> Any:
    value = mapping.get(name) if isinstance(mapping, Mapping) else None
    if not isinstance(value, kind):
        raise ValueError(f"missing or invalid {name}")
    return value


def _identity(record: Mapping[str, Any]) -> list[Any]:
    return [record.get("architecture_name"), record.get("model_ckpt_version")]


def _require_equal(label: str, found: Any, expected: Any) -> None:
    """Compare JSON values exactly, so that 1, 1.0, and True all differ."""

    if canonical_json_bytes(found) != canonical_json_bytes(expected):
        raise ValueError(f"{label} is {found!r}, expected {expected!r}")


def _checked_config(
    pinned: PETCheckpoint, settings: Mapping[str, Any], atomic_types: list[int]
) -> PETConfig:
    # The configuration is built first, because its errors name the wrong setting.
    config = PETConfig.from_settings(settings, atomic_types)
    _require_equal("setting names", sorted(settings), sorted(pinned.settings))
    for name, expected in pinned.settings.items():
        _require_equal(f"setting {name}", settings[name], expected)
    _require_equal("atomic_types", atomic_types, list(pinned.atomic_types))
    return config


def _checked_weights(
    checkpoint: str,
    config: PETConfig,
    arrays: dict[str, np.ndarray],
    energy_scale: float,
    composition: np.ndarray,
    nsp: np.ndarray | None = None,
) -> PETWeights:
    shapes = _energy_shapes(config)
    if {name: array.shape for name, array in arrays.items()} != shapes:
        raise ValueError("network parameters do not match the settings")
    if any(array.dtype != np.float32 for array in arrays.values()):
        raise ValueError("network parameters must be FP32")
    values = [np.array([energy_scale]), composition, *arrays.values()]
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError("a parameter is not finite")
    if composition.shape != (len(config.atomic_types),):
        raise ValueError("composition energies do not match atomic_types")
    if nsp is not None and (nsp.shape != composition.shape or not np.isfinite(nsp).all()):
        raise ValueError("invalid non-spin-polarized composition energies")
    content = _content_sha256(arrays, energy_scale, composition, nsp)
    _require_equal("parameter digest", content, PET_CHECKPOINTS[checkpoint].content_sha256)
    return PETWeights(checkpoint, config, arrays, energy_scale, composition, nsp)


def _alternate_reference(nsp: np.ndarray | None) -> dict[str, Any]:
    # Omitting this key preserves v1.6 package bytes and their pinned digests.
    return {} if nsp is None else {"nsp_composition_energies": nsp.tolist()}


def _digests(arrays: Mapping[str, np.ndarray]) -> dict[str, str]:
    # Hash contiguous buffers in place. A bytes copy of the largest layer can be
    # tens of MiB for a medium model.
    return {
        name: hashlib.sha256(np.ascontiguousarray(array)).hexdigest()
        for name, array in arrays.items()
    }


def _content_sha256(
    arrays: Mapping[str, np.ndarray],
    energy_scale: float,
    composition: np.ndarray,
    nsp: np.ndarray | None = None,
) -> str:
    """Return one digest of all values that determine the energy."""

    content = {
        "tensor_sha256": _digests(arrays),
        "energy_scale": energy_scale,
        "composition_energies": composition.tolist(),
        **_alternate_reference(nsp),
    }
    return sha256_bytes(canonical_json_bytes(content))


def _head_shapes(config: PETConfig, output: str, components: int) -> dict[str, tuple[int, ...]]:
    """Return the shapes of the node and edge readout of one output."""

    shapes: dict[str, tuple[int, ...]] = {}
    for side, width in (("node", config.d_node), ("edge", config.d_pet)):
        _add_linear(shapes, f"{side}_heads.{output}.0.0", width, config.d_head)
        _add_linear(shapes, f"{side}_heads.{output}.0.2", config.d_head, config.d_head)
        _add_linear(
            shapes, f"{side}_last_layers.{output}.0.{output}___0", config.d_head, components
        )
    return shapes


def _add_linear(shapes: dict[str, tuple[int, ...]], name: str, inputs: int, outputs: int) -> None:
    shapes[f"{name}.weight"] = (outputs, inputs)
    shapes[f"{name}.bias"] = (outputs,)


def _energy_shapes(config: PETConfig) -> dict[str, tuple[int, ...]]:
    """Return the name and shape of every parameter that the settings imply."""

    edge, node, elements = config.d_pet, config.d_node, len(config.atomic_types)
    shapes: dict[str, tuple[int, ...]] = {
        "node_embedders.0.weight": (elements, node),
        "edge_embedder.weight": (elements, edge),
    }
    for layer in range(config.num_gnn_layers):
        prefix = f"gnn_layers.{layer}"
        for block in range(config.num_attention_layers):
            name = f"{prefix}.trans.layers.{block}"
            _add_linear(shapes, f"{name}.attention.input_linear", edge, 3 * edge)
            _add_linear(shapes, f"{name}.attention.output_linear", edge, edge)
            _add_linear(shapes, f"{name}.center_contraction", node, edge)
            _add_linear(shapes, f"{name}.center_expansion", edge, node)
            # The gated blocks compute a value and a gate from one linear map.
            _add_linear(shapes, f"{name}.mlp.w_in", edge, 2 * config.d_feedforward)
            _add_linear(shapes, f"{name}.mlp.w_out", config.d_feedforward, edge)
            _add_linear(shapes, f"{name}.center_mlp.w_in", node, 4 * node)
            _add_linear(shapes, f"{name}.center_mlp.w_out", 2 * node, node)
            shapes[f"{name}.norm_attention.weight"] = (edge,)
            shapes[f"{name}.norm_mlp.weight"] = (edge,)
            shapes[f"{name}.norm_center_features.weight"] = (node,)
        _add_linear(shapes, f"{prefix}.edge_embedder", 4, edge)
        # Later layers also see the element of the neighbor.
        _add_linear(shapes, f"{prefix}.compress.0", (3 if layer else 2) * edge, edge)
        _add_linear(shapes, f"{prefix}.compress.2", edge, edge)
        if layer:
            shapes[f"{prefix}.neighbor_embedder.weight"] = (elements, edge)
        shapes[f"combination_norms.{layer}.weight"] = (2 * edge,)
        shapes[f"combination_norms.{layer}.bias"] = (2 * edge,)
        _add_linear(shapes, f"combination_mlps.{layer}.0", 2 * edge, 2 * edge)
        _add_linear(shapes, f"combination_mlps.{layer}.2", 2 * edge, edge)
    return shapes | _head_shapes(config, "energy", 1)


def _check_inventory(
    pinned: PETCheckpoint,
    config: PETConfig,
    tensors: Mapping[str, Any],
    uncertainty: Mapping[str, Any],
) -> dict[str, tuple[int, ...]]:
    """Compare every tensor name, shape, type, and total with the settings and the entry."""

    energy = _energy_shapes(config)
    direct: dict[str, tuple[int, ...]] = {}
    for output, components in _DIRECT_OUTPUTS.items():
        direct |= _head_shapes(config, output, components)
    network = {f"backend.{name}": shape for name, shape in (energy | direct).items()}
    network[_INDEX_TABLE] = (max(config.atomic_types) + 1,)
    v2 = pinned.wrapper_version == 7
    scale_names = {_SCALE_BUFFER, _COMPOSITION_BUFFER, _NSP_BUFFER} if v2 else _SCALE_NAMES
    uncertainty_names = _V2_UNCERTAINTY_NAMES if v2 else _UNCERTAINTY_NAMES
    _require_equal("tensor names", sorted(tensors), sorted(network.keys() | scale_names))
    _require_equal("uncertainty tensor names", sorted(uncertainty), sorted(uncertainty_names))

    storages: set[str] = set()
    for name, spec in [*tensors.items(), *uncertainty.items()]:
        if not isinstance(spec, _TensorSpec) or not _is_plain(spec):
            raise ValueError(f"{name} is not a contiguous tensor with its own storage")
        storages.add(spec.storage.key)
    if len(storages) != len(tensors) + len(uncertainty):
        raise ValueError("two tensors share one storage")
    for name, shape in network.items():
        kind = "int64" if name == _INDEX_TABLE else "float32"
        found = [tensors[name].storage.token.kind, list(tensors[name].size)]
        _require_equal(name, found, [kind, list(shape)])

    groups = {
        "energy": [tensors[_INDEX_TABLE], *(tensors[f"backend.{name}"] for name in energy)],
        "direct": [tensors[f"backend.{name}"] for name in direct],
        "uncertainty": list(uncertainty.values()),
        "scale": [tensors[name] for name in scale_names],
    }
    totals = {
        group: [len(specs), sum(spec.storage.numel * spec.storage.token.itemsize for spec in specs)]
        for group, specs in groups.items()
    }
    _require_equal("tensor totals", totals, {name: list(v) for name, v in pinned.groups.items()})
    return energy


def _is_plain(spec: _TensorSpec) -> bool:
    step, strides = 1, []
    for length in reversed(spec.size):
        strides.append(step)
        step *= length
    return (
        spec.offset == 0 and spec.storage.numel == step and spec.stride == tuple(reversed(strides))
    )


def _read_tensor_map(
    archive: _TorchArchive, spec: _TensorSpec, sample_name: str, storage_dtype: str = "<f8"
) -> tuple[list[int], np.ndarray]:
    """Read a one-block metatensor buffer and promote the values to FP64.

    The buffer is an uncompressed ZIP archive of ``.npy`` files.
    """

    import zipfile

    payload, _ = archive.read_tensor(spec)
    names = {part: f"blocks/0/{part}.npy" for part in ("values", "samples", "properties")}
    with zipfile.ZipFile(io.BytesIO(payload.tobytes())) as buffer:
        _require_equal(
            "tensor map files", sorted(buffer.namelist()), sorted(["keys.npy", *names.values()])
        )
        parts = {
            part: np.load(io.BytesIO(buffer.read(name)), allow_pickle=False)
            for part, name in names.items()
        }
    values, samples = parts["values"], parts["samples"]
    _require_equal("tensor map samples", list(samples.dtype.names or ()), [sample_name])
    _require_equal("tensor map property", list(parts["properties"].dtype.names or ()), ["energy"])
    if values.dtype != np.dtype(storage_dtype) or values.shape != (len(samples), 1):
        raise ValueError(f"a tensor map must hold one {storage_dtype} value for each sample")
    return samples[sample_name].tolist(), values[:, 0].astype(np.float64)
