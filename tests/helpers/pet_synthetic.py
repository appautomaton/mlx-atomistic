"""Small PET model with random weights and a checkpoint file in the upstream layout.

All widths differ, so a size taken from the wrong setting gives another shape. The real
models cannot show this, because several of their settings always have equal or doubled
values. The parameter shapes come from the loader, so ``test_pet_weights.py`` compares them
with written-out numbers.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mlx_atomistic.pet import PETConfig
from mlx_atomistic.pet_weights import (
    _DIRECT_OUTPUTS,
    _SCALE_NAMES,
    _UNCERTAINTY_NAMES,
    PETCheckpoint,
    PETWeights,
    _content_sha256,
    _energy_shapes,
    _head_shapes,
)
from tests.test_mlip_weights import (
    _dtype_to_storage,
    _GlobalProxy,
    _make_global_pickle_bytes,
    _tensor_call,
)

NAME = "synthetic-pet"
ATOMIC_TYPES = (1, 6, 8, 14)
SETTINGS: dict[str, Any] = {
    "cutoff": 6.0,
    "cutoff_width": 0.9,
    "d_pet": 24,
    "d_head": 18,
    "d_node": 40,
    "d_feedforward": 28,
    "num_heads": 4,
    "num_attention_layers": 2,
    "num_gnn_layers": 3,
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
    "num_neighbors_adaptive": 10,
    "adaptive_cutoff_method": "solver",
    "cutoff_width_adaptive": 1.2,
    "attention_temperature": 1.3,
    "system_conditioning": False,
    "max_charge": 10,
    "max_spin_multiplicity": 10,
}


def synthetic_weights(seed: int = 0) -> PETWeights:
    """Return random parameters for the synthetic settings."""
    rng = np.random.default_rng(seed)
    config = PETConfig.from_settings(SETTINGS, ATOMIC_TYPES)
    arrays = {}
    for name, shape in sorted(_energy_shapes(config).items()):
        if "norm" in name and name.endswith("weight"):
            values = rng.uniform(0.5, 1.5, shape)
        elif "embedder.weight" in name and len(shape) == 2 and shape[1] != 4:
            values = rng.standard_normal(shape)
        else:
            values = rng.uniform(-1.0, 1.0, shape) / np.sqrt(shape[-1] / 3.0)
        arrays[name] = values.astype(np.float32)
    return PETWeights(NAME, config, arrays, 1.7, np.array([-1.5, 2.25, -3.0, 0.125]))


class _Callable(_GlobalProxy):
    def __call__(self) -> None:
        raise AssertionError("only its name is pickled")


class Recorded:
    """Pickle as an upstream object with a state."""

    def __init__(self, module: str, name: str, state: Any) -> None:
        self.parts = (_Callable(module, name), (), state)

    def __reduce__(self) -> tuple[Any, ...]:
        return self.parts


def tensor_map(sample_name: str, samples: list[int], values: np.ndarray) -> np.ndarray:
    """Encode one block in the metatensor buffer format."""
    labels = {
        "keys": ("_", [0]),
        "blocks/0/samples": (sample_name, samples),
        "blocks/0/properties": ("energy", [0]),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path, (name, rows) in labels.items():
            _add_npy(archive, path, np.array([(row,) for row in rows], dtype=[(name, "<i4")]))
        _add_npy(archive, "blocks/0/values", values)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def _add_npy(archive: zipfile.ZipFile, path: str, array: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, array)
    archive.writestr(f"{path}.npy", buffer.getvalue())


def checkpoint_parts(weights: PETWeights) -> dict[str, Any]:
    """Return the content of a checkpoint file, ready to be changed by a test."""
    config = weights.config
    table = np.full(max(ATOMIC_TYPES) + 1, -1, dtype=np.int64)
    table[list(ATOMIC_TYPES)] = np.arange(len(ATOMIC_TYPES))
    tensors: dict[str, np.ndarray] = {"backend.species_to_species_index": table}
    tensors |= {f"backend.{name}": array for name, array in weights.arrays.items()}
    for output, components in _DIRECT_OUTPUTS.items():
        for name, shape in _head_shapes(config, output, components).items():
            tensors[f"backend.{name}"] = np.zeros(shape, dtype=np.float32)
    tensors |= {name: np.zeros(3, dtype=np.uint8) for name in sorted(_SCALE_NAMES)}
    tensors["scaler.energy_scaler_buffer"] = tensor_map(
        "atomic_type", [-1], np.array([[weights.energy_scale]])
    )
    tensors["additive_models.0.energy_composition_buffer"] = tensor_map(
        "center_type", list(ATOMIC_TYPES), weights.composition_energies[:, None]
    )
    return {
        "wrapper_identity": ["llpr", 4],
        "model_identity": ["pet", 16],
        "settings": {**SETTINGS, "long_range": dict(SETTINGS["long_range"])},
        "atomic_types": list(ATOMIC_TYPES),
        "length_unit": "angstrom",
        "energy_unit": "eV",
        "tensors": tensors,
        "uncertainty": {
            name: np.zeros((2, 2), dtype=np.float32) for name in sorted(_UNCERTAINTY_NAMES)
        },
    }


def write_checkpoint(path: Path, parts: Mapping[str, Any]) -> PETCheckpoint:
    """Write the file and return a registry entry for the unchanged synthetic model."""
    entries: dict[str, bytes] = {}

    def pack(arrays: Mapping[str, np.ndarray]) -> OrderedDict[str, Any]:
        packed = OrderedDict()
        for name, array in arrays.items():
            key = str(len(entries))
            entries[f"archive/data/{key}"] = np.ascontiguousarray(array).tobytes()
            strides = tuple(step // array.itemsize for step in np.ascontiguousarray(array).strides)
            packed[name] = _tensor_call(
                _dtype_to_storage(array.dtype), key, array.size, 0, array.shape, strides
            )
        return packed

    target = Recorded(
        "metatrain.utils.data.target_info",
        "TargetInfo",
        {"unit": parts["energy_unit"], "layout": Recorded("torch", "ScriptObject", {})},
    )
    dataset = Recorded(
        "metatrain.utils.data.dataset",
        "DatasetInfo",
        {
            "length_unit": parts["length_unit"],
            "_atomic_types": parts["atomic_types"],
            "targets": {"energy": target},
        },
    )
    model = {
        "architecture_name": parts["model_identity"][0],
        "model_ckpt_version": parts["model_identity"][1],
        "model_data": {"model_hypers": parts["settings"], "dataset_info": dataset},
        "best_model_state_dict": pack(parts["tensors"]),
    }
    root = {
        "architecture_name": parts["wrapper_identity"][0],
        "model_ckpt_version": parts["wrapper_identity"][1],
        "model_state_dict": pack(parts["uncertainty"]),
        "wrapped_model_checkpoint": model,
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/byteorder", b"little")
        archive.writestr("archive/data.pkl", _make_global_pickle_bytes(root))
        for name, payload in entries.items():
            archive.writestr(name, payload)
    payload = path.read_bytes()
    weights = synthetic_weights()
    clean = checkpoint_parts(weights)
    energy = {f"backend.{name}" for name in weights.arrays}
    groups: dict[str, list[np.ndarray]] = {"energy": [], "direct": [], "scale": []}
    for name, array in clean["tensors"].items():
        kept = name in energy or name == "backend.species_to_species_index"
        group = "energy" if kept else "scale" if name in _SCALE_NAMES else "direct"
        groups[group].append(array)
    groups["uncertainty"] = list(clean["uncertainty"].values())
    return PETCheckpoint(
        repo="example/synthetic",
        filename=path.name,
        revision="0" * 40,
        byte_size=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        model_version=16,
        wrapper_version=4,
        settings=SETTINGS,
        atomic_types=ATOMIC_TYPES,
        groups={name: (len(v), sum(a.nbytes for a in v)) for name, v in groups.items()},
        content_sha256=_content_sha256(
            weights.arrays, weights.energy_scale, weights.composition_energies
        ),
    )
