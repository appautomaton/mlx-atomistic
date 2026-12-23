"""CPU tests of the PET settings, the checkpoint registry, the loader, and the converter.

They use a synthetic checkpoint and need no download. Gate P0 checks the real file.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._artifact_identity import ArtifactIntegrityError, AtomicGeneration
from mlx_atomistic.mlip_weights import (
    MLIP_ARTIFACT_KIND,
    MLIP_PACKAGE_SCHEMA_VERSION,
    load_aceff2_zip_checkpoint,
)
from mlx_atomistic.pet import PETConfig
from mlx_atomistic.pet_weights import (
    _DIRECT_OUTPUTS,
    PET_CHECKPOINTS,
    _energy_shapes,
    _head_shapes,
    export_pet_package,
    load_pet_checkpoint,
    load_pet_package,
)
from tests.helpers import pet_synthetic as synthetic

XS = PET_CHECKPOINTS["pet-mad-xs-v1.6.0"]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_pet_weights.py"


def settings(**changes: Any) -> dict[str, Any]:
    return {**XS.settings, **changes}


def test_configuration_reads_every_size_from_the_settings():
    config = PETConfig.from_settings(XS.settings, XS.atomic_types)
    assert (config.cutoff, config.num_neighbors_adaptive) == (7.5, 16)
    assert (config.d_pet, config.d_node, config.d_head, config.d_feedforward) == (
        128,
        512,
        128,
        256,
    )
    assert (config.num_gnn_layers, config.num_attention_layers, config.num_heads) == (2, 1, 8)
    assert config.attention_scale == 0.25
    wide = PETConfig.from_settings(settings(d_pet=256, attention_temperature=2.0), (1, 8))
    assert wide.head_width == 32
    assert wide.attention_scale == pytest.approx(0.5 / math.sqrt(32), rel=1e-15)
    assert wide.atomic_types == (1, 8)


@pytest.mark.parametrize("name", sorted(XS.settings))
def test_every_setting_is_required(name):
    incomplete = settings()
    del incomplete[name]
    with pytest.raises(ValueError, match=rf"missing \['{name}'\]"):
        PETConfig.from_settings(incomplete, XS.atomic_types)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"smooth_attention_cutoff": False}, "unknown"),
        ({"head_type": "per_target"}, "unknown"),
        ({"normalization": "LayerNorm"}, "normalization"),
        ({"activation": "SiLU"}, "activation"),
        ({"transformer_type": "PostLN"}, "transformer_type"),
        ({"featurizer_type": "residual"}, "featurizer_type"),
        ({"cutoff_function": "Cosine"}, "cutoff_function"),
        ({"adaptive_cutoff_method": "grid"}, "adaptive_cutoff_method"),
        ({"zbl": True}, "zbl"),
        ({"zbl": 0}, "zbl"),
        ({"system_conditioning": True}, "system_conditioning"),
        ({"long_range": {**XS.settings["long_range"], "enable": True}}, "long-range"),
        ({"long_range": {**XS.settings["long_range"], "new": 1}}, "unknown"),
        ({"long_range": None}, "long_range"),
        ({"d_node": 128}, "d_node equal to d_pet"),
        ({"d_pet": 130}, "divisible"),
        ({"d_head": 128.0}, "d_head"),
        ({"d_head": {"node": 128, "edge": 128}}, "d_head"),
        ({"num_gnn_layers": 0}, "num_gnn_layers"),
        ({"num_attention_layers": True}, "num_attention_layers"),
        ({"cutoff": 8}, "cutoff"),
        ({"cutoff": float("nan")}, "cutoff"),
        ({"cutoff_width": 7.5}, "cutoff widths"),
        ({"cutoff_width_adaptive": 9.0}, "cutoff widths"),
        ({"num_neighbors_adaptive": None}, "num_neighbors_adaptive"),
    ],
)
def test_other_settings_are_rejected(changes, message):
    # Keep each error a ValueError that names the setting.
    with pytest.raises(ValueError, match=message):
        PETConfig.from_settings(settings(**changes), XS.atomic_types)


@pytest.mark.parametrize("value", [None, [], {**XS.settings, 3: 1}])
def test_malformed_settings_raise_value_errors(value):
    with pytest.raises(ValueError, match="settings"):
        PETConfig.from_settings(value, XS.atomic_types)


@pytest.mark.parametrize("atomic_types", [(), (0, 1), (6, 1), (1, 1), (1, 119), (1.0,), (True,)])
def test_other_elements_are_rejected(atomic_types):
    with pytest.raises(ValueError, match="atomic_types"):
        PETConfig.from_settings(XS.settings, atomic_types)


@pytest.mark.parametrize(
    ("changes", "values", "total"),
    [
        ({}, 4_254_466, 17_018_688),
        (
            {"cutoff": 8.0, "num_neighbors_adaptive": 24, "d_pet": 256, "d_node": 1024}
            | {"d_head": 256, "d_feedforward": 512, "num_gnn_layers": 3},
            24_998_402,
            99_994_432,
        ),
        (
            {"cutoff": 8.5, "num_neighbors_adaptive": 32, "d_pet": 384, "d_node": 1536}
            | {"d_head": 384, "d_feedforward": 768, "num_gnn_layers": 3}
            | {"num_attention_layers": 2},
            106_553_090,
            426_213_184,
        ),
    ],
    ids=["xs", "s", "m"],
)
def test_settings_predict_the_parameter_count_of_every_size(changes, values, total):
    # The expected numbers come from the metadata of the three upstream files.
    config = PETConfig.from_settings(settings(**changes), XS.atomic_types)
    count = sum(math.prod(shape) for shape in _energy_shapes(config).values())
    assert count == values
    assert 4 * count + 8 * 103 == total


@pytest.mark.parametrize("name", sorted(PET_CHECKPOINTS))
def test_every_entry_has_the_totals_that_its_settings_imply(name):
    entry = PET_CHECKPOINTS[name]
    config = PETConfig.from_settings(entry.settings, entry.atomic_types)
    energy = [4 * math.prod(shape) for shape in _energy_shapes(config).values()]
    # The energy group also holds the table from atomic number to row, 103 values of 8 bytes.
    assert entry.groups["energy"] == (len(energy) + 1, sum(energy) + 8 * 103)
    heads = [
        4 * math.prod(shape)
        for output, components in _DIRECT_OUTPUTS.items()
        for shape in _head_shapes(config, output, components).values()
    ]
    assert entry.groups["direct"] == (len(heads), sum(heads))


def test_synthetic_shapes_match_written_numbers():
    # Edge width 24, node width 40, readout width 18, feed-forward width 28, 4 elements.
    shapes = _energy_shapes(synthetic.synthetic_weights().config)
    assert len(shapes) == 2 + 3 * (2 * 19 + 6 + 6) + 2 + 12
    expected = {
        "node_embedders.0.weight": (4, 40),
        "edge_embedder.weight": (4, 24),
        "gnn_layers.0.edge_embedder.weight": (24, 4),
        "gnn_layers.0.compress.0.weight": (24, 48),
        "gnn_layers.2.compress.0.weight": (24, 72),
        "gnn_layers.2.compress.2.weight": (24, 24),
        "gnn_layers.1.neighbor_embedder.weight": (4, 24),
        "gnn_layers.2.trans.layers.1.attention.input_linear.weight": (72, 24),
        "gnn_layers.2.trans.layers.1.attention.output_linear.weight": (24, 24),
        "gnn_layers.2.trans.layers.1.norm_attention.weight": (24,),
        "gnn_layers.2.trans.layers.1.norm_mlp.weight": (24,),
        "gnn_layers.2.trans.layers.1.norm_center_features.weight": (40,),
        "gnn_layers.2.trans.layers.1.mlp.w_in.weight": (56, 24),
        "gnn_layers.2.trans.layers.1.mlp.w_out.weight": (24, 28),
        "gnn_layers.2.trans.layers.1.center_contraction.weight": (24, 40),
        "gnn_layers.2.trans.layers.1.center_expansion.weight": (40, 24),
        "gnn_layers.2.trans.layers.1.center_mlp.w_in.weight": (160, 40),
        "gnn_layers.2.trans.layers.1.center_mlp.w_out.weight": (40, 80),
        "combination_norms.2.weight": (48,),
        "combination_mlps.2.0.weight": (48, 48),
        "combination_mlps.2.2.weight": (24, 48),
        "node_heads.energy.0.0.weight": (18, 40),
        "node_heads.energy.0.2.weight": (18, 18),
        "edge_heads.energy.0.0.weight": (18, 24),
        "node_last_layers.energy.0.energy___0.weight": (1, 18),
        "edge_last_layers.energy.0.energy___0.weight": (1, 18),
    }
    assert {name: shapes[name] for name in expected} == expected
    for name, shape in shapes.items():
        if name.endswith(".bias"):
            assert shape == shapes[name.removesuffix("bias") + "weight"][:1], name


@pytest.fixture
def register(tmp_path, monkeypatch):
    """Write a synthetic checkpoint, optionally changed, and add its registry entry."""

    def write(change=None):
        parts = synthetic.checkpoint_parts(synthetic.synthetic_weights())
        if change is not None:
            change(parts)
        path = tmp_path / "synthetic.ckpt"
        monkeypatch.setitem(
            PET_CHECKPOINTS, synthetic.NAME, synthetic.write_checkpoint(path, parts)
        )
        return path

    return write


def assert_same(found, expected):
    assert found.checkpoint == expected.checkpoint
    assert found.config == expected.config
    assert found.energy_scale == expected.energy_scale
    np.testing.assert_array_equal(found.composition_energies, expected.composition_energies)
    assert found.composition_energies.dtype == np.float64
    assert found.arrays.keys() == expected.arrays.keys()
    for name, array in expected.arrays.items():
        assert found.arrays[name].dtype == np.float32
        np.testing.assert_array_equal(found.arrays[name], array, err_msg=name)


def test_checkpoint_and_package_keep_every_value(register, tmp_path):
    expected = synthetic.synthetic_weights()
    path = register()
    assert_same(load_pet_checkpoint(path, synthetic.NAME), expected)
    export_pet_package(path, tmp_path / "first", synthetic.NAME)
    export_pet_package(path, tmp_path / "second", synthetic.NAME)
    assert_same(load_pet_package(tmp_path / "first"), expected)
    files = sorted(file.name for file in (tmp_path / "first").iterdir())
    assert files == ["artifact-manifest.json", "config.json", "model.safetensors"]
    for name in files:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    with pytest.raises(FileExistsError):
        export_pet_package(path, tmp_path / "first", synthetic.NAME)


def test_converter_script(register, tmp_path, capsys):
    path = register()
    spec = importlib.util.spec_from_file_location("convert_pet_weights", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    arguments = ["--model", synthetic.NAME, "--ckpt", str(path), "--output", str(tmp_path / "out")]
    assert script.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["identity"]["checkpoint"] == synthetic.NAME
    assert_same(load_pet_package(tmp_path / "out"), synthetic.synthetic_weights())


def test_pins_cannot_be_replaced_by_a_caller(register):
    path = register()
    assert list(inspect.signature(load_pet_checkpoint).parameters) == ["path", "checkpoint"]
    assert list(inspect.signature(export_pet_package).parameters) == [
        "ckpt_path",
        "destination",
        "checkpoint",
    ]
    for name in PET_CHECKPOINTS.keys() - {synthetic.NAME}:
        with pytest.raises(ValueError, match="byte size mismatch"):
            load_pet_checkpoint(path, name)
    with pytest.raises(ValueError, match="unknown checkpoint"):
        load_pet_checkpoint(path, "pet-mad-s-v1.5.0")
    payload = bytearray(path.read_bytes())
    payload[-1] ^= 1
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_pet_checkpoint(path, synthetic.NAME)


def test_upstream_objects_stay_forbidden_for_other_loaders(register):
    with pytest.raises(Exception, match="Disallowed pickle global: metatrain"):
        load_aceff2_zip_checkpoint(register(), expected_sha256=None, expected_byte_size=None)


def _set(group: str, name: str, value: Any):
    def change(parts):
        parts[group][name] = value(parts[group].get(name)) if callable(value) else value

    return change


def _drop(group: str, name: str):
    return lambda parts: parts[group].pop(name)


HEAD = "backend.node_heads.energy.0.0"
TABLE = "backend.species_to_species_index"
SCALE = "scaler.energy_scaler_buffer"
COMPOSITION = "additive_models.0.energy_composition_buffer"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda parts: parts.update(model_identity=["pet", 17]), "model is"),
        (lambda parts: parts.update(wrapper_identity=["llpr", 5]), "wrapper is"),
        (lambda parts: parts.update(length_unit="bohr"), "length unit"),
        (lambda parts: parts.update(energy_unit="hartree"), "energy unit"),
        (lambda parts: parts.update(atomic_types=[1, 6, 8, 15]), "atomic_types"),
        (_set("settings", "cutoff", 6.5), "setting cutoff"),
        (_set("settings", "max_charge", 11), "setting max_charge"),
        (_set("settings", "max_charge", 10.0), "setting max_charge"),
        (_set("settings", "smooth_attention_cutoff", False), "unknown"),
        (_set("tensors", "backend.extra", np.zeros(1, dtype=np.float32)), "tensor names"),
        (_drop("tensors", f"{HEAD}.bias"), "tensor names"),
        (_drop("tensors", "scaler.dummy_buffer"), "tensor names"),
        (_drop("uncertainty", "covariance_energy_uncertainty"), "uncertainty tensor names"),
        (_set("tensors", f"{HEAD}.weight", lambda array: array.T), HEAD),
        (_set("tensors", f"{HEAD}.weight", lambda array: array.astype(np.float64)), HEAD),
        (_set("tensors", TABLE, lambda array: array[::-1].copy()), "element table"),
        (_set("tensors", "scaler.dummy_buffer", np.zeros(4, dtype=np.uint8)), "tensor totals"),
        (_set("tensors", f"{HEAD}.bias", lambda array: array * np.nan), "not finite"),
        (
            _set("tensors", SCALE, synthetic.tensor_map("atomic_type", [1], np.array([[1.7]]))),
            "one value for all elements",
        ),
        (
            _set("tensors", SCALE, synthetic.tensor_map("center_type", [-1], np.array([[1.7]]))),
            "tensor map samples",
        ),
        (
            _set(
                "tensors",
                COMPOSITION,
                synthetic.tensor_map("center_type", [6, 1, 8, 14], np.ones((4, 1))),
            ),
            "order of atomic_types",
        ),
    ],
)
def test_changed_checkpoints_are_rejected(register, change, message):
    # The digest in the registry matches the changed file, so only the content can fail.
    with pytest.raises(ValueError, match=message):
        load_pet_checkpoint(register(change), synthetic.NAME)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda config: config.update(model="other"), r"\['model'\]"),
        (lambda config: config.update(head_type="per_target"), r"\['head_type'\]"),
        (lambda config: config.pop("conversion"), r"\['conversion'\]"),
        (
            lambda config: config["conversion"].update(converter_schema_version="v9"),
            r"\['conversion'\]",
        ),
        (lambda config: config.update(energy_scale=1000.0), "parameter digest"),
        (lambda config: config.update(composition_energies=[0.0] * 4), "parameter digest"),
        (lambda config: config.update(composition_energies=["1"] * 4), "floating-point"),
        (lambda config: config.update(composition_energies=[True] * 4), "floating-point"),
        (lambda config: config.update(composition_energies=[10**400] * 4), "floating-point"),
        (lambda config: config.update(checkpoint="other"), "unknown checkpoint"),
        (lambda config: config["source"].update(sha256="0" * 64), r"\['source'\]"),
        (lambda config: config["settings"].update(d_head=19), "setting d_head"),
        (lambda config: config["units"].update(energy="kJ/mol"), r"\['units'\]"),
        (lambda config: config["composition_energies"].pop(), "composition energies"),
        (lambda config: config["tensor_sha256"].popitem(), r"\['tensor_sha256'\]"),
    ],
)
def test_changed_packages_are_rejected_even_with_a_valid_manifest(
    register, tmp_path, change, message
):
    export_pet_package(register(), tmp_path / "package", synthetic.NAME)
    config = json.loads((tmp_path / "package" / "config.json").read_text())
    change(config)
    with AtomicGeneration(
        destination=tmp_path / "changed",
        artifact_kind=MLIP_ARTIFACT_KIND,
        artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
        identity={},
    ) as generation:
        weights = (tmp_path / "package" / "model.safetensors").read_bytes()
        generation.write_bytes("model.safetensors", weights)
        generation.write_json("config.json", config)
        generation.publish()
    with pytest.raises(ValueError, match=message):
        load_pet_package(tmp_path / "changed")


def test_changed_parameters_are_rejected_even_with_matching_digests(register, tmp_path):
    export_pet_package(register(), tmp_path / "package", synthetic.NAME)
    config = json.loads((tmp_path / "package" / "config.json").read_text())
    arrays = mx.load(str(tmp_path / "package" / "model.safetensors"))
    name = "node_last_layers.energy.0.energy___0.weight"
    arrays[name] = mx.zeros_like(arrays[name])
    config["tensor_sha256"][name] = hashlib.sha256(np.array(arrays[name]).tobytes()).hexdigest()
    with AtomicGeneration(
        destination=tmp_path / "changed",
        artifact_kind=MLIP_ARTIFACT_KIND,
        artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
        identity={},
    ) as generation:
        mx.save_safetensors(str(generation.path("model.safetensors")), arrays)
        generation.write_json("config.json", config)
        generation.publish()
    with pytest.raises(ValueError, match="parameter digest"):
        load_pet_package(tmp_path / "changed")


def test_damaged_package_is_rejected(register, tmp_path):
    export_pet_package(register(), tmp_path / "package", synthetic.NAME)
    file = tmp_path / "package" / "model.safetensors"
    payload = bytearray(file.read_bytes())
    payload[-1] ^= 1
    file.write_bytes(payload)
    with pytest.raises(ArtifactIntegrityError):
        load_pet_package(tmp_path / "package")
