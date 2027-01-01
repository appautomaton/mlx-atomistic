"""CPU tests of the DPA-4.5 registry, checkpoint loader, converter and package.

They use a synthetic checkpoint in the upstream layout and need no download.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic._artifact_identity import ArtifactIntegrityError, AtomicGeneration
from mlx_atomistic.dpa4_weights import (
    _FIXED_DESCRIPTOR,
    _FIXED_FITTING,
    _FIXED_MODEL,
    DPA4_CHECKPOINTS,
    check_arrays,
    export_dpa4_package,
    load_dpa4_checkpoint,
    load_dpa4_package,
    parameter_shapes,
)
from mlx_atomistic.mlip_weights import MLIP_ARTIFACT_KIND, MLIP_PACKAGE_SCHEMA_VERSION
from tests.helpers import dpa4_synthetic as synthetic

PLUS = DPA4_CHECKPOINTS["dpa-4.5-plus"]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_dpa4_weights.py"
FIRST, SECOND = synthetic.CONFIG.tasks


@pytest.fixture
def register(tmp_path, monkeypatch):
    """Write a checkpoint after a change of its parts, and register its size and digest."""

    def write(change=None):
        parts = synthetic.checkpoint_parts()
        if change is not None:
            change(parts)
        path = tmp_path / "synthetic.pt"
        monkeypatch.setitem(
            DPA4_CHECKPOINTS, synthetic.NAME, synthetic.write_checkpoint(path, parts)
        )
        return path

    return write


def assert_same_weights(found, expected):
    assert found.config == expected.config
    assert found.isolated_atom_tasks == expected.isolated_atom_tasks
    np.testing.assert_array_equal(found.element_energies, expected.element_energies)
    assert sorted(found.arrays) == sorted(expected.arrays)
    for name, value in expected.arrays.items():
        assert found.arrays[name].dtype == np.float32
        np.testing.assert_array_equal(found.arrays[name], value)


def test_sizes_predict_the_parameter_count_of_the_plus_checkpoint():
    shapes = parameter_shapes(PLUS.config)
    # The number comes from the tensors of the upstream file without its grid tables.
    assert sum(math.prod(s) for s in shapes.values() if -1 not in s) == 12_381_901
    assert (PLUS.config.max_degree, PLUS.config.hidden_channels) == (4, 352)
    assert PLUS.config.readout_channels == 384
    assert PLUS.license == "CC-BY-NC-4.0"


def test_checkpoint_and_package_keep_every_value(register, tmp_path):
    path = register()
    expected = synthetic.synthetic_weights()
    assert_same_weights(load_dpa4_checkpoint(path, synthetic.NAME), expected)
    manifest = export_dpa4_package(path, tmp_path / "package", synthetic.NAME)
    assert_same_weights(load_dpa4_package(tmp_path / "package"), expected)
    assert manifest["identity"]["source_sha256"] == DPA4_CHECKPOINTS[synthetic.NAME].sha256
    with pytest.raises(FileExistsError):
        export_dpa4_package(path, tmp_path / "package", synthetic.NAME)
    export_dpa4_package(path, tmp_path / "again", synthetic.NAME)
    for name in ("model.safetensors", "config.json"):
        first, second = (tmp_path / folder / name for folder in ("package", "again"))
        assert first.read_bytes() == second.read_bytes()


def test_converter_script(register, tmp_path, capsys):
    path = register()
    spec = importlib.util.spec_from_file_location("convert_dpa4_weights", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "package"
    arguments = ["--model", synthetic.NAME, "--ckpt", str(path), "--output", str(output)]
    assert module.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["identity"]["model"] == "dpa4"
    config = json.loads((output / "config.json").read_text())
    assert config["source"]["license"] == "CC-BY-NC-4.0"
    assert config["units"] == {"length": "angstrom", "energy": "eV"}


def test_another_file_is_rejected(register, tmp_path):
    path = register()
    with pytest.raises(ValueError, match="unknown checkpoint"):
        load_dpa4_checkpoint(path, "dpa-4.5-other")
    with pytest.raises(ValueError, match="size|SHA|sha"):
        load_dpa4_checkpoint(path)
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    damaged = tmp_path / "damaged.pt"
    damaged.write_bytes(content)
    with pytest.raises(ValueError, match="SHA|sha"):
        load_dpa4_checkpoint(damaged, synthetic.NAME)


def every_task(parts, section, name, value):
    for settings in parts["settings"].values():
        (settings[section] if section else settings)[name] = value


@pytest.mark.parametrize(
    ("section", "name"),
    [("descriptor", name) for name in sorted(_FIXED_DESCRIPTOR)]
    + [("fitting_net", name) for name in sorted(_FIXED_FITTING)]
    + [(None, name) for name in sorted(_FIXED_MODEL)],
)
def test_every_fixed_setting_is_checked(register, section, name):
    path = register(lambda parts: every_task(parts, section, name, "another value"))
    with pytest.raises(ValueError, match=f"setting {name}"):
        load_dpa4_checkpoint(path, synthetic.NAME)


def _change_tensor(parts, name):
    key = f"model.{FIRST}.atomic_model.{name}"
    changed = parts["tensors"][key].copy()
    changed.flat[0] += 1
    return key, changed


def _split_shared_tensor(parts):
    key, changed = _change_tensor(parts, "descriptor.film_scale_strength_log")
    parts["tensors"][key] = changed


def _change_shared_tensor(parts):
    name = "descriptor.film_scale_strength_log"
    _, changed = _change_tensor(parts, name)
    for task in synthetic.CONFIG.tasks:
        parts["tensors"][f"model.{task}.atomic_model.{name}"] = changed


def _change_energy_table(parts):
    key, changed = _change_tensor(parts, "out_bias")
    parts["tensors"][key] = changed


def _add_tensor(parts):
    parts["tensors"][f"model.{FIRST}.atomic_model.descriptor.extra.weight"] = np.ones(2)


def _drop_tensor(parts):
    for task in synthetic.CONFIG.tasks:
        del parts["tensors"][f"model.{task}.atomic_model.descriptor.readout_norm.bias"]


def _state_of_the_atom(parts):
    parts["settings"][FIRST]["preset_out_bias"]["energy"]["H"] = {
        "value": 1.0,
        "charge": 0,
        "multiplicity": 2,
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_split_shared_tensor, "do not share"),
        (_change_shared_tensor, "parameter digest"),
        (_change_energy_table, "parameter digest"),
        (_add_tensor, "parameter names"),
        (_drop_tensor, "parameter names"),
        (_state_of_the_atom, "plain numbers"),
        (lambda p: every_task(p, "descriptor", "channels", 16), "network sizes"),
        (lambda p: every_task(p, "descriptor", "new_option", True), "descriptor setting names"),
        (lambda p: p["settings"][SECOND]["descriptor"].update(rcut=5.0), "shared descriptor"),
        (lambda p: p["settings"][SECOND]["type_map"].reverse(), "type_map"),
        (lambda p: p["settings"].update(other=p["settings"].pop(SECOND)), "tasks"),
    ],
)
def test_changed_checkpoints_are_rejected(register, change, message):
    path = register(change)
    with pytest.raises(ValueError, match=message):
        load_dpa4_checkpoint(path, synthetic.NAME)


def test_changed_packages_are_rejected(register, tmp_path):
    export_dpa4_package(register(), tmp_path / "package", synthetic.NAME)
    source = tmp_path / "package"
    config = json.loads((source / "config.json").read_text())
    identity = json.loads((source / "artifact-manifest.json").read_text())["identity"]

    def publish(name, config, identity):
        with AtomicGeneration(
            destination=tmp_path / name,
            artifact_kind=MLIP_ARTIFACT_KIND,
            artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
            identity=identity,
        ) as generation:
            weights = (source / "model.safetensors").read_bytes()
            generation.path("model.safetensors").write_bytes(weights)
            generation.write_json("config.json", config)
            generation.publish()
        return tmp_path / name

    load_dpa4_package(publish("same", config, identity))
    energies = [list(row) for row in config["element_energies"]]
    energies[0][0] += 1e-9
    for name, changes, message in (
        ("energies", {"element_energies": energies}, "parameter digest"),
        ("flags", {"isolated_atom_tasks": [True, True]}, "parameter digest"),
        ("sizes", {"sizes": {**config["sizes"], "cutoff": 9.0}}, "config.json"),
        ("license", {"source": {**config["source"], "license": "MIT"}}, "config.json"),
    ):
        with pytest.raises(ValueError, match=message):
            load_dpa4_package(publish(name, {**config, **changes}, identity))
    with pytest.raises(ValueError, match="identity"):
        load_dpa4_package(publish("identity", config, {**identity, "source_sha256": "0" * 64}))

    content = bytearray((source / "model.safetensors").read_bytes())
    content[-1] ^= 1
    (source / "model.safetensors").write_bytes(content)
    with pytest.raises(ArtifactIntegrityError):
        load_dpa4_package(source)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (np.zeros((1, 3), np.float32), "shape"),
        (np.zeros((1, 12)), "FP32"),
        (np.full((1, 12), np.nan, np.float32), "finite"),
    ],
)
def test_malformed_parameters_are_rejected(value, message):
    weights = synthetic.synthetic_weights()
    arrays = {**weights.arrays, "descriptor.readout_norm.bias": value}
    with pytest.raises(ValueError, match=message):
        check_arrays(weights.config, arrays, weights.element_energies, weights.isolated_atom_tasks)
