"""Small CPU checks of admission before MLIP model allocation and execution."""

from contextlib import contextmanager
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, _bioemu2_model, mlip_weights, pet, pet_weights, tensornet2
from mlx_atomistic._bioemu2_weights import default_bioemu2_config
from tests.helpers.pet_synthetic import synthetic_weights


def _unexpected_work(*args, **kwargs):
    pytest.fail("work ran before admission")


def _deny(*, additional_bytes):
    assert additional_bytes > 0
    raise MemoryError("test budget exhausted")


def test_model_package_denied_before_safetensors_load(monkeypatch):
    config = SimpleNamespace(
        is_symlink=lambda: False, is_file=lambda: True, read_bytes=lambda: b"{}"
    )
    weights = SimpleNamespace(
        is_symlink=lambda: False,
        is_file=lambda: True,
        stat=lambda: SimpleNamespace(st_size=100),
    )
    package = SimpleNamespace()
    path = SimpleNamespace(expanduser=lambda: path, resolve=lambda **kwargs: package)
    manifest = {
        "artifact_kind": mlip_weights.MLIP_ARTIFACT_KIND,
        "artifact_schema_version": mlip_weights.MLIP_PACKAGE_SCHEMA_VERSION,
    }
    monkeypatch.setattr(mlip_weights, "Path", lambda value: path)
    monkeypatch.setattr(mlip_weights, "inspect_generation", lambda root: manifest)
    files = {"config.json": config, "model.safetensors": weights}
    monkeypatch.setattr(mlip_weights, "confined_path", lambda root, name, **kw: files[name])
    monkeypatch.setattr(mlip_weights.mx, "load", _unexpected_work)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        mlip_weights.load_mlip_safetensors_package("synthetic")


def test_native_pet_denied_before_materializing_any_tensor(monkeypatch):
    weights = synthetic_weights()
    record = pet_weights._Record()
    target = pet_weights._Record()
    target.state = {"unit": "eV"}
    record.state = {
        "length_unit": "angstrom",
        "targets": {"energy": target},
        "_atomic_types": list(weights.config.atomic_types),
    }
    pinned = pet_weights.PET_CHECKPOINTS["pet-mad-xs-v1.6.0"]
    example_storage = SimpleNamespace(numel=4, token=SimpleNamespace(itemsize=8))
    root = {
        "model_state_dict": {},
        "wrapped_model_checkpoint": {
            "best_model_state_dict": {
                pet_weights._INDEX_TABLE: SimpleNamespace(storage=example_storage),
            },
            "model_data": {"dataset_info": record, "model_hypers": {}},
        },
    }

    @contextmanager
    def archive(*args, **kwargs):
        yield SimpleNamespace(root=root, read_tensor=_unexpected_work)

    shapes = {name: value.shape for name, value in weights.arrays.items()}
    monkeypatch.setattr(pet_weights, "_open_torch_archive", archive)
    monkeypatch.setattr(pet_weights, "_pinned", lambda name: pinned)
    monkeypatch.setattr(
        pet_weights,
        "_identity",
        lambda value: ["llpr", pinned.wrapper_version]
        if value is root else ["pet", pinned.model_version],
    )
    monkeypatch.setattr(pet_weights, "_checked_config", lambda *args: weights.config)
    monkeypatch.setattr(pet_weights, "_check_inventory", lambda *args: shapes)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        pet_weights.load_pet_checkpoint("synthetic.ckpt")


def test_tensornet_reuses_workspace_grant_and_checks_growth(monkeypatch):
    workspace = []
    network_shapes = []

    def grant(*, additional_bytes):
        workspace.append(additional_bytes)
        if len(workspace) > 1:
            _deny(additional_bytes=additional_bytes)
        return additional_bytes

    def network(weights, config, z, pos, charge, mask, cutoff, scale):
        network_shapes.append(pos.shape)
        return mx.zeros(pos.shape[:1]), mx.zeros((*pos.shape[:2], config.q_dim))

    monkeypatch.setattr(_admission, "admit", grant)
    monkeypatch.setattr(tensornet2, "_TENSORNET_ADMISSION", _admission.Workspace())
    monkeypatch.setattr(tensornet2, "_forward_interaction_and_charges", network)
    config = tensornet2.TensorNet2Config()
    weights = SimpleNamespace(atomref_f64=None)
    for _ in range(2):
        tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    with pytest.raises(MemoryError, match="test budget exhausted"):
        tensornet2.tensornet2_energy(weights, config, [1, 1, 1], np.zeros((3, 3)))
    assert network_shapes == [(1, 2, 3), (1, 2, 3)]
    assert len(workspace) == 2
    assert workspace[1] > workspace[0] > 0


def test_pet_forward_denied_before_network(monkeypatch):
    monkeypatch.setattr(_admission, "admit", lambda **kwargs: 0)
    model = pet.PETModel(synthetic_weights())
    graph = SimpleNamespace(neighbors=mx.zeros((2, 16), dtype=mx.int32))
    monkeypatch.setattr(pet, "_length", _unexpected_work)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        model.atom_energies(mx.zeros((2,), dtype=mx.int32), graph, mx.zeros((2, 16, 3)), 16)


def test_bioemu_sampler_denied_before_static_feature_allocation(monkeypatch):
    features = SimpleNamespace(atom_mask=np.ones((1, 32)), token_pad_mask=np.ones((1, 2)))
    monkeypatch.setattr(_admission, "admit", _deny)
    monkeypatch.setattr(_bioemu2_model, "_prepare_denoise_static_features", _unexpected_work)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        _bioemu2_model.run_edm_sampler(
            features, None, None, {}, default_bioemu2_config(), num_steps=2, record_steps=(0,)
        )
