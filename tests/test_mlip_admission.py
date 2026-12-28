"""Small CPU checks of admission before MLIP model allocation and execution."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import (
    _admission,
    _bioemu2_model,
    mlip_train,
    mlip_weights,
    pet,
    pet_weights,
    tensornet2,
)
from mlx_atomistic._admission_host import HostMemory
from mlx_atomistic._bioemu2_weights import default_bioemu2_config
from tests.helpers.pet_synthetic import synthetic_weights

_GIB = 1 << 30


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
    with _admission.workspace_scope():
        for _ in range(2):
            tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
        with pytest.raises(MemoryError, match="test budget exhausted"):
            tensornet2.tensornet2_energy(weights, config, [1, 1, 1], np.zeros((3, 3)))
    assert network_shapes == [(1, 2, 3), (1, 2, 3)]
    assert len(workspace) == 2
    assert workspace[1] > workspace[0] > 0


def test_tensornet_revalidates_across_scopes_and_loose_calls_after_footprint_growth(monkeypatch):
    pid = os.getpid()
    total = 128 * _GIB
    cap = total * 65 // 100
    reserve = 40 * _GIB
    available = [50 * _GIB]
    footprint = [2 * _GIB]
    rows: dict[int, tuple[int, int]] = {}
    reports: list[dict] = []
    network_shapes: list[tuple[int, ...]] = []

    def transact(_name, decide):
        pending = rows.copy()
        report = decide(pending)
        rows.clear()
        rows.update(pending)
        reports.append(report)
        return report

    def network(weights, config, z, pos, charge, mask, cutoff, scale):
        network_shapes.append(pos.shape)
        return mx.zeros(pos.shape[:1]), mx.zeros((*pos.shape[:2], config.q_dim))

    monkeypatch.setattr(_admission, "_local", (0, 0))
    monkeypatch.setattr(_admission, "_allocator_bytes", lambda: (0, 0))
    monkeypatch.setattr(_admission, "transact", transact)
    monkeypatch.setattr(_admission, "host_memory", lambda: HostMemory(total, available[0], False))
    monkeypatch.setattr(
        _admission, "process_usage", lambda p: (17, footprint[0]) if p == pid else None
    )
    monkeypatch.setattr(tensornet2, "_TENSORNET_ADMISSION", _admission.Workspace())
    monkeypatch.setattr(tensornet2, "_forward_interaction_and_charges", network)
    config = tensornet2.TensorNet2Config()
    weights = SimpleNamespace(atomref_f64=None)

    # Steady-size calls within one scope issue a single ledger transaction.
    with _admission.workspace_scope():
        for _ in range(2):
            tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    assert network_shapes == [(1, 2, 3), (1, 2, 3)]
    assert len(reports) == 1
    assert reports[0]["project_limit_bytes"] == cap
    assert reports[0]["reserve_bytes"] == reserve
    first_grant = rows[pid][1]
    assert first_grant > footprint[0]

    # A new scope after retained footprint growth over the 65% cap refuses before the network.
    footprint[0] = cap - 1
    with _admission.workspace_scope(), pytest.raises(MemoryError, match="compute admission denied"):
        tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    assert len(network_shapes) == 2
    assert rows[pid][1] == first_grant

    # A new scope when host headroom hits the 40 GiB reserve also refuses before the network.
    footprint[0] = 2 * _GIB
    available[0] = reserve
    with _admission.workspace_scope(), pytest.raises(MemoryError, match="compute admission denied"):
        tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    assert len(network_shapes) == 2
    assert rows[pid][1] == first_grant

    # Loose direct calls outside any scope revalidate after footprint growth and keep high-water.
    available[0] = 50 * _GIB
    footprint[0] = 1 * _GIB
    tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    assert len(network_shapes) == 3
    assert rows[pid][1] == first_grant

    footprint[0] = cap - 1
    with pytest.raises(MemoryError, match="compute admission denied"):
        tensornet2.tensornet2_energy(weights, config, [1, 1], np.zeros((2, 3)))
    assert len(network_shapes) == 3
    assert rows[pid][1] == first_grant


def test_pet_forward_denied_before_network(monkeypatch):
    monkeypatch.setattr(_admission, "admit", lambda **kwargs: 0)
    model = pet.PETModel(synthetic_weights())
    graph = SimpleNamespace(neighbors=mx.zeros((2, 16), dtype=mx.int32))
    monkeypatch.setattr(pet, "_length", _unexpected_work)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        model.atom_energies(mx.zeros((2,), dtype=mx.int32), graph, mx.zeros((2, 16, 3)), 16)


def test_pet_reuses_within_scope_and_revalidates_across_scopes_and_loose_calls(monkeypatch):
    class _ReachedNetwork(RuntimeError):
        pass

    grants: list[int] = []
    reached = [0]

    def grant(*, additional_bytes):
        grants.append(additional_bytes)
        return additional_bytes

    def stop_at_network(_vectors):
        reached[0] += 1
        raise _ReachedNetwork

    monkeypatch.setattr(_admission, "admit", grant)
    model = pet.PETModel(synthetic_weights())
    grants.clear()
    graph = SimpleNamespace(neighbors=mx.zeros((2, 16), dtype=mx.int32))
    species = mx.zeros((2,), dtype=mx.int32)
    vectors = mx.zeros((2, 16, 3))
    monkeypatch.setattr(pet, "_length", stop_at_network)

    with _admission.workspace_scope():
        for _ in range(2):
            with pytest.raises(_ReachedNetwork):
                model.atom_energies(species, graph, vectors, 16)
    assert len(grants) == 1
    assert reached == [2]

    monkeypatch.setattr(_admission, "admit", _deny)
    with _admission.workspace_scope(), pytest.raises(MemoryError, match="test budget exhausted"):
        model.atom_energies(species, graph, vectors, 16)
    assert reached == [2]

    monkeypatch.setattr(_admission, "admit", grant)
    with pytest.raises(_ReachedNetwork):
        model.atom_energies(species, graph, vectors, 16)
    assert len(grants) == 2
    assert reached == [3]

    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        model.atom_energies(species, graph, vectors, 16)
    assert reached == [3]


def test_mlip_train_and_evaluate_scope_repeated_batches_without_leaking(monkeypatch):
    grants: list[int] = []

    def grant(*, additional_bytes):
        grants.append(additional_bytes)
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", grant)
    config = mlip_train.BehlerParrinelloConfig(
        species=(1,),
        cutoff=3.0,
        radial_etas=(0.5,),
        radial_shifts=(0.0,),
        angular_etas=(),
        hidden_dims=(4,),
    )
    model = mlip_train.BehlerParrinelloMLP(config, seed=0)
    dataset = mlip_train.MLIPDataset(
        atomic_numbers=np.array([1, 1], dtype=np.int32),
        positions=np.array(
            [[[0.0, 0.0, 0.0], [0.8 + 0.05 * i, 0.0, 0.0]] for i in range(4)],
            dtype=np.float64,
        ),
        energies=np.zeros(4, dtype=np.float64),
        forces=np.zeros((4, 2, 3), dtype=np.float64),
        group_ids=np.array(["g0", "g0", "g1", "g1"]),
    )

    # Default train_mlip path (standardize_descriptors=True) denies before pair geometry.
    orig_geom = mlip_train._positions_to_batch_geometry
    monkeypatch.setattr(mlip_train, "_positions_to_batch_geometry", _unexpected_work)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        mlip_train.train_mlip(model, dataset, epochs=2, batch_size=2)
    monkeypatch.setattr(mlip_train, "_positions_to_batch_geometry", orig_geom)
    monkeypatch.setattr(_admission, "admit", grant)

    # Default train_mlip does one standardization preflight and one scoped train/val check.
    grants.clear()
    mlip_train.train_mlip(model, dataset, val_data=dataset, epochs=2, batch_size=2)
    assert model.is_descriptor_standardized
    assert len(grants) == 2

    # Warm-start train_mlip revalidates once for the new scope without per-batch IPC.
    grants.clear()
    mlip_train.train_mlip(model, dataset, val_data=dataset, epochs=2, batch_size=2)
    assert len(grants) == 1

    # evaluate_mlip admits once across all batches at steady size, then revalidates on a new call.
    grants.clear()
    mlip_train.evaluate_mlip(model, dataset, batch_size=2)
    assert len(grants) == 1
    mlip_train.evaluate_mlip(model, dataset, batch_size=2)
    assert len(grants) == 2

    # After train_mlip exits its scope, loose inference calls revalidate before descriptors.
    monkeypatch.setattr(mlip_train, "_compute_descriptors_batch", _unexpected_work)
    monkeypatch.setattr(_admission, "admit", _deny)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        model.interaction_energies_batch(
            dataset.positions[:2].astype(np.float32), dataset.atomic_numbers
        )


def test_bioemu_sampler_denied_before_static_feature_allocation(monkeypatch):
    features = SimpleNamespace(atom_mask=np.ones((1, 32)), token_pad_mask=np.ones((1, 2)))
    monkeypatch.setattr(_admission, "admit", _deny)
    monkeypatch.setattr(_bioemu2_model, "_prepare_denoise_static_features", _unexpected_work)
    with pytest.raises(MemoryError, match="test budget exhausted"):
        _bioemu2_model.run_edm_sampler(
            features, None, None, {}, default_bioemu2_config(), num_steps=2, record_steps=(0,)
        )
