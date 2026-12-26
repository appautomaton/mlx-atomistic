"""PET-MAD-2 checks with frozen arrays, a small synthetic network and optional real weights."""

from __future__ import annotations

import hashlib
import io
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import pet_weights
from mlx_atomistic.mlip_weights import LoadedMLIPPackage
from mlx_atomistic.pet import PETConfig, PETForceTerm, PETModel, _smooth_center_weights
from mlx_atomistic.pet_weights import PET_CHECKPOINTS, load_pet_checkpoint, load_pet_package
from tests.helpers import pet_gate_limits as limits
from tests.helpers.metal import metal_device
from tests.helpers.pet_numpy_oracle import PETOracle, read_structures
from tests.helpers.pet_synthetic import SETTINGS, synthetic_weights
from tests.test_pet import CELL, EV, NUMBERS, POSITIONS, cluster, results

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pet_jax"
XS2 = "pet-mad-xs-v2.0.0"
XS_FILE = ROOT / "results/models/pet_mad_xs_v2_0_0/original/pet-mad-xs-v2.0.0.ckpt"
PREDICTIONS = FIXTURE / "test_mini_pet-mad-xs-v2.0.npz"


def test_center_weights_and_reverse_derivatives():
    """Includes padded keys, an isolated center and a dominant key in the taper."""
    path = FIXTURE / "smooth_cutoff_weights.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ffd5a40d276e8398b8e71c07baca999910990983f1a7bd7bb99dddc05bcf9abd"
    )
    with np.load(path, allow_pickle=False) as ref:
        logits, factors, probe = (
            mx.array(ref[k], dtype=mx.float64) for k in ("logits", "factors", "probe")
        )
        (weights,), (dx, df) = mx.vjp(_smooth_center_weights, [logits, factors], [probe])
        for actual, key in ((weights, "weights"), (dx, "d_logits"), (df, "d_factors")):
            np.testing.assert_allclose(np.asarray(actual), ref[key], atol=1e-12, rtol=0)


def test_v2_settings_and_target_are_strict():
    entry = PET_CHECKPOINTS[XS2]
    config = PETConfig.from_settings(entry.settings, entry.atomic_types)
    assert (config.num_neighbors_adaptive, config.neighbor_range) == (16, (8, 32))
    for key, value in (
        ("variable_num_neighbors_adaptive", [17, 32]),
        ("variable_num_neighbors_adaptive", [True, 20]),
        ("smooth_attention_cutoff", False),
        ("num_head_layers", 1),
        ("readout_type", "other"),
    ):
        with pytest.raises(ValueError):
            PETConfig.from_settings({**entry.settings, key: value}, entry.atomic_types)
    old = synthetic_weights()
    with pytest.raises(ValueError, match="num_neighbors"):
        PETModel(old, num_neighbors=old.config.num_neighbors_adaptive + 1)
    with pytest.raises(ValueError, match="energy_reference"):
        PETForceTerm(old, NUMBERS, energy_reference="other")
    variable = replace(old, config=replace(old.config, neighbor_range=(8, 32)))
    for bad in (7, 33, 16.0, True):
        with pytest.raises(ValueError, match="num_neighbors"):
            PETModel(variable, num_neighbors=bad)


def test_v2_rejects_a_second_network_disguised_as_a_reference():
    name = "backend.node_heads.energy.0.0.weight"
    alias = name.replace("energy", "energy/nsp")
    shared = object()
    assert pet_weights._v2_unique_tensors({name: shared, alias: shared}, set()) == {name: shared}
    for malformed in ({name: shared}, {name: shared, alias: object()}):
        with pytest.raises(ValueError, match="share"):
            pet_weights._v2_unique_tensors(malformed, set())


def test_v2_package_binds_both_references_and_the_source(monkeypatch):
    # Test the package contents in RAM. The common file publisher has its
    # own filesystem tests. No upstream checkpoint is required here.
    raw = synthetic_weights()
    settings = dict(PET_CHECKPOINTS[XS2].settings)
    settings.update(SETTINGS)
    config = PETConfig.from_settings(settings, raw.config.atomic_types)
    nsp = raw.composition_energies + 0.25
    weights = replace(raw, config=config, nsp_composition_energies=nsp)
    digest = pet_weights._content_sha256(
        raw.arrays, raw.energy_scale, raw.composition_energies, nsp
    )
    entry = replace(
        PET_CHECKPOINTS[XS2],
        settings=settings,
        atomic_types=config.atomic_types,
        content_sha256=digest,
    )
    monkeypatch.setitem(PET_CHECKPOINTS, raw.checkpoint, entry)
    stream = io.BytesIO()
    mx.save_safetensors(stream, {key: mx.array(v) for key, v in raw.arrays.items()})
    stream.seek(0)
    metadata = pet_weights._package_config(weights)
    identity = pet_weights._package_identity(raw.checkpoint)
    package = LoadedMLIPPackage(
        config=metadata,
        weights=mx.load(stream, format="safetensors"),
        manifest={"identity": identity},
        package_dir=ROOT,
    )
    monkeypatch.setattr(pet_weights, "load_mlip_safetensors_package", lambda _: package)
    loaded = load_pet_package(ROOT)
    assert loaded.config == config
    np.testing.assert_array_equal(loaded.nsp_composition_energies, nsp)
    np.testing.assert_array_equal(loaded.composition_energies, raw.composition_energies)
    identity["checkpoint"] = "pet-mad-xs-v1.6.0"
    with pytest.raises(ValueError, match="package identity"):
        load_pet_package(ROOT)
    identity["checkpoint"] = raw.checkpoint
    metadata["nsp_composition_energies"][0] += 0.01
    with pytest.raises(ValueError, match="parameter digest"):
        load_pet_package(ROOT)


@pytest.mark.parametrize("derivative", [True, False])
def test_first_wide_graph_runs_the_network_once(monkeypatch, derivative):
    coords = cluster()
    term = PETForceTerm(synthetic_weights(), np.resize(NUMBERS, len(coords)), dtype=mx.float64)
    seen = []
    attention = term.model._attention

    def observe(name, tokens, bias):
        seen.append(tokens.shape[1] - 1)
        return attention(name, tokens, bias)

    monkeypatch.setattr(term.model, "_attention", observe)
    cfg = term.model.config
    layers = cfg.num_gnn_layers * cfg.num_attention_layers
    term._evaluate(coords, None, derivative=derivative)
    assert term._capacity == 32 and seen == [32] * layers
    # The steady path checks a scalar maximum without resizing.
    monkeypatch.setattr("mlx_atomistic.pet.edge_capacity", lambda *a, **k: pytest.fail("resized"))
    term._evaluate(coords, None, derivative=derivative)
    assert seen == [32] * (2 * layers)


@pytest.mark.parametrize("target", [8, 32])
def test_target_changes_the_cutoff_without_mutating_weights(target):
    raw = synthetic_weights()
    cfg = replace(raw.config, smooth_attention_cutoff=True, neighbor_range=(8, 32))
    weights = replace(raw, config=cfg)
    term = PETForceTerm(weights, NUMBERS, num_neighbors=target, dtype=mx.float64)
    atoms, forces, strain = results(term)
    assert weights.config == cfg and term.model.config.num_neighbors_adaptive == target
    reference = PETOracle(
        replace(weights, config=replace(cfg, num_neighbors_adaptive=target)), "polished"
    )
    edges = reference.edges(POSITIONS, CELL, (True,) * 3)
    expected = reference.atom_energies(NUMBERS, edges, edges.vector).real
    np.testing.assert_allclose(atoms, expected, atol=limits.P3_ENERGY_PER_ATOM, rtol=0)
    direction = (edges.target == 0).astype(float) - (edges.source == 0)
    delta = direction[:, None] * np.array([1.0, 0.0, 0.0])
    assert abs(forces[0, 0] + reference.derivative(NUMBERS, edges, delta)) < limits.P3_FORCE
    shear = edges.vector[:, :1] * np.array([0.0, 1.0, 0.0])
    error = abs(strain[0, 1] - reference.derivative(NUMBERS, edges, shear))
    assert error / abs(np.linalg.det(CELL)) < limits.P3_STRESS


@pytest.fixture(scope="module")
def xs_weights():
    if not XS_FILE.is_file():
        pytest.skip("PET-MAD XS v2.0.0 checkpoint is not installed")
    return load_pet_checkpoint(XS_FILE, XS2)


def _check_crystal(weights, dtype):
    # Ni2Bi2 has a real periodic stress label and more than 16 kept edges.
    item = read_structures(FIXTURE / "test_mini.xyz")[1]
    assert all(item.pbc) and len(item.numbers) == 4
    term = PETForceTerm(weights, item.numbers, dtype=dtype, solver="upstream")
    energy, forces, virial = term.energy_forces_virial(item.positions, item.cell)
    mx.eval(energy, forces, virial)
    stress = -np.asarray(virial, dtype=float) / (EV * abs(np.linalg.det(item.cell)))
    total = float(energy) / EV + term._composition.sum()
    assert term._capacity == 24
    with np.load(PREDICTIONS, allow_pickle=False) as ref:
        count = len(item.numbers)
        start = int(ref["natoms"][0])
        errors = (
            abs(total - ref["energy"][1]) / count,
            np.max(
                abs(np.asarray(forces, dtype=float) / EV - ref["forces"][start : start + count])
            ),
            np.max(abs(0.5 * (stress + stress.T) - ref["stress"][1])),
        )
    if dtype == mx.float64:
        thresholds = limits.P3_ENERGY_PER_ATOM, limits.P3_FORCE, limits.P3_STRESS
    else:
        thresholds = limits.P4_ENERGY_PER_ATOM, limits.P4_FORCE, limits.P4_STRESS
    assert all(x <= y for x, y in zip(errors, thresholds, strict=True)), errors
    print(dtype, "Ni2Bi2 errors (eV/atom, eV/Angstrom, eV/Angstrom^3)", np.array(errors))


@pytest.mark.data
def test_xs2_reference_energy_and_crystal(xs_weights):
    assert hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest() == (
        "b13f682730b05314a0abf5ea016905a60fc906bb15bd4861bc03d218f401cc5f"
    )
    _check_crystal(xs_weights, mx.float64)
    # Same energy head and scale, two composition conventions.
    numbers = [14, 8]
    default = PETForceTerm(xs_weights, numbers, dtype=mx.float64)
    other = PETForceTerm(xs_weights, numbers, dtype=mx.float64, energy_reference="nsp")
    x = np.array([[0, 0, 0], [1.6, 0, 0]])
    diff = (other.per_atom_energies(x) - default.per_atom_energies(x)) / EV
    rows = np.asarray(numbers) - 1
    expected = xs_weights.nsp_composition_energies[rows] - xs_weights.composition_energies[rows]
    assert np.max(abs(expected)) > 0.1
    np.testing.assert_allclose(diff, expected, rtol=0, atol=1e-12)
    for a, b in zip(default.energy_forces(x), other.energy_forces(x), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.data
@pytest.mark.gpu
def test_xs2_metal_crystal(xs_weights, monkeypatch):
    with metal_device(monkeypatch):
        previous = mx.set_cache_limit(32 << 20)
        attention = PETModel._attention
        routes = []

        def observe(self, name, tokens, bias):
            routes.append((mx.default_device().type, tokens.dtype, tokens.shape[1]))
            return attention(self, name, tokens, bias)

        monkeypatch.setattr(PETModel, "_attention", observe)
        try:
            assert mx.default_device() == mx.gpu
            _check_crystal(xs_weights, mx.float32)
            mx.synchronize()
            assert routes == [(mx.DeviceType.gpu, mx.float32, 25)] * 2
            assert mx.get_active_memory() + mx.get_cache_memory() < 128 << 20
        finally:
            mx.set_cache_limit(previous)


@pytest.mark.data
@pytest.mark.gpu
@pytest.mark.parametrize("size,baseline", [("s", limits.S), ("m", limits.M)])
def test_larger_v2_metal_matches_directional_reference(size, baseline, monkeypatch):
    """One crystal per size. Compare energy and two independent complex-step derivatives."""
    key = f"pet-mad-{size}-v2.0.0"
    path = ROOT / f"results/models/pet_mad_{size}_v2_0_0/original/{key}.ckpt"
    if not path.is_file():
        pytest.skip(f"{key} is not installed")
    weights = load_pet_checkpoint(path, key)
    item = read_structures(FIXTURE / "test_mini.xyz")[1]
    ref = PETOracle(weights, "polished")
    edges = ref.edges(item.positions, item.cell, item.pbc)
    total = ref.atom_energies(item.numbers, edges, edges.vector).real.sum()
    dx = (edges.target == 0).astype(float) - (edges.source == 0)
    fx = -ref.derivative(item.numbers, edges, dx[:, None] * np.array([1.0, 0.0, 0.0]))
    xx = ref.derivative(item.numbers, edges, edges.vector * np.array([1.0, 0.0, 0.0]))
    del ref
    with metal_device(monkeypatch):
        previous = mx.set_cache_limit(64 << 20)
        try:
            term = PETForceTerm(weights, item.numbers)
            energy, forces, virial = term.energy_forces_virial(item.positions, item.cell)
            mx.eval(energy, forces, virial)
            assert mx.default_device() == mx.gpu and energy.dtype == mx.float32
            errors = (
                abs(float(energy) / EV + term._composition.sum() - total) / len(item.numbers),
                abs(float(forces[0, 0]) / EV - fx),
                abs(-float(virial[0, 0]) / EV - xx) / abs(np.linalg.det(item.cell)),
            )
            live = mx.get_active_memory() + mx.get_cache_memory()
            print(key, "E/Fx/xx errors", np.array(errors), "MLX active + cache", live)
            assert live < 1 << 30
            assert all(x <= y for x, y in zip(errors, limits.FP32_LIMITS[baseline], strict=True))
        finally:
            mx.set_cache_limit(previous)
