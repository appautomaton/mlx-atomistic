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
from tests.helpers.pet_statistics import (
    LabeledStructure,
    compare_pet_sample_cpu_fp64,
    read_labeled,
)
from tests.helpers.pet_synthetic import SETTINGS, synthetic_weights
from tests.test_pet import CELL, EV, NUMBERS, POSITIONS, cluster, results

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/pet_jax"
XS1 = "pet-mad-xs-v1.6.0"
XS1_FILE = ROOT / "results/models/pet_mad_xs_v1_6_0/original/pet-mad-xs-v1.6.0.ckpt"
XS2 = "pet-mad-xs-v2.0.0"
XS_FILE = ROOT / "results/models/pet_mad_xs_v2_0_0/original/pet-mad-xs-v2.0.0.ckpt"
MAD_FILE = ROOT / "results/models/mad_1_6_r2scan/mad-1.6-r2scan-test.xyz"
MADBENCH = ROOT / "tests/fixtures/madbench2/bulk.extxyz"
PREDICTIONS = FIXTURE / "test_mini_pet-mad-xs-v2.0.npz"
# First 3 stress-labeled and 3 non-stress-labeled 3D periodic structures with natoms <= 6 in
# numpy.random.default_rng(limits.P9_SEED).permutation(limits.P9_STRUCTURES), selected strictly
# by input header metadata (natoms, pbc, presence of stress key) without inspecting DFT values.
MATCHED_MAD_PLACES = (20425, 18941, 18136, 8900, 7119, 5550)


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


@pytest.fixture(scope="module")
def madbench_bulk():
    assert hashlib.sha256(MADBENCH.read_bytes()).hexdigest() == (
        "21045f44a7fd125c2e8b803821efcb63265c0792ef1cdf9de65713223fcf771a"
    )
    return read_labeled(MADBENCH, range(6), 6)


def test_madbench_source_ids_and_energy_labels(madbench_bulk):
    assert [(row.subset, row.frame_id) for row in madbench_bulk] == [
        ("matpes", "mvt-r0712"),
        ("matpes", "mvt-r1042"),
        ("matpes", "mvt-r0484"),
        ("omat24", "omat24-r1939"),
        ("omat24", "omat24-r0768"),
        ("omat24", "omat24-r2013"),
    ]
    first = madbench_bulk[0]
    assert first.atomization_energy == -54.1392557693398
    assert first.atomization_energy_sp == -23.7572302545


@pytest.mark.data
def test_xs2_reference_energy_and_crystal(xs_weights, madbench_bulk):
    assert hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest() == (
        "b13f682730b05314a0abf5ea016905a60fc906bb15bd4861bc03d218f401cc5f"
    )
    _check_crystal(xs_weights, mx.float64)
    # Same bulk calculation, two free-atom references. The network cancels.
    assert xs_weights.nsp_composition_energies is not None
    shifts = xs_weights.composition_energies - xs_weights.nsp_composition_energies
    types = np.asarray(xs_weights.config.atomic_types)
    for item in madbench_bulk:
        rows = np.searchsorted(types, item.numbers)
        np.testing.assert_array_equal(types[rows], item.numbers)
        source_shift = item.atomization_energy_sp - item.atomization_energy
        # The checkpoint stores both composition tables in float32.
        assert shifts[rows].mean() == pytest.approx(source_shift / len(rows), abs=1e-6)

    # Exercise the public API on one cell, including the full virial.
    item = madbench_bulk[0]
    default = PETForceTerm(xs_weights, item.numbers, dtype=mx.float64)
    other = PETForceTerm(xs_weights, item.numbers, dtype=mx.float64, energy_reference="nsp")
    args = item.positions, item.cell
    diff = (default.per_atom_energies(*args) - other.per_atom_energies(*args)) / EV
    np.testing.assert_allclose(
        diff, shifts[np.searchsorted(types, item.numbers)], rtol=0, atol=1e-12
    )
    for a, b in zip(
        default.energy_forces_virial(*args), other.energy_forces_virial(*args), strict=True
    ):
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


def test_cpu_fp64_observable_conventions_and_negative_controls_in_ram(monkeypatch):
    """Verify RAM XYZ parsing, CPU FP64 observable units/offset, and negative controls."""
    cols = "Properties=species:S:1:pos:R:3:forces:R:3"
    lat = 'Lattice="4.0 0.3 0.0 0.0 4.2 0.2 0.0 0.0 4.4"'
    stress_txt = 'stress="0.01 -0.002 0.0 -0.002 0.02 0.001 0.0 0.001 -0.015"'
    stream = io.StringIO(
        f'2\n{lat} {cols} {stress_txt} frame_id=11 subset=mc3d_rattled '
        'atomization_energy=-3.0 pbc="T T T"\nSi 0 0 0 1 0 0\nO 1.6 0.2 0.1 -1 0 0\n'
        f'2\n{lat} {cols} frame_id=12 subset=mc3d atomization_energy=-3.0 pbc="T T T"\n'
        "Si 0 0 0 0 1 0\nO 1.7 0.1 0.2 0 -1 0\n"
    )
    parsed = read_labeled(stream, [0, 1], 2)
    assert [(item.subset, item.frame_id) for item in parsed] == [("mc3d_rattled", 11), ("mc3d", 12)]
    assert parsed[0].stress is not None and parsed[1].stress is None
    with pytest.raises(ValueError, match="symmetric"):
        read_labeled(
            io.StringIO(
                f'1\n{lat} {cols} stress="0 1 0 0 0 0 0 0 0" frame_id=0 subset=s '
                'atomization_energy=-1.0 pbc="T T T"\nSi 0 0 0 0 0 0\n'
            ),
            [0],
            1,
        )

    raw = synthetic_weights()
    cfg = replace(raw.config, smooth_attention_cutoff=True, neighbor_range=(8, 32))
    weights = replace(raw, config=cfg, nsp_composition_energies=raw.composition_energies - 0.8)
    term = PETForceTerm(
        weights,
        NUMBERS,
        pbc=(True, True, True),
        solver="upstream",
        dtype=mx.float64,
        num_neighbors=8,
        energy_reference="nsp",
    )
    energy_kj, forces_kj, virial_kj = term.energy_forces_virial(POSITIONS, CELL)
    mx.eval(energy_kj, forces_kj, virial_kj)
    ae_ev = float(term.per_atom_energies(POSITIONS, CELL).sum()) / EV
    assert ae_ev == pytest.approx(float(energy_kj) / EV + float(term._composition.sum()), abs=1e-13)
    forces_ev = np.asarray(forces_kj, dtype=np.float64) / EV
    virial_np = np.asarray(virial_kj, dtype=np.float64)
    volume = abs(float(np.linalg.det(CELL)))
    stress_ev = -0.5 * (virial_np + virial_np.T) / (EV * volume)
    sample = [
        LabeledStructure(
            "mc3d_rattled", NUMBERS, POSITIONS, CELL, (True,) * 3, ae_ev, forces_ev, 1, stress_ev
        ),
        LabeledStructure("mc3d", NUMBERS, POSITIONS, CELL, (True,) * 3, ae_ev, forces_ev, 2, None),
    ]

    routes = []
    orig_attn = PETModel._attention

    def spy(self, name, tokens, bias):
        routes.append((mx.default_device().type, tokens.dtype))
        return orig_attn(self, name, tokens, bias)

    monkeypatch.setattr(PETModel, "_attention", spy)
    matched = compare_pet_sample_cpu_fp64(
        weights, sample, num_neighbors=8, energy_reference="nsp", solver="upstream"
    )
    assert routes and set(routes) == {(mx.DeviceType.cpu, mx.float64)}
    assert matched[0].energy_mae_mev_per_atom < 1e-9
    assert matched[0].force_mae_mev_per_angstrom < 1e-9
    assert matched[0].stress_mae_mev_per_angstrom3 is not None
    assert matched[0].stress_mae_mev_per_angstrom3 < 1e-9
    assert matched[1].stress_mae_mev_per_angstrom3 is None

    # The default v2 reference needs its own label. Cross the first label deliberately.
    routes.clear()
    with pytest.raises(ValueError, match="atomization_energy_sp"):
        compare_pet_sample_cpu_fp64(weights, sample, num_neighbors=8)
    assert not routes
    dual = [
        replace(sample[0], atomization_energy_sp=ae_ev),
        replace(sample[1], atomization_energy_sp=ae_ev + 0.8 * len(NUMBERS)),
    ]
    crossed, aligned = compare_pet_sample_cpu_fp64(
        weights, dual, num_neighbors=8, energy_reference="default", solver="upstream"
    )
    assert crossed.energy_mae_mev_per_atom == pytest.approx(800.0, abs=1e-9)
    assert crossed.force_mae_mev_per_angstrom < 1e-9
    assert crossed.stress_mae_mev_per_angstrom3 < 1e-9
    assert aligned.energy_mae_mev_per_atom < 1e-9

    mean_abs_stress = float(np.mean(np.abs(stress_ev)))
    assert mean_abs_stress > 0.0
    flipped = compare_pet_sample_cpu_fp64(
        weights,
        [replace(sample[0], stress=-stress_ev)],
        num_neighbors=8,
        energy_reference="nsp",
        solver="upstream",
    )
    assert flipped[0].stress_mae_mev_per_angstrom3 == pytest.approx(
        2e3 * mean_abs_stress, rel=1e-12
    )

    unscaled = compare_pet_sample_cpu_fp64(
        weights,
        [replace(sample[0], forces=forces_ev * EV)],
        num_neighbors=8,
        energy_reference="nsp",
        solver="upstream",
    )
    assert unscaled[0].force_mae_mev_per_angstrom > 1e3 * float(np.mean(np.abs(forces_ev)))


@pytest.mark.data
def test_xs_v2_vs_v1_6_matched_mad_sample_cpu_fp64(xs_weights, monkeypatch):
    """Compare PET-MAD XS v2.0.0 and v1.6.0 on six predetermined MAD-1.6 crystals in CPU FP64."""
    if not XS1_FILE.is_file():
        pytest.skip("PET-MAD XS v1.6.0 checkpoint is not installed")
    if not MAD_FILE.is_file():
        pytest.skip("mad-1.6-r2scan-test.xyz is not installed")
    assert MAD_FILE.stat().st_size == limits.P9_FILE_BYTES
    with open(MAD_FILE, "rb") as raw_file:
        assert hashlib.file_digest(raw_file, "sha256").hexdigest() == limits.P9_FILE_SHA256

    xs1_weights = load_pet_checkpoint(XS1_FILE, XS1)
    sample = read_labeled(MAD_FILE, MATCHED_MAD_PLACES, limits.P9_STRUCTURES)
    assert [(item.subset, item.frame_id, len(item.numbers)) for item in sample] == [
        ("mc3d_rattled", 30634, 4),
        ("mc3d_rattled", 13769, 6),
        ("mc3d_rattled", 4210, 4),
        ("binary_random", 80433, 3),
        ("binary_random", 60491, 3),
        ("binary_random", 43298, 2),
    ]

    routes = []
    orig_attn = PETModel._attention

    def spy(self, name, tokens, bias):
        routes.append((mx.default_device().type, tokens.dtype))
        return orig_attn(self, name, tokens, bias)

    monkeypatch.setattr(PETModel, "_attention", spy)
    v16_errors = compare_pet_sample_cpu_fp64(xs1_weights, sample, solver="upstream")
    v20_errors = compare_pet_sample_cpu_fp64(
        xs_weights, sample, num_neighbors=16, energy_reference="nsp", solver="upstream"
    )
    assert routes and set(routes) == {(mx.DeviceType.cpu, mx.float64)}

    for model_errors in (v16_errors, v20_errors):
        for idx, row in enumerate(model_errors):
            assert row.energy_mae_mev_per_atom < 100.0
            assert row.force_mae_mev_per_angstrom < 250.0
            if idx < 3:
                assert row.stress_mae_mev_per_angstrom3 is not None
                assert row.stress_mae_mev_per_angstrom3 < 10.0
            else:
                assert row.stress_mae_mev_per_angstrom3 is None

    # Negative control 1: spin-polarized v2 default zero mismatches non-spin-polarized labels.
    crossed = [replace(item, atomization_energy_sp=item.atomization_energy) for item in sample]
    v20_sp_errors = compare_pet_sample_cpu_fp64(
        xs_weights, crossed, num_neighbors=16, energy_reference="default", solver="upstream"
    )
    for matched_row, sp_row in zip(v20_errors, v20_sp_errors, strict=True):
        assert sp_row.energy_mae_mev_per_atom > 500.0
        assert sp_row.force_mae_mev_per_angstrom == pytest.approx(
            matched_row.force_mae_mev_per_angstrom, abs=1e-12
        )
        if matched_row.stress_mae_mev_per_angstrom3 is None:
            assert sp_row.stress_mae_mev_per_angstrom3 is None
        else:
            assert sp_row.stress_mae_mev_per_angstrom3 == pytest.approx(
                matched_row.stress_mae_mev_per_angstrom3, abs=1e-12
            )

    # Negative control 2: flipping the virial-to-stress sign breaks every stress-labeled crystal.
    flipped_sample = [replace(item, stress=-item.stress) for item in sample[:3]]
    v20_flipped = compare_pet_sample_cpu_fp64(
        xs_weights, flipped_sample, num_neighbors=16, energy_reference="nsp", solver="upstream"
    )
    for matched_row, flipped_row in zip(v20_errors[:3], v20_flipped, strict=True):
        assert (
            flipped_row.stress_mae_mev_per_angstrom3
            > 10.0 * matched_row.stress_mae_mev_per_angstrom3
        )
