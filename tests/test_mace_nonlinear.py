"""Nonlinear interactions of MACE and the parts that came with them, on the CPU.

`tests/test_mace.py` runs the exact properties and the comparison with the NumPy version for these
models as well. This file has the tests that only make sense for the new parts. The limits are in
``tests/helpers/mace_gate_limits.py`` and ``tests/helpers/mace_training_gate_limits.py``.
"""

from __future__ import annotations

import json

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import mace
from mlx_atomistic.mace import MACEConfig, MACEForceTerm, MACEModel
from mlx_atomistic.mlip_frames import LabeledFrame, frame_statistics, split_frames
from mlx_atomistic.mlip_graph import build_candidate_graph, pair_table, stack_pairs
from mlx_atomistic.mlip_graph_train import (
    PotentialTrainingConfig,
    evaluate_potential,
    train_potential,
)
from tests.helpers import mace_gate_limits as limits
from tests.helpers import mace_training_gate_limits as training_limits
from tests.helpers.mace_cases import (
    GENERAL,
    NONLINEAR,
    NONLINEAR_TENSORS,
    TENSORS,
    VECTORS,
    crystal,
    evaluate,
    molecule,
    pair_inputs,
    random_rotation,
    settled_model,
    small_config,
    supercell,
)
from tests.helpers.mace_reference import harmonics, repulsion
from tests.helpers.training_cases import DIAMOND, rattled_frames, three_body

VARIANTS = {"nonlinear": NONLINEAR, "nonlinear tensors": NONLINEAR_TENSORS}


@pytest.fixture(scope="module", params=VARIANTS)
def model(request):
    """Return a model with three layers, so that the middle one has every kind of weight."""
    changes = {**VARIANTS[request.param], "layers": 3, "l_max": 2}
    if "edge_channels" in changes:
        changes["edge_channels"] = (3, 2, 5)
    return settled_model(small_config(**changes))


def relative(found, expected):
    """Return the largest error relative to the largest reference value."""
    return np.max(np.abs(np.asarray(found) - expected)) / np.max(np.abs(expected))


def force_loss(model, structure):
    """Return a loss on energy and forces as a function of the parameters."""
    species, pairs, vectors = pair_inputs(model, *structure)
    target = np.random.default_rng(5).normal(size=(len(structure[0]), 3))
    target = mx.array(target, dtype=model.dtype)

    def loss(parameters):
        (energies,), (gradient,) = mx.vjp(
            lambda v: model.atomic_energies(parameters, species, pairs, v),
            [vectors],
            [mx.ones(species.shape, dtype=model.dtype)],
        )
        return mx.mean(energies) ** 2 + mx.mean((pairs.forces(gradient) - target) ** 2)

    return loss


# Exact properties.


def representation(turn, degree):
    """Return the matrix that rotates harmonics of one degree, from their values at points."""
    points = np.random.default_rng(0).normal(size=(30, 3))
    before = np.array([harmonics(point, 2)[degree] for point in points])
    after = np.array([harmonics(point @ turn, 2)[degree] for point in points])
    return np.linalg.lstsq(before, after)[0].T


@pytest.mark.parametrize("change", ["rotation", "inversion", "reflection"])
def test_gate_1_hidden_features_turn_with_the_structure(model, change):
    turn = {
        "rotation": random_rotation(5),
        "inversion": -np.eye(3),
        "reflection": -random_rotation(6),
    }[change]
    numbers, positions, cell = crystal()

    def features(turn):
        inputs = pair_inputs(model, numbers, positions @ turn, cell @ turn)
        layers = model._layers(model.parameters, *inputs)
        return [[np.array(block) for block in layer] for layer in layers]

    for old, new in zip(features(np.eye(3)), features(turn), strict=True):
        for degree, (given, found) in enumerate(zip(old, new, strict=True)):
            expected = np.einsum("mn,anc->amc", representation(turn, degree), given)
            error = relative(found, expected)
            limits.check(f"degree {degree}", error, limits.G1_SYMMETRY_RELATIVE)
            assert np.abs(given).max() > 1e-3


def test_gate_1_several_images_of_one_neighbor():
    """A skewed cell that is smaller than the cutoff gives the values of its repeat."""
    numbers, positions, cell = crystal()
    model = settled_model(small_config(**{**NONLINEAR, "mean_neighbors": 400.0}, cutoff=5.0))
    energies, forces, virial = evaluate(model, numbers, positions, cell)
    shifts = np.array(list(np.ndindex(2, 2, 2))) @ cell
    repeated = (positions[None] + shifts[:, None]).reshape(-1, 3)
    found, turned, strain = evaluate(model, np.tile(numbers, 8), repeated, 2 * cell)
    error = np.abs(found - np.tile(energies, 8)).max()
    limits.check("energy per atom", error, limits.G1_ADDITIVITY_PER_ATOM)
    limits.check("force", np.abs(turned - np.tile(forces, (8, 1))).max(), 1e-7)
    limits.check("virial, relative", relative(strain, 8 * virial), limits.G1_SYMMETRY_RELATIVE)


def test_gate_1_a_pair_at_the_cutoff_changes_nothing(model):
    """Energy and forces of a cluster are the same with and without that pair.

    The pair also enters the density that divides the message. The force slope goes to zero in
    proportion to the gap, as with one pair alone.
    """
    direction = np.array([0.48, 0.6, 0.64])

    def jumps(gap):
        numbers, positions, _ = molecule(4)
        distance = model.cutoff - gap
        numbers = np.append(numbers, 14)
        positions = np.concatenate([positions, [positions[0] + distance * direction]])
        species, pairs, vectors = pair_inputs(model, numbers, positions)
        lengths = np.linalg.norm(np.array(vectors), axis=1)
        edge = int(np.argmin(np.abs(lengths - distance)))
        assert abs(lengths[edge] - distance) < 1e-12

        def energy(vectors):
            return mx.sum(model.atomic_energies(model.parameters, species, pairs, vectors))

        along = mx.array(np.random.default_rng(1).normal(size=vectors.shape), dtype=mx.float64)
        along = along * (pairs.first[:, None] >= 0)

        def slope(vectors):
            return mx.grad(lambda v: mx.sum(mx.grad(energy)(v) * along))(vectors)

        far = np.array(vectors)
        far[edge] = [2 * model.cutoff, 0, 0]
        without = mx.array(far, dtype=mx.float64)
        return [
            np.abs(np.array(function(vectors)) - np.array(function(without))).max()
            for function in (energy, mx.grad(energy), slope)
        ]

    offset = limits.G1_CUTOFF_OFFSET
    energy, force, nearer = jumps(offset)
    limits.check("energy jump", energy, limits.G1_CUTOFF_JUMP)
    limits.check("force jump", force, limits.G1_CUTOFF_JUMP)
    print(f"\n  slope jump {nearer:.1e} at the offset of gate 1", end="")
    assert nearer / jumps(10 * offset)[2] == pytest.approx(0.1, rel=1e-3)


# Every weight.


def test_gate_3_loss_gradient_matches_differences(model):
    """Every parameter tensor moves along a random direction."""
    parameters = model.parameters
    loss = force_loss(model, crystal())
    gradient = mx.grad(loss)(parameters)
    rng = np.random.default_rng(7)
    for name, value in parameters.items():
        direction = mx.array(rng.normal(size=value.shape), dtype=mx.float64)

        def difference(h, name=name, value=value, direction=direction):
            plus, minus = (
                loss({**parameters, name: value + sign * h * direction}).item() for sign in (1, -1)
            )
            return (plus - minus) / (2 * h)

        expected = (4 * difference(5e-4) - difference(1e-3)) / 3
        found = mx.sum(gradient[name] * direction).item()
        error = abs(found - expected) / abs(expected)
        limits.check(name, error, training_limits.G3_SECOND_DERIVATIVE_RELATIVE)


def test_every_weight_receives_a_gradient_and_changes_the_energy(model):
    structure = molecule(0, atoms=8)
    present = np.searchsorted(model.elements, np.unique(structure[0]))
    assert len(present) == 3
    gradient = mx.grad(force_loss(model, structure))(model.parameters)
    energy = np.sum(evaluate(model, *structure)[0])
    for name, value in model.parameters.items():
        # Each row or matrix counts on its own. The bias of the last readout moves all energies.
        slopes = np.array(gradient[name])
        rows = slopes.reshape(-1, slopes.shape[-1]) if slopes.ndim > 1 else slopes[None]
        assert np.all(np.any(rows != 0, axis=1)), name
        other = {**model.parameters, name: 1.1 * value}
        other = MACEModel(model.config, parameters=other, dtype=mx.float64)
        change = abs(np.sum(evaluate(other, *structure)[0]) - energy)
        assert change > 1e-9 * abs(energy), name
    # The columns of the sender and of the receiver, for each element.
    for network in ("radial", "density"):
        slopes = np.array(gradient[f"layers.1.{network}.0.weight"])
        assert np.all(np.any(slopes != 0, axis=0))


def test_sender_and_receiver_are_different_roles():
    """The radial functions of a pair depend on which of its atoms receives."""
    model = settled_model(small_config(**NONLINEAR))
    count = model.config.bessel_functions
    swapped = {name: np.array(value) for name, value in model.parameters.items()}
    for name in swapped:
        if name.endswith((".radial.0.weight", ".density.0.weight")):
            bessel, sender, receiver = np.split(swapped[name], [count, count + 3], axis=1)
            swapped[name] = np.hstack([bessel, receiver, sender])
    other = MACEModel(model.config, parameters=swapped, dtype=mx.float64)
    for structure, equal in ((crystal(), False), ((np.full(4, 8), *crystal()[1:]), True)):
        energies = [evaluate(m, *structure)[0] for m in (model, other)]
        # With one element, the two tables only enter as their sum.
        assert (relative(*energies) < 1e-12) == equal


# Shared product weights.


def test_shared_product_stays_one_parameter():
    """Copies for each element give the same energy, but they drift apart in training."""
    shared = settled_model(small_config(**NONLINEAR))
    copies = {name: np.array(value) for name, value in shared.parameters.items()}
    for name, value in copies.items():
        if name.endswith("product.weight"):
            assert value.shape[0] == 1
            copies[name] = np.repeat(value, 3, axis=0)
    config = small_config(**{**NONLINEAR, "shared_product": False})
    separate = MACEModel(config, parameters=copies, dtype=mx.float64)
    for found, expected in zip(
        evaluate(shared, *crystal()), evaluate(separate, *crystal()), strict=True
    ):
        assert relative(found, expected) < 1e-13
    name = "layers.0.product.weight"
    joint, split = (
        np.array(mx.grad(force_loss(m, crystal()))(m.parameters)[name]) for m in (shared, separate)
    )
    assert relative(joint[0], split.sum(axis=0)) < 1e-12
    assert relative(split[0], split[1]) > 1e-3


# Repulsion.


def pair_energy(model, kinds, distance):
    species = mx.array(kinds)
    table = pair_table(build_candidate_graph(np.eye(3)[:2], cutoff=2.0, skin=0.0))
    pairs = stack_pairs([table], atoms=2, pairs=1, width=1, dtype=mx.float64)
    direction = mx.array([[0.48, 0.6, 0.64]], dtype=mx.float64)
    return model._repulsion(species, pairs, distance * direction)


@pytest.mark.parametrize("kinds", [(0, 0), (0, 2), (2, 1), (2, 2)])
def test_repulsion_of_two_atoms(kinds):
    config = small_config(**GENERAL)
    model = MACEModel(config, dtype=mx.float64)
    charges = [config.elements[z] for z in kinds]
    reach = sum(config.repulsion_radii[z] for z in kinds)
    for distance in (0.3, 0.9, 1.7, 0.99 * reach, 1.01 * reach):
        found = np.array(pair_energy(model, kinds, mx.array(distance, dtype=mx.float64)))
        expected = 0.5 * repulsion(*charges, distance, reach, config.cutoff_power)
        # The expanded polynomial of the reference cancels close to the end.
        np.testing.assert_allclose(found, [expected, expected], rtol=1e-9, atol=1e-16)

    def energy(distance):
        return mx.sum(pair_energy(model, kinds, distance))

    def value(function, distance):
        return function(mx.array(distance, dtype=mx.float64)).item()

    offset = limits.G1_CUTOFF_OFFSET
    force, slope = mx.grad(energy), mx.grad(mx.grad(energy))
    limits.check("energy at the end", abs(value(energy, reach - offset)), limits.G1_CUTOFF_JUMP)
    limits.check("force at the end", abs(value(force, reach - offset)), limits.G1_CUTOFF_JUMP)
    near, nearer = value(slope, reach - 10 * offset), value(slope, reach - offset)
    assert nearer / near == pytest.approx(0.1, rel=1e-3)
    assert value(energy, reach + offset) == value(slope, reach + offset) == 0.0


def test_repulsion_adds_to_the_energy_without_the_scale_of_the_network():
    settings = {**NONLINEAR, "repulsion_scale": 1.0}
    with_repulsion = settled_model(small_config(**settings))
    half = MACEModel(
        small_config(**{**settings, "repulsion_scale": 0.5}),
        parameters=with_repulsion.parameters,
        dtype=mx.float64,
    )
    without = MACEModel(
        small_config(**{**settings, "repulsion_radii": ()}),
        parameters=with_repulsion.parameters,
        dtype=mx.float64,
    )
    numbers, positions, _ = molecule(2)
    full, middle, none = (
        evaluate(m, numbers, positions)[0] for m in (with_repulsion, half, without)
    )
    radii = dict(zip((1, 8, 14), settings["repulsion_radii"], strict=True))
    expected = np.zeros(len(numbers))
    for i, j in np.ndindex(len(numbers), len(numbers)):
        if i != j:
            distance = np.linalg.norm(positions[i] - positions[j])
            reach = radii[numbers[i]] + radii[numbers[j]]
            expected[i] += 0.5 * repulsion(numbers[i], numbers[j], distance, reach, 5)
    assert np.all(expected > 0)
    assert relative(full - none, expected) < 1e-12
    assert relative(middle - none, 0.5 * expected) < 1e-12


def test_repulsion_does_not_depend_on_the_skin():
    """Radii larger than the cutoff allow are cut there, also for listed pairs beyond it."""
    config = small_config(**{**GENERAL, "repulsion_radii": (1.1, 1.3, 2.5)})
    model = settled_model(config)
    values = [evaluate(model, *crystal(), skin=skin) for skin in (0.0, 1.0)]
    for found, expected in zip(*values, strict=True):
        assert relative(found, expected) < 1e-12


# A new model and its training.


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("edge", [64, 16])
def test_new_models_start_at_a_sensible_size(degree, edge):
    """The features of each degree are neither lost nor large, with normalization from the data."""
    numbers, positions, cell = supercell()
    frame = LabeledFrame(numbers, positions, 0.0, np.ones_like(positions), "a", cell)
    statistics = frame_statistics([frame], cutoff=5.0)
    config = MACEConfig(
        statistics.elements,
        5.0,
        channels=64,
        mean_neighbors=statistics.mean_neighbors,
        nonlinear=True,
        message_degree=degree,
        edge_channels=(edge, edge),
    )
    model = MACEModel(config, seed=1, dtype=mx.float64)
    divisor = np.array(model.parameters["layers.0.divisor.weight"])
    np.testing.assert_allclose(divisor, [statistics.mean_neighbors**0.5, 0.0])
    low, high = limits.START_FEATURE_RANGE
    for layer in model._layers(model.parameters, *pair_inputs(model, numbers, positions, cell)):
        sizes = [float(mx.sqrt(mx.mean(block * block))) for block in layer]
        print("\n  " + ", ".join(f"{size:.2g}" for size in sizes), end="")
        assert all(low <= size <= high for size in sizes)


def test_gate_5c_a_nonlinear_model_learns_a_three_body_potential():
    def potential(positions, cell):
        return three_body(positions, cell, 3.4)

    frames = rattled_frames(potential, DIAMOND, 5.43, 14, count=48, spread=0.10, seed=2)
    training, validation = split_frames(frames, validation_groups=["run3"])
    config = MACEConfig(
        **frame_statistics(training, cutoff=3.4).settings(),
        channels=16,
        radial_widths=(16, 16),
        layers=1,
        l_max=2,
        nonlinear=True,
        edge_channels=(8,),
        shared_product=True,
    )
    model = MACEModel(config, seed=0, dtype=mx.float64)
    settings = PotentialTrainingConfig(epochs=60, batch_size=4, learning_rate=0.02)
    train_potential(model, training, config=settings)
    size = np.sqrt(np.mean(np.concatenate([frame.forces for frame in validation]) ** 2))
    error = evaluate_potential(model, validation).force_rmse / size
    limits.check("three-body force error", error, training_limits.G5_TRIPLET_FORCE_RELATIVE)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64])
def test_gate_5d_restart_repeats_the_unbroken_run(tmp_path, dtype):
    teacher = settled_model(small_config(**NONLINEAR))
    frames = []
    for index in range(4):
        numbers, positions, cell = crystal(index) if index % 2 else molecule(index, atoms=4)
        energies, forces, _ = evaluate(teacher, numbers, positions, cell)
        references = teacher.reference_energies[np.searchsorted(teacher.elements, numbers)]
        energy = float(np.sum(energies + references))
        frames.append(LabeledFrame(numbers, positions, energy, forces, "a", cell))
    settings = PotentialTrainingConfig(epochs=8, batch_size=1, seed=9)

    def run(path, stop=None):
        model = MACEModel(teacher.config, seed=5, dtype=dtype)
        result = train_potential(
            model,
            frames,
            config=settings,
            checkpoint=path,
            on_step=lambda progress: progress.step == stop,
        )
        return result, {name: np.array(value) for name, value in model.parameters.items()}

    unbroken, expected = run(tmp_path / "whole.safetensors")
    first, _ = run(tmp_path / "parts.safetensors", stop=18)
    second, found = run(tmp_path / "parts.safetensors")
    assert (first.steps, second.steps, unbroken.steps) == (18, 32, 32)
    assert second.history == unbroken.history
    start = MACEModel(teacher.config, seed=5, dtype=dtype).parameters
    for name, value in expected.items():
        np.testing.assert_array_equal(found[name], value, err_msg=name)
        assert np.any(value != np.array(start[name])), name


# Settings and files.


def test_settings_choose_the_convention():
    plain = small_config()
    general = {
        "nonlinear": True,
        "edge_channels": (4, 4),
        "shared_product": True,
        "readout": "linear",
        "repulsion_radii": (0.3, 0.7, 1.1),
        "repulsion_scale": 2.0,
    }
    assert set(general) == set(mace._GENERAL_SETTINGS)
    for changes, version in (
        ({}, "v1"),
        (VECTORS, "v2"),
        (TENSORS, "v2"),
        *(({name: value}, "v3") for name, value in general.items()),
    ):
        config = small_config(**changes)
        description = MACEModel(config).describe()
        assert description["convention"] == f"mlx-atomistic.mace.{version}"
        stored = json.loads(json.dumps(description["settings"]))
        assert MACEConfig.from_dict(stored) == config
        assert bool(set(general) & set(stored)) == (version == "v3")
        assert ("message_degree" in stored) == (version != "v1")
    # A file with settings that its version does not have is not one that `save` has written.
    with pytest.raises(ValueError, match="exactly the names"):
        MACEConfig.from_dict({**plain.to_dict(), "nonlinear": False})
    incomplete = small_config(nonlinear=True).to_dict()
    del incomplete["readout"]
    with pytest.raises(ValueError, match="exactly the names"):
        MACEConfig.from_dict(incomplete)


def test_layout_of_a_model_with_the_settings_of_mace_mh_1():
    config = MACEConfig(
        elements=tuple(range(1, 90)),
        cutoff=6.0,
        channels=512,
        bessel_functions=10,
        message_degree=1,
        nonlinear=True,
        edge_channels=(128, 128),
        shared_product=True,
        readout="deep",
        agnesi_radii=(1.0,) * 89,
        repulsion_radii=(1.0,) * 89,
    )
    shapes = mace.parameter_shapes(config)
    expected = {
        "layers.0.up.weight": (128, 512),
        "layers.1.up.weight": (2, 128, 512),
        "layers.0.radial.0.weight": (64, 10 + 2 * 89),
        "layers.0.radial.3.weight": (4 * 128, 64),
        "layers.1.radial.3.weight": (10 * 128, 64),
        "layers.1.radial.3.bias": (10 * 128,),
        "layers.1.radial.2.norm.weight": (64,),
        "layers.1.density.0.weight": (64, 10 + 2 * 89),
        "layers.1.density.1.weight": (1, 64),
        "layers.1.divisor.weight": (2,),
        "layers.0.mix.weight": (4, 512, 128),
        "layers.1.mix.weight": (10, 512, 128),
        "layers.0.gate.weight": (3, 1, 512, 128),
        "layers.1.gate.weight": (3, 2, 512, 128),
        "layers.0.own.weight": (512, 128),
        "layers.1.own.weight": (2, 512, 128),
        "layers.1.own_gate.weight": (3, 512, 128),
        "layers.1.remix.weight": (4, 512, 512),
        "layers.0.skip.weight": (512, 512),
        "layers.0.product.weight": (1, 29, 512),
        "layers.1.product.weight": (1, 13, 512),
        "layers.0.out.weight": (2, 512, 512),
        "readouts.1.1.weight": (16, 16),
        "readouts.1.2.bias": (1,),
    }
    assert {name: shapes[name] for name in expected} == expected
    assert "layers.1.radial.3.norm.weight" not in shapes


def test_force_term_uses_a_nonlinear_model_like_any_other():
    """A reused neighbor list gives the values of a new one, and the virial is symmetric."""
    model = settled_model(small_config(**NONLINEAR))
    numbers, positions, cell = crystal()
    term = MACEForceTerm(model, numbers, skin=0.4)
    rng = np.random.default_rng(3)
    for _ in range(4):
        positions = positions + rng.normal(0, 0.05, positions.shape)
        found = term._derivatives(positions, cell)
        expected = evaluate(model, numbers, positions, cell, skin=0.0)
        assert relative(found[0], expected[0]) < 1e-12
        assert relative(found[1], expected[1]) < 1e-11
    _, _, virial = evaluate(model, numbers, positions, cell)
    assert np.abs(virial - virial.T).max() < 1e-12 * np.abs(virial).max()
