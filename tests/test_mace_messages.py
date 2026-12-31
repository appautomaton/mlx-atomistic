"""MACE with features of degree 1 and 2 between the layers, on the CPU.

`tests/test_mace.py` runs the exact properties and the comparison with the NumPy version for these
models as well. This file has the tests that only make sense with messages of higher degree, and
the ones that keep saved models with scalar messages unchanged. The limits are in
``tests/helpers/mace_gate_limits.py`` and ``tests/helpers/mace_training_gate_limits.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import mace
from mlx_atomistic.mace import MACEConfig, MACEModel
from mlx_atomistic.mlip_frames import LabeledFrame, frame_statistics
from mlx_atomistic.mlip_graph_train import (
    PotentialTrainingConfig,
    evaluate_potential,
    train_potential,
)
from tests.helpers import mace_gate_limits as limits
from tests.helpers import mace_training_gate_limits as training_limits
from tests.helpers.mace_cases import (
    PUBLISHED_VARIANT,
    TENSORS,
    VECTORS,
    crystal,
    evaluate,
    molecule,
    pair_inputs,
    random_rotation,
    small_config,
)
from tests.helpers.mace_published_form import ordered_products
from tests.helpers.mace_reference import harmonics

MESSAGES = {"vectors": VECTORS, "tensors": TENSORS}
FIXTURES = Path(__file__).parent / "fixtures" / "mace"


@pytest.fixture(scope="module", params=MESSAGES)
def deep_model(request):
    """Return a model whose middle layer takes and gives features of every degree."""
    config = small_config(**MESSAGES[request.param], layers=3, l_max=2)
    return MACEModel(config, seed=3, dtype=mx.float64)


def relative(found, expected):
    """Return the largest error relative to the largest reference value."""
    return np.max(np.abs(np.asarray(found) - expected)) / np.max(np.abs(expected))


# Exact properties.


def representation(turn, degree):
    """Return the matrix that rotates harmonics of one degree, from their values at points."""
    points = np.random.default_rng(0).normal(size=(30, 3))
    before = np.array([harmonics(point, 2)[degree] for point in points])
    after = np.array([harmonics(point @ turn, 2)[degree] for point in points])
    return np.linalg.lstsq(before, after)[0].T


@pytest.mark.parametrize("case", [crystal, molecule])
@pytest.mark.parametrize("change", ["rotation", "inversion", "reflection"])
def test_gate_1_hidden_features_turn_with_the_structure(deep_model, case, change):
    turn = {
        "rotation": random_rotation(5),
        "inversion": -np.eye(3),
        "reflection": -random_rotation(6),
    }[change]
    numbers, positions, cell = case()

    def features(turn):
        moved = None if cell is None else cell @ turn
        inputs = pair_inputs(deep_model, numbers, positions @ turn, moved)
        layers = deep_model._layers(deep_model.parameters, *inputs)
        return [[np.array(block) for block in layer] for layer in layers]

    highest = deep_model.config.message_degree
    before, after = features(np.eye(3)), features(turn)
    assert [len(layer) for layer in before] == [highest + 1, highest + 1, 1]
    for old, new in zip(before, after, strict=True):
        for degree, (given, found) in enumerate(zip(old, new, strict=True)):
            assert given.shape == (len(numbers), 2 * degree + 1, 4)
            expected = np.einsum("mn,anc->amc", representation(turn, degree), given)
            error = relative(found, expected)
            limits.check(f"degree {degree}", error, limits.G1_SYMMETRY_RELATIVE)
            # The check says nothing about features that are zero.
            assert np.abs(given).max() > 1e-3


def test_gate_1_several_images_of_one_neighbor(deep_model):
    """A skewed cell that is smaller than the cutoff gives the values of its repeat."""
    numbers, positions, cell = crystal()
    config = small_config(
        message_degree=deep_model.config.message_degree, mean_neighbors=10.0, cutoff=5.0
    )
    model = MACEModel(config, seed=3, dtype=mx.float64)
    _, pairs, _ = pair_inputs(model, numbers, positions, cell)
    used = np.array(pairs.first) >= 0
    ends = np.stack([np.array(pairs.first)[used], np.array(pairs.second)[used]], axis=1)
    _, images = np.unique(np.sort(ends, axis=1), axis=0, return_counts=True)
    assert images.max() >= 4 and np.any(ends[:, 0] == ends[:, 1])

    energies, forces, virial = evaluate(model, numbers, positions, cell)
    shifts = np.array(list(np.ndindex(2, 2, 2))) @ cell
    repeated = (positions[None] + shifts[:, None]).reshape(-1, 3)
    found, turned, strain = evaluate(model, np.tile(numbers, 8), repeated, 2 * cell)
    error = np.abs(found - np.tile(energies, 8)).max()
    limits.check("energy per atom", error, limits.G1_ADDITIVITY_PER_ATOM)
    limits.check(
        "force", np.abs(turned - np.tile(forces, (8, 1))).max(), limits.G1_FORCE_DIFFERENCE
    )
    limits.check("virial, relative", relative(strain, 8 * virial), limits.G1_SYMMETRY_RELATIVE)


def test_gate_1_a_pair_at_the_cutoff_changes_nothing(deep_model):
    """Energy, forces and force slopes of a cluster are the same with and without that pair.

    Two atoms alone cannot test this for messages of higher degree, because the products with
    features from other neighbors are missing.
    """
    model = deep_model
    numbers, positions, _ = molecule(4)
    direction = np.array([0.48, 0.6, 0.64])
    distance = model.cutoff - limits.G1_CUTOFF_OFFSET
    numbers = np.append(numbers, 14)
    positions = np.concatenate([positions, [positions[0] + distance * direction]])
    species, pairs, vectors = pair_inputs(model, numbers, positions)
    lengths = np.linalg.norm(np.array(vectors), axis=1)
    edge = int(np.argmin(np.abs(lengths - distance)))
    assert abs(lengths[edge] - distance) < 1e-12
    # The new atom has other neighbors, and so has the atom at the cutoff.
    ends = np.array([pairs.first, pairs.second])
    assert all(np.sum(ends[:, lengths < 0.95 * model.cutoff] == end) for end in ends[:, edge])

    def energy(vectors):
        return mx.sum(model.atomic_energies(model.parameters, species, pairs, vectors))

    along = mx.array(np.random.default_rng(1).normal(size=vectors.shape), dtype=mx.float64)
    along = along * (pairs.first[:, None] >= 0)

    def slope(vectors):
        return mx.grad(lambda v: mx.sum(mx.grad(energy)(v) * along))(vectors)

    far = np.array(vectors)
    far[edge] = [2 * model.cutoff, 0, 0]
    without = mx.array(far, dtype=mx.float64)
    for name, function in (("energy", energy), ("force", mx.grad(energy)), ("slope", slope)):
        jump = np.abs(np.array(function(vectors)) - np.array(function(without))).max()
        limits.check(f"{name} jump", jump, limits.G1_CUTOFF_JUMP)


# Derivatives for the training.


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


@pytest.mark.parametrize("case", [crystal, molecule])
def test_gate_3_loss_gradient_matches_differences(deep_model, case):
    """Every parameter tensor moves along a random direction."""
    parameters = deep_model.parameters
    loss = force_loss(deep_model, case())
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


def higher_degree_parts(model):
    """Return views on the weights that exist only for features of degree 1 and 2."""
    config, parts = model.config, {}
    for layer in range(config.layers):
        name = f"layers.{layer}."
        given, wanted = mace._layer_degrees(config, layer)
        for degree in range(1, given + 1):
            parts[f"{name}up.weight", degree] = (degree,)
            paths = [path[1] for path in mace._density_paths(config.l_max, given)]
            parts[f"{name}mix.weight", degree] = (np.flatnonzero(np.array(paths) == degree),)
            if degree <= wanted:
                parts[f"{name}skip.weight", degree] = (slice(None), degree)
        for degree in range(1, wanted + 1):
            parts[f"{name}out.weight", degree] = (degree,)
            degrees = model._products[wanted].degrees
            parts[f"{name}product.weight", degree] = (
                slice(None),
                np.flatnonzero(degrees == degree),
            )
    return parts


def test_every_weight_of_higher_degree_matters(deep_model):
    """Each of them receives a gradient from the forces and changes the energy."""
    structure = molecule(3)
    gradient = mx.grad(force_loss(deep_model, structure))(deep_model.parameters)
    energy = np.sum(evaluate(deep_model, *structure)[0])
    parts = higher_degree_parts(deep_model)
    # up and mix of two layers, out and product of two layers, and skip of the middle layer
    assert len(parts) == 9 * deep_model.config.message_degree
    for (name, _), index in parts.items():
        assert np.all(np.any(np.array(gradient[name])[index] != 0, axis=-1)), name
        changed = {key: np.array(value) for key, value in deep_model.parameters.items()}
        changed[name][index] *= 1.1
        other = MACEModel(deep_model.config, parameters=changed, dtype=mx.float64)
        change = abs(np.sum(evaluate(other, *structure)[0]) - energy)
        assert change > 1e-6 * abs(energy), name


# What messages of higher degree add.


def chain(angle):
    """Return four atoms with fixed bonds and bond angles and one torsion angle.

    Only bonded atoms are within 1.6 Angstrom of each other.
    """
    bond, bend = 1.2, np.deg2rad(110)
    along, across = bond * np.cos(bend), bond * np.sin(bend)
    first = [along, across, 0.0]
    last = [bond - along, across * np.cos(angle), across * np.sin(angle)]
    positions = np.array([first, [0.0, 0.0, 0.0], [bond, 0.0, 0.0], last])
    distances = np.linalg.norm(positions[:, None] - positions, axis=-1)
    assert np.sum(distances < 1.6) == 4 + 6
    return np.array([1, 8, 8, 1]), positions, None


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_only_higher_degrees_are_sensitive_to_a_torsion(degree):
    """No number of scalar layers can tell these chains apart, because each atom sees bonds only.

    This is an amplified fixture for the sensitivity of the equations. It says nothing about the
    size of the effect in a usual model. Whether vectors learn a torsion is the question of
    `test_training_learns_a_torsion_with_vectors_only`, which uses the statistics of its frames.
    """
    # The bonds are close to the cutoff, so the densities are small. With the actual mean of 1.5
    # neighbors, random weights change the energy by 1.9e-6 for L = 1 and 4.9e-6 for L = 2. The
    # first run used a divisor of 1, gave 4.8e-6 and 2.3e-5, and missed the limit of 1e-4. The limit
    # is unchanged. The divisor below gives the first densities a size of one instead.
    config = small_config(cutoff=1.6, layers=3, message_degree=degree, mean_neighbors=0.03)
    model = MACEModel(config, seed=1, dtype=mx.float64)
    angles = np.linspace(0, np.pi, 7)
    energies = np.array([np.sum(evaluate(model, *chain(angle))[0]) for angle in angles])
    change = np.ptp(energies) / np.abs(energies).max()
    mirrored = np.sum(evaluate(model, *chain(-angles[2]))[0])
    assert abs(mirrored - energies[2]) <= limits.G1_SYMMETRY_RELATIVE * abs(energies[2])
    if degree == 0:
        limits.check("change with the torsion", change, limits.G1_SYMMETRY_RELATIVE)
    else:
        print(f"\n  change with the torsion: {change:.1e}", end="")
        assert change >= limits.TORSION_SEEN_RELATIVE


def torsion_energy(positions):
    """Return ``0.2 (1 - cos t) + 0.1 (1 - cos 2 t)`` in eV for the torsion angle ``t``."""
    bonds = positions[1:] - positions[:-1]
    first, second = mx.linalg.cross(bonds[0], bonds[1]), mx.linalg.cross(bonds[1], bonds[2])
    norm = mx.sqrt(mx.sum(first * first) * mx.sum(second * second))
    cosine = mx.sum(first * second) / norm
    return 0.2 * (1 - cosine) + 0.2 * (1 - cosine * cosine)


def test_training_learns_a_torsion_with_vectors_only():
    def frames(angles):
        result = []
        for angle in angles:
            numbers, positions, _ = chain(angle)
            energy, gradient = mx.value_and_grad(torsion_energy)(
                mx.array(positions, dtype=mx.float64)
            )
            forces = -np.array(gradient)
            result.append(LabeledFrame(numbers, positions, energy.item(), forces, "scan"))
        return result

    training = frames(np.linspace(-np.pi, np.pi, 24, endpoint=False) + 0.05)
    validation = frames(np.linspace(-np.pi, np.pi, 9, endpoint=False) + 0.2)
    size = np.sqrt(np.mean(np.concatenate([frame.forces for frame in validation]) ** 2))
    errors = []
    for degree in (0, 1):
        config = MACEConfig(
            **frame_statistics(training, cutoff=1.6).settings(),
            channels=8,
            l_max=2,
            radial_widths=(8,),
            message_degree=degree,
        )
        model = MACEModel(config, seed=0, dtype=mx.float64)
        settings = PotentialTrainingConfig(epochs=100, batch_size=6, learning_rate=0.02)
        train_potential(model, training, config=settings)
        errors.append(evaluate_potential(model, validation).force_rmse / size)
    blind, seeing = errors
    limits.check("force error with vectors", seeing, training_limits.G5_TRIPLET_FORCE_RELATIVE)
    print(f"\n  with scalars only: {blind:.2f}", end="")
    assert blind >= training_limits.G5_BLIND_FORCE_RELATIVE


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64])
def test_gate_5d_restart_repeats_the_unbroken_run(tmp_path, dtype):
    teacher = MACEModel(small_config(**VECTORS), seed=3, dtype=mx.float64)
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


# Initial weights.


@pytest.mark.parametrize("output", [0, 1, 2])
def test_messages_start_with_the_published_size(output):
    """The expected square of a message is the sum over its products, with random weights."""
    l_max = 3
    products = mace._Products(l_max, 3, 2)
    rng = np.random.default_rng(2)
    density = rng.normal(size=(400, (l_max + 1) ** 2))
    values = np.array(products(mx.array(density[..., None], dtype=mx.float64)))[:, :, 0]
    rows = np.repeat(np.arange(products.count), 2 * products.degrees + 1)
    # Many elements give many samples of each weight without large matrices.
    config = MACEConfig(tuple(range(1, 119)), 5.0, channels=16, message_degree=2)
    weights = np.array(MACEModel(config).parameters["layers.0.product.weight"])
    variance = np.mean(weights**2, axis=(0, 2))
    ours = published = 0.0
    for order in (1, 2, 3):
        for k in np.flatnonzero((products.degrees == output) & (products.orders == order)):
            ours += variance[k] * np.mean(values[:, rows == k] ** 2)
        tensors = ordered_products(l_max, order, output)
        tensors = tensors if output else tensors[:, None]
        letters = "abc"[:order]
        factors = ",".join(f"s{letter}" for letter in letters)
        theirs = np.einsum(
            f"pm{letters},{factors}->psm", tensors, *[density] * order, optimize=True
        )
        published += np.sum(np.mean(theirs**2, axis=(1, 2))) / len(theirs) ** 2
    factor = math.sqrt(ours / published)
    print(f"\n  degree {output}: size {math.sqrt(ours):.2f}, ratio {factor:.2f}", end="")
    assert 1 / limits.START_SIZE_FACTOR <= factor <= limits.START_SIZE_FACTOR


# Saved models.


@pytest.mark.parametrize(
    ("name", "changes"),
    [("scalar-v1", {}), ("scalar-v1-published-variant", PUBLISHED_VARIANT)],
    ids=["defaults", "published variant"],
)
def test_scalar_packages_of_the_first_version_are_unchanged(tmp_path, name, changes):
    """The packages and their results come from the code before messages of higher degree.

    That code was commit c0674306. It saved ``MACEModel(small_config(**changes), seed=2)`` and
    evaluated the loaded package in FP64 on the CPU.
    """
    model = MACEModel.load(FIXTURES / name)
    assert model.config == small_config(**changes)
    fresh = MACEModel(small_config(**changes), seed=2)
    assert list(fresh.parameters) == list(model.parameters)
    for key, value in model.parameters.items():
        assert mx.array_equal(fresh.parameters[key], value), key
    # A package that is written now has the same bytes in its description, so older versions of
    # this package can read it.
    model.save(tmp_path / "model")
    written, stored = tmp_path / "model" / "config.json", FIXTURES / name / "config.json"
    assert written.read_bytes() == stored.read_bytes()
    exact = MACEModel.load(FIXTURES / name, dtype=mx.float64)
    results = json.loads((FIXTURES / "scalar-v1-results.json").read_text(encoding="utf-8"))
    for case in (crystal, molecule):
        expected = results["models"][name][case.__name__]
        found = evaluate(exact, *case())
        for quantity, value in zip(("energies", "forces", "virial"), found, strict=True):
            error = relative(value, np.array(expected[quantity]))
            limits.check(quantity, error, limits.G2_OPERATOR_RELATIVE)


@pytest.mark.parametrize(
    ("degree", "change", "message"),
    [
        (0, {"convention": mace.MACE_MESSAGE_CONVENTION}, "do not belong"),
        (1, {"convention": mace.MACE_CONVENTION}, "do not belong"),
        (0, {"settings": {"message_degree": 0}}, "exactly the names"),
        (1, {"settings": {"message_degree": 3}}, "message_degree must be"),
        (1, {"settings": {"message_degree": 2}}, "parameters do not fit"),
    ],
)
def test_settings_and_convention_must_agree(tmp_path, monkeypatch, degree, change, message):
    """The checksums of these packages are valid."""
    model = MACEModel(small_config(message_degree=degree))
    description = model.describe()
    expected = [mace.MACE_CONVENTION, mace.MACE_MESSAGE_CONVENTION][degree]
    assert description["convention"] == expected == f"mlx-atomistic.mace.v{degree + 1}"
    assert ("message_degree" in description["settings"]) == (degree > 0)
    changed = {**description, **change}
    changed["settings"] = {**description["settings"], **change.get("settings", {})}
    monkeypatch.setattr(MACEModel, "describe", lambda self: changed)
    model.save(tmp_path / "model")
    with pytest.raises(ValueError, match=message):
        MACEModel.load(tmp_path / "model")
