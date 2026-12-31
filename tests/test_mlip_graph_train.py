"""Data, optimizer, restart and convergence of the model-independent trainer on the CPU.

The limits of gate 5 are in ``tests/helpers/mace_training_gate_limits.py``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import _admission, mlip_frames, mlip_graph_train
from mlx_atomistic.mace import MACEConfig, MACEModel
from mlx_atomistic.mlip_frames import (
    LabeledFrame,
    frame_statistics,
    frames_from_dataset,
    read_extxyz,
    split_frames,
)
from mlx_atomistic.mlip_graph_train import (
    PotentialTrainingConfig,
    evaluate_potential,
    train_potential,
)
from mlx_atomistic.mlip_train import BOHR_TO_ANGSTROM, EV_TO_KJ_MOL, MLIPDataset
from tests.helpers import mace_training_gate_limits as limits
from tests.helpers.mace_cases import crystal, evaluate, molecule, small_config, with_parameters
from tests.helpers.mace_gate_limits import check
from tests.helpers.training_cases import (
    DIAMOND,
    FCC,
    lennard_jones,
    rattled_frames,
    three_body,
)


def labeled(model, structures):
    """Label structures with a model, in the units of the trainer."""
    frames = []
    for index, (numbers, positions, cell) in enumerate(structures):
        energies, forces, _ = evaluate(model, numbers, positions, cell)
        references = model.reference_energies[np.searchsorted(model.elements, numbers)]
        energy = float(np.sum(energies + references))
        frames.append(LabeledFrame(numbers, positions, energy, forces, f"run{index % 3}", cell))
    return frames


def mixed_structures(count=6):
    """Return molecules of different size and small crystals in turn."""
    return [crystal(i) if i % 2 else molecule(i, atoms=3 + i) for i in range(count)]


@pytest.fixture(scope="module")
def teacher():
    return MACEModel(small_config(), seed=3, dtype=mx.float64)


@pytest.fixture(scope="module")
def frames(teacher):
    return labeled(teacher, mixed_structures())


class PairModel:
    """Smallest model with the interface of the trainer, a Morse-like pair energy."""

    cutoff = 4.0
    elements = (1, 8, 14)
    reference_energies = np.array([1.0, 2.0, 3.0])
    dtype = mx.float64

    def __init__(self, depth=(0.2, 0.5, 0.3), rate=1.1):
        self.parameters = {
            "depth": mx.array(depth, dtype=mx.float64),
            "rate": mx.array([rate], dtype=mx.float64),
        }

    def atomic_energies(self, parameters, species, pairs, vectors):
        r = mx.sqrt(mx.sum(vectors * vectors, axis=-1))
        gate = mx.where(r < self.cutoff, (1 - r / self.cutoff) ** 3, 0.0)
        values = gate * mx.exp(-parameters["rate"] * r)
        near = mx.sum(values[pairs.slots] * mx.abs(pairs.signs), axis=1)
        return parameters["depth"][species] * near

    def workspace_bytes(self, atoms, pairs, *, training):
        return 1000 * (atoms + pairs)

    def describe(self):
        return {"model": "pair test"}


# Data.


def write_xyz(path, frames, *, length=1.0, energy=1.0, group="config"):
    symbols = {1: "H", 8: "O", 14: "Si"}
    lines = []
    for frame in frames:
        lattice = ""
        if frame.cell is not None:
            values = " ".join(f"{float(v) / length!r}" for v in frame.cell.ravel())
            flags = " ".join("FT"[flag] for flag in frame.pbc)
            lattice = f'Lattice="{values}" pbc="{flags}" '
        lines += [str(len(frame.atomic_numbers))]
        lines += [
            f"{lattice}Properties=species:S:1:pos:R:3:tag:I:1:REF_forces:R:3 "
            f'REF_energy={frame.energy / energy!r} {group}="{frame.group}"'
        ]
        for z, x, f in zip(frame.atomic_numbers, frame.positions, frame.forces, strict=True):
            numbers = [float(v) / length for v in x]
            forces = [float(v) * length / energy for v in f]
            row = [symbols[int(z)], *map(repr, numbers), "7", *map(repr, forces)]
            lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


XYZ_KEYS = {"energy_key": "REF_energy", "forces_key": "REF_forces"}


@pytest.mark.parametrize(
    ("length_unit", "energy_unit", "length", "energy"),
    [("angstrom", "eV", 1.0, 1.0), ("bohr", "hartree", BOHR_TO_ANGSTROM, 27.211386245988)],
)
def test_extended_xyz_uses_explicit_units(
    tmp_path, frames, length_unit, energy_unit, length, energy
):
    slab = replace(frames[1], pbc=(True, True, False), group="a slab")
    given = [*frames, slab]
    path = write_xyz(tmp_path / "data.xyz", given, length=length, energy=energy)
    units = {"length_unit": length_unit, "energy_unit": energy_unit}
    found = read_extxyz(path, **units, **XYZ_KEYS, group_key="config")
    assert [f.group for f in found] == [f.group for f in given]
    assert found[-1].pbc == (True, True, False)
    assert found[0].cell is None
    for new, old in zip(found, given, strict=True):
        np.testing.assert_array_equal(new.atomic_numbers, old.atomic_numbers)
        np.testing.assert_allclose(new.positions, old.positions, rtol=1e-12)
        np.testing.assert_allclose(new.forces, old.forces, rtol=1e-8)
        np.testing.assert_allclose(new.energy, old.energy, rtol=1e-8)
    assert {f.group for f in read_extxyz(path, **units, **XYZ_KEYS)} == {"data"}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("REF_energy=", "energy=", "frame 0.*REF_energy"),
        ("pos:R:3", "place:R:3", "frame 0.*pos"),
        ("\nO ", "\nXx ", "unknown elements"),
        ("tag:I:1", "tag:I:2", "columns"),
        ('config="run0"', "", "config"),
    ],
)
def test_extended_xyz_reports_incomplete_frames(tmp_path, frames, old, new, message):
    path = write_xyz(tmp_path / "data.xyz", frames)
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_extxyz(path, length_unit="angstrom", energy_unit="eV", **XYZ_KEYS, group_key="config")
    with pytest.raises(ValueError, match="length_unit"):
        read_extxyz(path, length_unit="pm", energy_unit="eV")


def test_element_symbols_match_the_table_of_the_importers():
    from mlx_atomistic.prep.topology_import import _ELEMENT_SYMBOLS

    assert tuple(mlip_frames._SYMBOLS.split()) == _ELEMENT_SYMBOLS[1:]


def test_split_keeps_trajectories_together(frames):
    training, validation = split_frames(frames, validation_groups=["run1"])
    assert {f.group for f in validation} == {"run1"}
    assert {f.group for f in training} == {"run0", "run2"}
    training, validation = split_frames(frames, validation_fraction=0.3, seed=4)
    assert not {f.group for f in training} & {f.group for f in validation}
    assert len(training) + len(validation) == len(frames) and len(validation) >= 2
    copied = [*frames, replace(frames[0], group="copy")]
    with pytest.raises(ValueError, match="also in training"):
        split_frames(copied, validation_groups=["copy"])
    with pytest.raises(ValueError, match="one set empty"):
        split_frames([replace(f, group="all") for f in frames], validation_fraction=0.2)
    with pytest.raises(ValueError, match="unknown groups"):
        split_frames(frames, validation_groups=["run9"])


def test_statistics_and_rectangular_datasets(frames):
    counts = np.array([[2, 1, 0], [1, 3, 1], [0, 2, 2], [4, 0, 1]])
    energies = counts @ np.array([-13.6, -2041.0, -7880.0])
    made = [
        LabeledFrame(np.repeat([1, 8, 14], n), np.outer(np.arange(n.sum()), [1.5, 0, 0]), e, f, "a")
        for n, e in zip(counts, energies, strict=True)
        for f in [np.full((n.sum(), 3), 2.0)]
    ]
    found = frame_statistics(made, cutoff=2.0)
    np.testing.assert_allclose(found.reference_energies, [-13.6, -2041.0, -7880.0], rtol=1e-10)
    assert (found.elements, found.scale) == ((1, 8, 14), 2.0)
    assert abs(found.shift) < 1e-8
    # Each chain of n atoms has n - 1 neighboring pairs.
    assert found.mean_neighbors == pytest.approx(2 * (counts.sum() - 4) / counts.sum())
    config = MACEConfig(**found.settings(), channels=8)
    assert (config.cutoff, config.mean_neighbors) == (2.0, found.mean_neighbors)
    given = frame_statistics(
        made, cutoff=2.0, reference_energies={1: -13.6, 8: -2042.0, 14: -7880.0}
    )
    assert given.shift == pytest.approx(np.mean(counts[:, 1] / counts.sum(axis=1)))
    with pytest.raises(ValueError, match="no value"):
        frame_statistics(made, cutoff=2.0, reference_energies={1: 0.0})

    dataset = MLIPDataset.from_arrays(
        [8, 1],
        np.ones((2, 2, 3)) * [[[0.1]], [[0.2]]],
        [1.0, 2.0],
        np.ones((2, 2, 3)),
        group_ids=["a", "b"],
        length_unit="nm",
        energy_unit="kJ/mol",
    )
    converted = frames_from_dataset(dataset)
    assert [f.group for f in converted] == ["a", "b"]
    np.testing.assert_allclose(converted[1].positions, 2.0)
    np.testing.assert_allclose(converted[1].energy, 2.0 / EV_TO_KJ_MOL)
    np.testing.assert_allclose(converted[1].forces, 0.1 / EV_TO_KJ_MOL)


def test_frames_reject_invalid_input(teacher, frames):
    good = frames[1]
    for changes in (
        {"forces": good.forces[:2]},
        {"energy": float("nan")},
        {"group": " "},
        {"cell": None, "pbc": (True, True, True)},
        {"weight": -1.0},
        {"positions": np.full((4, 3), np.inf)},
    ):
        with pytest.raises(ValueError, match="must|needs|invalid"):
            replace(good, **changes)
    with pytest.raises(ValueError, match=r"frame 0.*closer"):
        squeezed = replace(good, positions=0.05 * good.positions, cell=None, pbc=None)
        evaluate_potential(teacher, [squeezed])
    with pytest.raises(ValueError, match=r"frame 0.*elements \[6\]"):
        evaluate_potential(teacher, [replace(good, atomic_numbers=np.array([6, 8, 1, 14]))])


# Batches.


def test_batches_cover_every_frame_with_few_shapes(teacher):
    structures = [molecule(i, atoms=3 + i % 12) for i in range(37)]
    frames = [LabeledFrame(n, x, 0.0, np.ones_like(x), "a", c) for n, x, c in structures]
    batches = mlip_graph_train._Batches(frames, teacher, 4)
    assert len(batches) == 10
    assert len(set(batches.shapes)) <= mlip_graph_train._SHAPE_LIMIT + 1
    seen = []
    for epoch in range(3):
        order = batches.order(5, epoch)
        assert len(order) == 10
        assert sorted(np.concatenate([part for part, _ in order]).tolist()) == list(range(37))
        assert {shape for _, shape in order} <= set(batches.shapes)
        for part, shape in order:
            assert sum(len(structures[i][0]) for i in part) <= shape.atoms
            assert sum(len(batches.items[i].table.first) for i in part) <= shape.pairs
            batches.load(part, shape)
        seen.append([part.tolist() for part, _ in order])
    # The order depends on the seed and the epoch, and on nothing else.
    assert seen[0] != seen[1]
    again = mlip_graph_train._Batches(frames, teacher, 4)
    assert [part.tolist() for part, _ in again.order(5, 1)] == seen[1]
    assert [part.tolist() for part, _ in again.order(6, 1)] != seen[1]


def test_loss_and_errors_follow_their_definition(teacher, frames):
    """Padding, batching and frame weights do not change the sums."""
    student = MACEModel(teacher.config, seed=11, dtype=mx.float64)
    weighted = [replace(f, weight=w) for f, w in zip(frames, (1, 2, 0.5, 1, 0, 3), strict=True)]
    energy_errors, force_errors, atoms = [], [], []
    for frame in frames:
        energies, forces, _ = evaluate(student, frame.atomic_numbers, frame.positions, frame.cell)
        species = np.searchsorted(student.elements, frame.atomic_numbers)
        target = frame.energy - student.reference_energies[species].sum()
        energy_errors.append((energies.sum() - target) / len(species))
        force_errors.append(forces - frame.forces)
        atoms.append(len(species))
    config = PotentialTrainingConfig(energy_weight=3.0, force_weight=7.0)
    evaluator = mlip_graph_train._Evaluator(student, config)
    batches = mlip_graph_train._Batches(weighted, student, 6)
    [batch] = batches.order(None, 0)
    loss, _, _ = evaluator(student.parameters, {}, batches, batch, training=True)
    weights = [frame.weight for frame in weighted]
    expected = 3.0 * np.mean(np.multiply(weights, np.square(energy_errors)))
    squares = [w * np.sum(e**2) for w, e in zip(weights, force_errors, strict=True)]
    expected += 7.0 * np.sum(squares) / (3 * sum(atoms))
    assert loss.item() == pytest.approx(expected, rel=1e-12)

    kept = [i for i, weight in enumerate(weights) if weight > 0]
    components = np.concatenate([force_errors[i].ravel() for i in kept])
    for size in (1, 4):
        found = evaluate_potential(student, weighted, batch_size=size)
        assert found.energy_mae == pytest.approx(np.mean(np.abs(energy_errors)[kept]), rel=1e-12)
        assert found.force_mae == pytest.approx(np.mean(np.abs(components)), rel=1e-12)
        assert found.force_rmse == pytest.approx(np.sqrt(np.mean(components**2)), rel=1e-12)


def test_large_reference_energies_do_not_change_the_training(frames):
    """Reference energies are subtracted in FP64, so FP32 weights see the same numbers."""
    results = []
    for offset in (0.0, 1.0e6):
        config = small_config()
        references = tuple(e + offset for e in config.reference_energies)
        moved = [replace(f, energy=f.energy + offset * len(f.atomic_numbers)) for f in frames]
        model = MACEModel(replace(config, reference_energies=references), seed=1)
        train_potential(model, moved, config=PotentialTrainingConfig(epochs=2, batch_size=3))
        results.append({name: np.array(value) for name, value in model.parameters.items()})
    for name, value in results[0].items():
        np.testing.assert_allclose(results[1][name], value, rtol=1e-4, atol=1e-5, err_msg=name)


# Optimizer.


@pytest.mark.parametrize("amsgrad", [True, False])
def test_adam_matches_a_numpy_version(amsgrad):
    rng = np.random.default_rng(0)
    values = {"a.weight": rng.normal(size=(3, 2)), "b.weight": rng.normal(size=4)}
    config = PotentialTrainingConfig(
        amsgrad=amsgrad, weight_decay={"b.*": 0.05, "*": 0.0}, clip_norm=1.5
    )
    optimizer = mlip_graph_train._Adam(config, list(values))
    parameters = {name: mx.array(value, dtype=mx.float64) for name, value in values.items()}
    moments = optimizer.start(parameters)
    mean, square, largest = ({k: np.zeros_like(v) for k, v in values.items()} for _ in range(3))
    for step in range(1, 101):
        # The size of the gradient falls, so that AMSGrad and Adam differ.
        slopes = {name: rng.normal(size=v.shape) * 3 / step for name, v in values.items()}
        rate = 0.01 / step
        parameters, moments = optimizer(
            parameters,
            {name: mx.array(value, dtype=mx.float64) for name, value in slopes.items()},
            moments,
            step,
            rate,
        )
        norm = math.sqrt(sum(np.sum(v**2) for v in slopes.values()))
        for name, value in values.items():
            slope = slopes[name] * min(1.0, 1.5 / (norm + 1e-6))
            slope = slope + (0.05 if name.startswith("b") else 0.0) * value
            mean[name] = 0.9 * mean[name] + 0.1 * slope
            square[name] = 0.999 * square[name] + 0.001 * slope**2
            largest[name] = np.maximum(largest[name], square[name])
            second = (largest if amsgrad else square)[name] / (1 - 0.999**step)
            values[name] = value - rate * mean[name] / (1 - 0.9**step) / (np.sqrt(second) + 1e-8)
    for name, value in values.items():
        np.testing.assert_allclose(np.array(parameters[name]), value, rtol=1e-12)


def test_weight_average_follows_a_slow_ramp_in_fp32():
    """A stored FP32 average stops at a distance of about ``eps / (1 - decay)``."""
    decay, count = 0.9999, 20_000
    start = np.linspace(0.6, 1.9, 7)
    ramp = start[None] * (1 + 4e-9 * np.arange(count + 1)[:, None])
    weights = ramp.astype(np.float32)
    exact, stored = weights[0].astype(np.float64), weights[0].copy()
    offset, factor = {"w": mx.zeros(7)}, mx.array(decay)
    for step in range(count):
        new = weights[step + 1]
        exact = decay * exact + (1 - decay) * new
        stored = np.float32(decay) * stored + np.float32(1 - decay) * new
        offset = mlip_graph_train._follow_average(
            offset, {"w": mx.array(weights[step])}, {"w": mx.array(new)}, factor
        )
        if step % 500 == 0:
            mx.eval(offset)
    average = weights[-1].astype(np.float64) + np.array(offset["w"])
    movement = np.abs(exact - weights[0])
    assert np.max(np.abs(average - exact) / movement) < 0.01
    assert np.max(np.abs(stored - exact) / movement) > 0.1


@pytest.mark.parametrize(
    "changes",
    [
        {"epochs": 0},
        {"learning_rate": 0.0},
        {"energy_weight": 0.0, "force_weight": 0.0},
        {"average_decay": 1.0},
        {"schedule": "step"},
        {"weight_decay": {"*": -1.0}},
        {"clip_norm": 0.0},
        {"amsgrad": 1},
    ],
)
def test_training_config_rejects_invalid_settings(changes):
    with pytest.raises(ValueError, match="must|invalid"):
        PotentialTrainingConfig(**changes)


def test_patterns_select_the_trained_parameters(teacher, frames):
    model = with_parameters(teacher, teacher.parameters)
    config = PotentialTrainingConfig(epochs=1, batch_size=2, trainable=("readouts.*",))
    train_potential(model, frames, config=replace(config, energy_weight=5.0, learning_rate=0.1))
    for name, value in teacher.parameters.items():
        same = bool(mx.array_equal(model.parameters[name], value))
        assert same != name.startswith("readouts."), name
    for changes in ({"trainable": ("none",)}, {"weight_decay": {"none": 0.1}}):
        with pytest.raises(ValueError, match="no parameter matches"):
            train_potential(model, frames, config=replace(config, **changes))


# Gate 5.


def test_any_model_with_the_interface_can_be_trained(tmp_path):
    exact = PairModel()
    structures = mixed_structures(9)
    frames = []
    for numbers, positions, cell in structures:
        blank = LabeledFrame(numbers, positions, 0.0, np.zeros_like(positions), "a", cell)
        batches = mlip_graph_train._Batches([blank], exact, 1)
        [batch] = batches.order(None, 0)
        data = batches.load(*batch)
        pairs = mlip_graph_train.PairList(*data["pairs"])
        (energies,), (slope,) = mx.vjp(
            lambda v, d=data, p=pairs: exact.atomic_energies(exact.parameters, d["species"], p, v),
            [data["vectors"]],
            [mx.ones(data["species"].shape, dtype=mx.float64)],
        )
        count = len(numbers)
        total = (
            np.array(energies)[:count].sum()
            + exact.reference_energies[np.searchsorted(exact.elements, numbers)].sum()
        )
        forces = np.array(pairs.forces(slope))[:count]
        frames.append(LabeledFrame(numbers, positions, float(total), forces, "a", cell))
    model = PairModel(depth=(0.4, 0.4, 0.4), rate=0.7)
    config = PotentialTrainingConfig(epochs=400, batch_size=3, learning_rate=0.03, seed=1)
    result = train_potential(model, frames, config=config, checkpoint=tmp_path / "run.safetensors")
    assert result.finished and result.steps == 1200
    for name, value in exact.parameters.items():
        np.testing.assert_allclose(np.array(model.parameters[name]), np.array(value), rtol=1e-2)


def test_gate_5a_linear_readouts_reach_the_least_squares_minimum():
    """With all other weights fixed, energies and forces are linear in the first readout."""

    def potential(positions, cell):
        return lennard_jones(positions, cell, 3.5, epsilon=0.3, sigma=2.2)

    frames = rattled_frames(potential, FCC[:1], 2.7, 14, count=8, spread=0.12, seed=1)
    config = small_config(elements=(14,), reference_energies=(0.0,), shift=0.0, channels=8)
    start = MACEModel(config, seed=4, dtype=mx.float64).parameters
    start = {key: np.array(value) for key, value in start.items()}
    name, force_weight = "readouts.0.0.weight", 10.0
    atoms = sum(len(frame.atomic_numbers) for frame in frames)
    factors = 1 / math.sqrt(len(frames)), math.sqrt(force_weight / (3 * atoms))

    def rows(parameters):
        """Return the weighted predictions whose squared error is the loss."""
        model = MACEModel(config, parameters=parameters, dtype=mx.float64)
        found = [evaluate(model, f.atomic_numbers, f.positions, f.cell) for f in frames]
        energies = [factors[0] * np.mean(energy) for energy, _, _ in found]
        return np.concatenate([energies, *(factors[1] * f.ravel() for _, f, _ in found)])

    def design(parameters):
        """Return the prediction without the readout and the effect of each weight of it."""
        units = [np.zeros((1, 8)), *np.eye(8)[:, None]]
        values = [rows({**parameters, name: unit}) for unit in units]
        return values[0], np.stack([value - values[0] for value in values[1:]], axis=1)

    # The random features are almost parallel, with a condition number of about 1e6. No
    # first-order optimizer gets close to the minimum then. A change of basis that leaves the
    # network function as it is makes the columns orthogonal.
    _, matrix = design(start)
    turn = np.linalg.inv(np.linalg.qr(matrix)[1]).T
    values = dict(start)
    for key in ("layers.0.out.weight", "layers.0.skip.weight"):
        values[key] = turn @ values[key]
    for key in ("layers.1.up.weight", "layers.1.skip.weight"):
        values[key] = values[key] @ np.linalg.inv(turn)
    values[name] = np.zeros((1, 8))
    fixed, matrix = design(values)
    assert np.linalg.cond(matrix) < 2

    energies = [factors[0] * f.energy / len(f.atomic_numbers) for f in frames]
    wanted = np.concatenate([energies, *(factors[1] * f.forces.ravel() for f in frames)]) - fixed
    solution = np.linalg.lstsq(matrix, wanted, rcond=None)[0]
    minimum = np.sum((matrix @ solution - wanted) ** 2)
    assert 0.01 < minimum / np.sum(wanted**2) < 0.8

    model = MACEModel(config, parameters=values, dtype=mx.float64)
    losses = []
    train_potential(
        model,
        frames,
        config=PotentialTrainingConfig(
            epochs=300,
            batch_size=len(frames),
            learning_rate=0.05,
            force_weight=force_weight,
            average_decay=None,
            trainable=(name,),
        ),
        on_step=lambda progress: losses.append(progress.loss),
    )
    final = np.sum((rows(model.parameters) - fixed - wanted) ** 2)
    assert losses[0] == pytest.approx(np.sum(wanted**2), rel=1e-9)
    assert min(*losses, final) >= minimum * (1 - 1e-9)
    excess = final / minimum - 1
    check("excess over the exact minimum", excess, limits.G5_LEAST_SQUARES_EXCESS)


def test_gate_5b_training_recovers_perturbed_weights(teacher, frames):
    rng = np.random.default_rng(6)
    perturbed = {
        name: value * mx.array(1 + limits.G5_PERTURBATION * rng.normal(size=value.shape))
        for name, value in teacher.parameters.items()
    }
    model = with_parameters(teacher, perturbed)
    before = evaluate_potential(model, frames).loss
    config = PotentialTrainingConfig(
        epochs=250, batch_size=3, learning_rate=2e-3, final_learning_rate=1e-6
    )
    train_potential(model, frames, config=config)
    after = evaluate_potential(model, frames).loss
    check("loss ratio", after / before, 1 / limits.G5_RECOVERY_FACTOR)


def relative_force_error(potential, basis, lattice, number, *, cutoff, **settings):
    """Train on three trajectories and return the relative force error on the fourth."""
    frames = rattled_frames(potential, basis, lattice, number, count=48, spread=0.10, seed=2)
    training, validation = split_frames(frames, validation_groups=["run3"])
    statistics = frame_statistics(training, cutoff=cutoff).settings()
    sizes = {"channels": 16, "radial_widths": (16, 16), "layers": 1}
    config = MACEConfig(**statistics, **{**sizes, **settings})
    # In FP64 the outcome does not depend on the rounding of a machine.
    model = MACEModel(config, seed=0, dtype=mx.float64)
    training_config = PotentialTrainingConfig(epochs=60, batch_size=4, learning_rate=0.02)
    train_potential(model, training, config=training_config)
    reference = np.concatenate([frame.forces for frame in validation])
    return evaluate_potential(model, validation).force_rmse / np.sqrt(np.mean(reference**2))


def test_gate_5c_learns_a_pair_potential():
    def potential(positions, cell):
        return lennard_jones(positions, cell, 4.0, epsilon=0.05, sigma=2.5)

    error = relative_force_error(potential, FCC, 4.0, 18, cutoff=4.0, l_max=1)
    check("Lennard-Jones force error", error, limits.G5_PAIR_FORCE_RELATIVE)


def test_gate_5c_only_products_of_densities_learn_angles():
    """The energy depends on angles. A model with one density per product cannot see them."""

    def potential(positions, cell):
        return three_body(positions, cell, 3.4)

    seeing = relative_force_error(potential, DIAMOND, 5.43, 14, cutoff=3.4, l_max=2)
    blind = relative_force_error(potential, DIAMOND, 5.43, 14, cutoff=3.4, l_max=2, correlation=1)
    check("three-body force error", seeing, limits.G5_TRIPLET_FORCE_RELATIVE)
    print(f", without angles {blind:.2f}", end="")
    print(f"\n  error of the blind model: {blind:.2f}", end="")
    assert blind >= limits.G5_BLIND_FORCE_RELATIVE


@pytest.mark.parametrize("dtype", [mx.float32, mx.float64])
def test_gate_5d_restart_repeats_the_unbroken_run(tmp_path, teacher, frames, dtype):
    """The stop falls inside an epoch, and the run includes validation and averages."""
    training, validation = split_frames(frames, validation_groups=["run2"])
    steps = limits.G5_RESTART_STEPS
    config = PotentialTrainingConfig(
        epochs=steps // 4, batch_size=1, weight_decay={"layers.*.mix.weight": 1e-3}, seed=9
    )
    assert len(training) == 4

    def run(path, stop=None):
        model = MACEModel(teacher.config, seed=5, dtype=dtype)
        result = train_potential(
            model,
            training,
            validation=validation,
            config=config,
            checkpoint=path,
            on_step=lambda progress: progress.step == stop,
        )
        return result, {name: np.array(value) for name, value in model.parameters.items()}

    def stored(path):
        """Return all weights, moments, averages and numbers that a checkpoint holds."""
        arrays, metadata = mx.load(str(path), format="safetensors", return_metadata=True)
        return {name: np.array(value) for name, value in arrays.items()}, metadata["numbers"]

    whole, parts = tmp_path / "whole.safetensors", tmp_path / "parts.safetensors"
    unbroken, expected = run(whole)
    first, _ = run(parts, stop=steps // 2 + 1)
    assert not first.finished and first.steps == steps // 2 + 1
    early, _ = stored(parts)
    second, found = run(parts)
    assert second.finished and second.steps == unbroken.steps == steps
    assert second.history == unbroken.history and len(second.history) == config.epochs
    assert second.best_epoch == unbroken.best_epoch
    for name, value in expected.items():
        np.testing.assert_array_equal(found[name], value, err_msg=name)
    # The last weights and the state of the optimizer agree as well, bit for bit.
    (arrays, numbers), (again, other) = stored(whole), stored(parts)
    assert numbers == other and arrays.keys() == again.keys()
    for name, value in arrays.items():
        np.testing.assert_array_equal(again[name], value, err_msg=name)
        assert name.startswith("best/") or np.any(early[name] != value), name
    # A finished run returns its result again without another step.
    third, repeated = run(parts)
    assert third.steps == steps and third.history == unbroken.history
    np.testing.assert_array_equal(repeated["embedding.weight"], expected["embedding.weight"])


def test_checkpoint_belongs_to_one_run(tmp_path, teacher, frames):
    path = tmp_path / "run.safetensors"
    config = PotentialTrainingConfig(epochs=2, batch_size=3, schedule="constant")

    def run(config=config, frames=frames, seed=1):
        model = MACEModel(teacher.config, seed=seed)
        return train_potential(model, frames, config=config, checkpoint=path)

    assert run().steps == 4
    for changes in (
        {"config": replace(config, learning_rate=0.5)},
        {"frames": [replace(frames[0], energy=0.0), *frames[1:]]},
    ):
        with pytest.raises(ValueError, match="another run"):
            run(**changes)
    # A constant learning rate allows more epochs.
    longer = run(replace(config, epochs=3))
    assert longer.steps == 6 and len(longer.history) == 3
    content = bytearray(path.read_bytes())
    content[-3] ^= 16
    path.write_bytes(bytes(content))
    with pytest.raises(ValueError, match="damaged"):
        run(replace(config, epochs=3))
    assert [item.name for item in tmp_path.iterdir()] == ["run.safetensors"]


def test_failed_write_keeps_the_previous_checkpoint(tmp_path, monkeypatch, teacher, frames):
    path = tmp_path / "run.safetensors"
    config = PotentialTrainingConfig(epochs=1, batch_size=3)

    def run(**options):
        model = MACEModel(teacher.config, seed=1)
        return train_potential(model, frames, config=config, checkpoint=path, **options)

    run(on_step=lambda progress: progress.step == 1)
    content = path.read_bytes()
    save = mx.save_safetensors

    def broken(file, arrays, metadata=None):
        save(file, dict(list(arrays.items())[:2]), metadata=metadata)
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(mlip_graph_train.mx, "save_safetensors", broken)
        with pytest.raises(OSError, match="disk full"):
            run()
    assert path.read_bytes() == content
    assert [item.name for item in tmp_path.iterdir()] == ["run.safetensors"]
    assert run().steps == 2


def test_training_stops_on_a_loss_that_is_not_finite(teacher, frames):
    model = with_parameters(teacher, teacher.parameters)
    config = PotentialTrainingConfig(epochs=3, batch_size=2, learning_rate=1e200, clip_norm=None)
    with pytest.raises(FloatingPointError, match="loss is"):
        train_potential(model, frames, config=config)
    for name, value in teacher.parameters.items():
        assert mx.array_equal(model.parameters[name], value), name


def test_each_batch_asks_for_memory(monkeypatch, teacher, frames):
    requests = []
    monkeypatch.setattr(_admission.Workspace, "check", lambda self, amount: requests.append(amount))
    model = with_parameters(teacher, teacher.parameters)
    train_potential(model, frames, config=PotentialTrainingConfig(epochs=2, batch_size=3))
    batches = mlip_graph_train._Batches(frames, teacher, 3)
    shapes = [shape for epoch in range(2) for _, shape in batches.order(0, epoch)]
    assert len(shapes) == 4
    for shape in shapes:
        requests.remove(teacher.workspace_bytes(shape.atoms, shape.pairs, training=True))
