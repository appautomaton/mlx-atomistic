"""The gradient of one training step against the numbers that upstream has recorded.

Upstream records this step for the small model that it builds from a seed and never trains. Here our
network takes the same step, and the gradient goes back to the parameters of upstream through the
transpose of the conversion.

The loss of upstream, ``WeightedEnergyForcesLoss`` in `mace/modules/loss.py`, is the one of
`train_potential`: the mean over the frames of the squared energy error per atom, and the mean over
all components of the squared force error, in eV and Angstrom. All frames have the weight 1. So the
gradient comes from the evaluator that `train_potential` uses, with its second derivatives.
"""

import copy
import math

import numpy as np
import pytest

from mlx_atomistic import _mace_source, mace, mlip_graph_train
from mlx_atomistic._mace_source import read_mace
from mlx_atomistic.mlip_frames import LabeledFrame
from tests.helpers import mace_source_form as source

mx = pytest.importorskip("mlx.core")

# All limits were set before the first run.
LIMITS = {
    # Absolute, for every number. Upstream states it as `fp64_cpu_reference` in
    # `mace/tests/golden/harness.py`. It says little about small gradients.
    "upstream": 1e-6,
    "loss": 1e-11,  # Relative, as for the norm
    "gradient": 1e-10,  # Relative to the sum of the absolute values, or to the sum of the squares
    "transpose": 1e-12,  # Relative to the norms of both vectors
    "control": 1e-3,  # A negative control has to change each gradient by more than this.
}


def convert(record):
    stored, _, _ = _mace_source._read(record, None)
    return _mace_source._convert(stored)[0]


def join(matrices):
    """Write matrices of our layout, output by input, as one weight of upstream."""
    return np.concatenate([matrix.T.ravel() for matrix in matrices])


def to_upstream(record, gradient):
    """Apply the transpose of the conversion to a gradient for our parameters.

    This covers the forms of the small model. The first layer of upstream applies two matrices one
    after the other and ours applies their product, so the conversion is linear only in each of
    them. The transpose is that of its derivative at the stored weights.
    """
    stored, _, _ = _mace_source._read(record, None)
    l_max = stored.settings["l_max"]
    change = _mace_source.basis_change(l_max)
    result = {"node_embedding.linear.weight": gradient["embedding.weight"].ravel()}
    for t, layer in enumerate(stored.layers):
        ours = {name: gradient[f"layers.{t}.{name}.weight"] for name in ("up", "mix", "out")}
        block, scalars = f"interactions.{t}", stored.settings["channels"]
        for name, path in (("up", f"{block}.linear_up"), ("out", f"products.{t}.linear")):
            # There is no axis for the degree if scalars are the only features.
            result[f"{path}.weight"] = join(ours[name].reshape(-1, scalars, scalars))
        for i, factor in enumerate([1.0] + [f / mace._SILU_SCALE for f in layer.factors]):
            weight = factor * gradient[f"layers.{t}.radial.{i}.weight"].T
            result[f"{block}.conv_tp_weights.layer{i}.weight"] = weight
        if t == 0:
            first = np.stack([weight.T for weight in layer.mix])
            second = np.stack(layer.skip).transpose(2, 0, 3, 1)  # element, degree, output, input
            share = ours["mix"] / math.sqrt(scalars)
            result[f"{block}.linear.weight"] = join(np.sum(second.mT @ share, axis=0))
            skip = (share @ first.mT).transpose(1, 3, 0, 2)
        else:
            result[f"{block}.linear.weight"] = join(ours["mix"])
            skip = gradient[f"layers.{t}.skip.weight"].transpose(2, 0, 1)
        result[f"{block}.skip_tp.weight"] = skip.ravel()
        start = 0
        for degree, tables in enumerate(layer.tables):
            path = f"products.{t}.symmetric_contractions.contractions.{degree}"
            maps, _, _ = _mace_source._project(tables, degree, l_max, change, path)
            names = [f"weights.{index}" for index in reversed(range(len(maps) - 1))]
            for name, matrix in zip([*names, "weights_max"], maps, strict=True):
                part = gradient[f"layers.{t}.product.weight"][:, start : start + matrix.shape[1]]
                result[f"{path}.{name}"] = matrix @ part
                start += matrix.shape[1]
    factor = stored.last.factor / mace._SILU_SCALE
    result["readouts.0.linear.weight"] = join([gradient["readouts.0.0.weight"]])
    result["readouts.1.linear_1.weight"] = join([gradient["readouts.1.0.weight"]])
    result["readouts.1.linear_2.weight"] = factor * join([gradient["readouts.1.1.weight"]])
    return result


def take_step(force_weight=10.0):
    """Return the loss and its gradient for the parameters of upstream."""
    record = source.tiny_record()
    result = read_mace(record)
    model = mace.MACEModel(result.config, parameters=result.parameters, dtype=mx.float64)
    numbers, cell = source.TRAINING_STEP["numbers"], np.array(source.TRAINING_STEP["cell"], float)
    frames = [
        LabeledFrame(numbers, group="tiny_train", cell=cell, **frame)
        for frame in source.TRAINING_STEP["frames"]
    ]
    config = mlip_graph_train.PotentialTrainingConfig(
        batch_size=len(frames), energy_weight=1.0, force_weight=force_weight
    )
    batches = mlip_graph_train._Batches(frames, model, config.batch_size)
    (batch,) = batches.order(None, 0)
    evaluator = mlip_graph_train._Evaluator(model, config)
    loss, _, gradient = evaluator(model.parameters, {}, batches, batch, training=True)
    gradient = {name: np.array(value) for name, value in gradient.items()}
    return loss.item(), to_upstream(record, gradient)


def digest(gradient):
    flat = gradient.ravel()
    wave = np.cos(np.arange(flat.size) + 1.0)
    return np.array([flat.sum(), np.abs(flat).sum(), flat @ flat, flat @ wave])


def errors(gradients):
    """Return the largest absolute and relative error of the digest of each gradient."""
    result = {}
    for name, (_, recorded) in source.TRAINING_STEP["gradients"].items():
        difference = np.abs(digest(gradients[name]) - recorded)
        _, size, square, _ = recorded
        result[name] = difference.max(), (difference / [size, size, square, size]).max()
    return result


def test_the_transpose_of_the_conversion():
    """Compare ``<g, M v>`` with ``<M^T g, v>`` for random vectors."""
    record, rng = source.tiny_record(), np.random.default_rng(5)
    vector = {
        name: rng.normal(size=shape)
        for name, (shape, _) in source.TRAINING_STEP["gradients"].items()
    }

    def moved(sign):
        other = copy.deepcopy(record)
        for path, value in vector.items():
            module, _, name = path.rpartition(".")
            tensors = source.find(other, module).tensors
            tensors[name] = tensors[name] + sign * value
        return convert(other)

    # The conversion has products of two weights at most, so this difference has no error itself.
    ahead, behind = moved(1), moved(-1)
    image = {name: (ahead[name] - behind[name]) / 2 for name in ahead}
    gradient = {name: rng.normal(size=value.shape) for name, value in image.items()}
    back = to_upstream(record, gradient)
    assert back.keys() == vector.keys()
    left = sum(np.vdot(gradient[name], image[name]) for name in image)
    right = sum(np.vdot(back[name], vector[name]) for name in vector)
    size = math.prod(
        math.sqrt(sum(np.sum(value**2) for value in values.values()))
        for values in (gradient, image)
    )
    assert abs(left - right) < LIMITS["transpose"] * size


def test_a_training_step_has_the_gradient_that_upstream_recorded():
    loss, gradients = take_step()
    recorded = source.TRAINING_STEP["gradients"]
    assert {name: value.shape for name, value in gradients.items()} == {
        name: shape for name, (shape, _) in recorded.items()
    }
    norm = math.sqrt(sum(np.sum(value**2) for value in gradients.values()))
    for value, expected in (
        (loss, source.TRAINING_STEP["loss"]),
        (norm, source.TRAINING_STEP["norm"]),
    ):
        assert abs(value - expected) < LIMITS["upstream"]
        assert abs(value / expected - 1) < LIMITS["loss"]
    for name, (absolute, relative) in errors(gradients).items():
        assert absolute < LIMITS["upstream"], name
        assert relative < LIMITS["gradient"], name


def test_without_the_force_term_every_gradient_is_another_one():
    """The force term is the part that needs second derivatives."""
    loss, gradients = take_step(force_weight=0.0)
    assert abs(loss / source.TRAINING_STEP["loss"] - 1) > LIMITS["control"]
    for name, (_, relative) in errors(gradients).items():
        assert relative > LIMITS["control"], name
