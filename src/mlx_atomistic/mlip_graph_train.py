"""Training of interatomic potentials that return atomic energies from pair vectors.

`train_potential` fits any model with the interface `PairPotential`, for example
`mlx_atomistic.mace.MACEModel`, to energies and forces. Forces are derivatives of the energy, so
each step differentiates the model twice.

A checkpoint holds everything that the next step depends on. The order of the data follows from
the seed and the epoch. A run that continues from a checkpoint therefore repeats the unbroken
run, bit for bit on the CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import canonical_json_bytes
from mlx_atomistic._metal_precision import matmul_fp32
from mlx_atomistic.io import _atomic_binary_writer
from mlx_atomistic.mlip_frames import LabeledFrame
from mlx_atomistic.mlip_graph import (
    PairList,
    PairTable,
    build_candidate_graph,
    pad_count,
    pair_table,
    stack_pairs,
)
from mlx_atomistic.mlip_train import (
    _bounded_metal_cache,
    _require_float,
    _require_int,
    _set_frozen,
)

_CHECKPOINT_FORMAT = "mlx_atomistic.potential_training.v1"
_SHAPE_LIMIT = 4
_SHAPE_RATIO = 1.5
# Shorter distances come from wrong units or broken frames. Their gradients would dominate.
_SHORTEST_DISTANCE = 0.2


class PairPotential(Protocol):
    """Interface of a model that `train_potential` can train.

    Attributes:
        parameters: Trainable arrays by name. Training replaces this mapping at the end.
        dtype: Floating-point type of the parameters.
        cutoff: Largest neighbor distance in Angstrom.
        elements: Supported atomic numbers in increasing order.
        reference_energies: Constant energy of each element in eV, in FP64.
    """

    parameters: dict[str, mx.array]
    dtype: mx.Dtype
    cutoff: float
    elements: tuple[int, ...]
    reference_energies: np.ndarray

    def atomic_energies(
        self,
        parameters: Mapping[str, mx.array],
        species: mx.array,
        pairs: PairList,
        vectors: mx.array,
    ) -> mx.array:
        """Return the energy of each atom in eV without the reference energies.

        Args:
            parameters: Parameters to use instead of the attribute.
            species: Position of the element of each atom in ``elements``, shape ``(A,)``.
            pairs: Pairs of atoms within the cutoff.
            vectors: Vector from the first to the second atom of each pair, shape ``(P, 3)``.
                Padding holds a vector longer than the cutoff.
        """

    def workspace_bytes(self, atoms: int, pairs: int, *, training: bool) -> int:
        """Return the estimated memory of one evaluation with derivatives."""

    def describe(self) -> dict[str, Any]:
        """Return JSON-compatible settings that identify the function of the model."""


@dataclass(frozen=True)
class PotentialTrainingConfig:
    """Settings of `train_potential`.

    The loss of a batch is ``energy_weight`` times the mean of the squared energy error per atom
    plus ``force_weight`` times the mean of the squared force error over all components. Units
    are eV and Angstrom.

    Attributes:
        epochs: Number of passes over the training frames.
        batch_size: Number of frames in one step.
        energy_weight: Weight of the energy term.
        force_weight: Weight of the force term.
        learning_rate: Learning rate at the start.
        schedule: ``"constant"``, or ``"cosine"`` for a decay to ``final_learning_rate``.
        final_learning_rate: Learning rate at the end of the cosine schedule.
        beta1: Decay of the mean gradient in Adam.
        beta2: Decay of the mean squared gradient in Adam.
        epsilon: Constant in the denominator of Adam.
        amsgrad: Use the largest mean squared gradient so far.
        weight_decay: Decay constants by parameter name. Keys are patterns such as
            ``"layers.*.mix.weight"``. The first pattern that matches applies, and parameters
            without a match do not decay. The decay is added to the gradient.
        clip_norm: Largest norm of the gradient of all parameters, or ``None``.
        average_decay: Decay of the exponential average of the weights, or ``None``. The average
            starts with a shorter memory. Validation and the result use it.
        trainable: Patterns of the parameters that training changes.
        seed: Seed of the data order.
    """

    epochs: int = 100
    batch_size: int = 8
    energy_weight: float = 1.0
    force_weight: float = 100.0
    learning_rate: float = 0.01
    schedule: Literal["constant", "cosine"] = "cosine"
    final_learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    amsgrad: bool = True
    weight_decay: Mapping[str, float] = field(default_factory=dict)
    clip_norm: float | None = 10.0
    average_decay: float | None = 0.99
    trainable: tuple[str, ...] = ("*",)
    seed: int = 0

    def __post_init__(self) -> None:
        """Check all settings."""

        for name in ("epochs", "batch_size"):
            _require_int(getattr(self, name), name, minimum=1)
        _require_int(self.seed, "seed")
        for name in ("energy_weight", "force_weight", "final_learning_rate"):
            _require_float(getattr(self, name), name, nonneg=True)
        for name in ("learning_rate", "epsilon"):
            _require_float(getattr(self, name), name, positive=True)
        if self.energy_weight == 0 and self.force_weight == 0:
            raise ValueError("energy_weight and force_weight must not both be zero")
        for name in ("beta1", "beta2", "average_decay"):
            value = getattr(self, name)
            if value is not None and not 0 <= _require_float(value, name) < 1:
                raise ValueError(f"{name} must lie in [0, 1)")
        if self.clip_norm is not None:
            _require_float(self.clip_norm, "clip_norm", positive=True)
        if self.schedule not in ("constant", "cosine"):
            raise ValueError(f"schedule must be 'constant' or 'cosine', got {self.schedule!r}")
        if type(self.amsgrad) is not bool:
            raise ValueError("amsgrad must be a bool")
        decay = {
            str(key): _require_float(value, f"weight_decay[{key!r}]", nonneg=True)
            for key, value in self.weight_decay.items()
        }
        _set_frozen(self, weight_decay=decay, trainable=tuple(self.trainable))


@dataclass(frozen=True)
class EnergyForceErrors:
    """Errors of a model on labeled frames.

    Attributes:
        energy_mae: Mean absolute error of the energy per atom in eV/atom.
        energy_rmse: Root mean square error of the energy per atom in eV/atom.
        force_mae: Mean absolute error of the force components in eV/Angstrom.
        force_rmse: Root mean square error of the force components in eV/Angstrom.
        loss: Weighted loss over all frames, with the weights of the caller.
    """

    energy_mae: float
    energy_rmse: float
    force_mae: float
    force_rmse: float
    loss: float


@dataclass(frozen=True)
class TrainingProgress:
    """State after one step, for the callback of `train_potential`.

    Attributes:
        step: Number of finished steps.
        epoch: Epoch of the last step, counted from 0.
        loss: Loss of the last batch before its step.
        record: Entry of the history if the step finished an epoch, otherwise ``None``.
    """

    step: int
    epoch: int
    loss: float
    record: dict[str, float] | None


@dataclass(frozen=True)
class PotentialTrainingResult:
    """Outcome of `train_potential`.

    Attributes:
        model: The model with its trained parameters.
        history: One entry for each finished epoch, with the errors on the training batches
            during the epoch and, after it, on the validation frames.
        steps: Number of steps over all runs that led here.
        best_epoch: Epoch whose parameters the model holds. Without validation frames this is
            the last one.
        finished: False if the callback stopped the run.
    """

    model: Any
    history: tuple[dict[str, float], ...]
    steps: int
    best_epoch: int | None
    finished: bool


class _Item(NamedTuple):
    """One frame, prepared once for all epochs."""

    species: np.ndarray
    table: PairTable
    vectors: np.ndarray
    energy: float  # Interaction energy per atom.
    forces: np.ndarray
    weight: float


class _Shape(NamedTuple):
    """Fixed size of a padded batch."""

    frames: int
    atoms: int
    pairs: int
    width: int


class _Batches:
    """Pack frames into batches of a few fixed shapes.

    A compiled step is reused only for equal shapes. Frames with a similar number of pairs share
    a shape, so at most four or five shapes cover a data set and little is padded.
    """

    def __init__(self, frames: Sequence[LabeledFrame], model: PairPotential, size: int) -> None:
        if not frames:
            raise ValueError("at least one frame is needed")
        self.dtype = model.dtype
        self.cutoff = float(model.cutoff)
        self.items = [_prepare(index, frame, model) for index, frame in enumerate(frames)]
        self.size = min(size, len(frames))
        counts = np.array([max(1, len(item.table.first)) for item in self.items])
        atoms = np.array([len(item.species) for item in self.items])
        width = pad_count(max(item.table.neighbors.shape[1] for item in self.items))
        ratio = max(_SHAPE_RATIO, (counts.max() / counts.min()) ** (1 / _SHAPE_LIMIT))
        self.groups: list[np.ndarray] = []
        order = np.argsort(counts, kind="stable")
        while len(order):
            inside = counts[order] <= ratio * counts[order[0]]
            self.groups.append(order[inside])
            order = order[~inside]
        self.shapes = []
        largest = 0
        for group in self.groups:
            # Frames that are left over from a smaller group can still have more atoms.
            largest = max(largest, int(atoms[group].max()))
            pairs = pad_count(self.size * int(counts[group].max()))
            self.shapes.append(_Shape(self.size, pad_count(self.size * largest), pairs, width))

    def __len__(self) -> int:
        return math.ceil(len(self.items) / self.size)

    def largest_workspace(self, model: PairPotential, *, training: bool) -> int:
        """Return the estimated memory of the most expensive shape."""

        return max(
            model.workspace_bytes(shape.atoms, shape.pairs, training=training)
            for shape in self.shapes
        )

    def order(self, seed: int | None, epoch: int) -> list[tuple[np.ndarray, _Shape]]:
        """Return the frames and shape of each batch. Without a seed the order is fixed."""

        rng = None if seed is None else np.random.default_rng([seed, epoch])
        batches, rest = [], np.array([], dtype=np.int64)
        for group, shape in zip(self.groups, self.shapes, strict=True):
            pool = np.concatenate([rest, group])
            if rng is not None:
                pool = rng.permutation(pool)
            full = len(pool) // self.size * self.size
            batches += [(part, shape) for part in pool[:full].reshape(-1, self.size)]
            rest = pool[full:]
        if len(rest):
            batches.append((rest, self.shapes[-1]))
        if rng is None:
            return batches
        return [batches[index] for index in rng.permutation(len(batches))]

    def load(self, indices: np.ndarray, shape: _Shape) -> dict[str, Any]:
        """Join and pad the frames of one batch."""

        items = [self.items[index] for index in indices]
        pairs = stack_pairs(
            [item.table for item in items],
            atoms=shape.atoms,
            pairs=shape.pairs,
            width=shape.width,
            dtype=self.dtype,
        )
        species = np.zeros(shape.atoms, dtype=np.int32)
        vectors = np.tile([2.0 * self.cutoff, 0.0, 0.0], (shape.pairs, 1))
        forces, force_factor = np.zeros((shape.atoms, 3)), np.zeros((shape.atoms, 1))
        mean = np.zeros((shape.frames, shape.atoms))
        energy, energy_factor = np.zeros((shape.frames, 1)), np.zeros((shape.frames, 1))
        total_atoms = sum(len(item.species) for item in items)
        atom, pair = 0, 0
        for row, item in enumerate(items):
            count, edges = len(item.species), len(item.vectors)
            atoms = slice(atom, atom + count)
            species[atoms], forces[atoms] = item.species, item.forces
            force_factor[atoms] = item.weight / (3 * total_atoms)
            mean[row, atoms] = 1.0 / count
            energy[row], energy_factor[row] = item.energy, item.weight / len(items)
            vectors[pair : pair + edges] = item.vectors
            atom, pair = atom + count, pair + edges
        batch = {
            "vectors": vectors,
            "forces": forces,
            "force_factor": force_factor,
            "mean": mean,
            "energy": energy,
            "energy_factor": energy_factor,
        }
        batch = {name: mx.array(value, dtype=self.dtype) for name, value in batch.items()}
        return {**batch, "species": mx.array(species), "pairs": pairs.arrays()}


def _prepare(index: int, frame: LabeledFrame, model: PairPotential) -> _Item:
    """List the pairs of one frame and subtract the reference energies in FP64."""

    elements = np.array(model.elements)
    if unsupported := sorted(set(frame.atomic_numbers.tolist()) - set(elements.tolist())):
        raise ValueError(f"frame {index}: the model does not support elements {unsupported}")
    graph = build_candidate_graph(
        frame.positions, frame.cell, cutoff=model.cutoff, skin=0.0, pbc=frame.pbc
    )
    table = pair_table(graph)
    shifts = np.asarray(graph.shifts).reshape(-1, 3)[table.source]
    points = graph.reference_positions
    vectors = points[table.second] - points[table.first] + shifts @ graph.reference_cell
    if len(vectors) and np.min(np.sum(vectors**2, axis=1)) < _SHORTEST_DISTANCE**2:
        raise ValueError(
            f"frame {index}: two atoms are closer than {_SHORTEST_DISTANCE} Angstrom, "
            "check the length unit"
        )
    species = np.searchsorted(elements, frame.atomic_numbers)
    count = len(species)
    references = np.asarray(model.reference_energies, dtype=np.float64)[species]
    return _Item(
        species=species,
        table=table,
        vectors=vectors,
        energy=(frame.energy - float(np.sum(references))) / count,
        forces=frame.forces,
        weight=frame.weight,
    )


# Sums over one batch, which add up to the errors of an epoch.
_SUMS = ("frames", "components", "energy_abs", "energy_square", "force_abs", "force_square")


class _Evaluator:
    """Loss, gradient and error sums of one batch."""

    def __init__(self, model: PairPotential, config: PotentialTrainingConfig) -> None:
        self.model, self.config = model, config
        self.workspace = _admission.Workspace()
        self._functions = {
            True: mx.value_and_grad(self._loss),
            False: lambda free, fixed, batch: (self._loss(free, fixed, batch), {}),
        }
        self._compiled = {key: mx.compile(value) for key, value in self._functions.items()}

    def __call__(
        self,
        free: dict[str, mx.array],
        fixed: dict[str, mx.array],
        batches: _Batches,
        batch: tuple[np.ndarray, _Shape],
        *,
        training: bool,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return the loss, the sums in the order of ``_SUMS[2:]`` and the gradient."""

        shape = batch[1]
        self.workspace.check(
            self.model.workspace_bytes(shape.atoms, shape.pairs, training=training)
        )
        # On the CPU, compilation would start a C++ compiler for every new shape.
        functions = self._compiled if mx.default_device() == mx.gpu else self._functions
        (loss, sums), gradient = functions[training](free, fixed, batches.load(*batch))
        return loss, sums, gradient

    def _loss(
        self, free: dict[str, mx.array], fixed: dict[str, mx.array], batch: dict[str, Any]
    ) -> tuple[mx.array, mx.array]:
        pairs, species = PairList(*batch["pairs"]), batch["species"]
        parameters = {**free, **fixed}
        # Unlike the auxiliary output of `mx.value_and_grad`, both results of `mx.vjp` stay
        # connected to the parameters in an outer gradient.
        (energies,), (gradient,) = mx.vjp(
            lambda vectors: self.model.atomic_energies(parameters, species, pairs, vectors),
            [batch["vectors"]],
            [mx.ones(species.shape, dtype=batch["vectors"].dtype)],
        )
        energy_error = matmul_fp32(batch["mean"], energies[:, None]) - batch["energy"]
        force_error = pairs.forces(gradient) - batch["forces"]
        config, energy_factor, force_factor = (
            self.config,
            batch["energy_factor"],
            batch["force_factor"],
        )
        loss = config.energy_weight * mx.sum(energy_factor * energy_error**2)
        loss = loss + config.force_weight * mx.sum(force_factor * force_error**2)
        # Padding has the factor zero. A real frame of weight zero is left out as well.
        energy_error = mx.where(energy_factor > 0, energy_error, 0.0)
        force_error = mx.where(force_factor > 0, force_error, 0.0)
        sums = [
            total
            for error in (energy_error, force_error)
            for total in (mx.sum(mx.abs(error)), mx.sum(error**2))
        ]
        return loss, mx.stack(sums)


def _errors(sums: Mapping[str, float], config: PotentialTrainingConfig) -> dict[str, float]:
    frames, components = max(sums["frames"], 1), max(sums["components"], 1)
    energy, force = sums["energy_square"] / frames, sums["force_square"] / components
    return {
        "energy_mae": sums["energy_abs"] / frames,
        "energy_rmse": math.sqrt(energy),
        "force_mae": sums["force_abs"] / components,
        "force_rmse": math.sqrt(force),
        "loss": config.energy_weight * energy + config.force_weight * force,
    }


def _add_sums(
    totals: dict[str, float], batches: _Batches, indices: np.ndarray, sums: mx.array
) -> None:
    items = [batches.items[index] for index in indices if batches.items[index].weight > 0]
    counts = (len(items), 3 * sum(len(item.species) for item in items))
    values = (*counts, *np.asarray(sums, dtype=np.float64).tolist())
    for name, value in zip(_SUMS, values, strict=True):
        totals[name] += value


def evaluate_potential(
    model: PairPotential,
    frames: Sequence[LabeledFrame],
    *,
    batch_size: int = 8,
    energy_weight: float = 1.0,
    force_weight: float = 100.0,
) -> EnergyForceErrors:
    """Compare a model with labeled frames.

    Args:
        model: Model to evaluate.
        frames: Labeled frames. Frames of weight zero are left out.
        batch_size: Number of frames that are evaluated together.
        energy_weight: Weight of the energy term in the reported loss.
        force_weight: Weight of the force term in the reported loss.

    Returns:
        The errors, without the weights of the frames.
    """

    config = PotentialTrainingConfig(
        batch_size=batch_size, energy_weight=energy_weight, force_weight=force_weight
    )
    batches = _Batches(frames, model, batch_size)
    working = batches.largest_workspace(model, training=False)
    with _bounded_metal_cache(working), _admission.workspace_scope():
        errors = _evaluate(_Evaluator(model, config), model.parameters, batches)
    return EnergyForceErrors(**errors)


def _evaluate(
    evaluator: _Evaluator, parameters: dict[str, mx.array], batches: _Batches
) -> dict[str, float]:
    totals = dict.fromkeys(_SUMS, 0.0)
    for batch in batches.order(None, 0):
        _, sums, _ = evaluator(parameters, {}, batches, batch, training=False)
        _add_sums(totals, batches, batch[0], sums)
    return _errors(totals, evaluator.config)


class _Adam:
    """Adam with bias correction, AMSGrad, coupled weight decay and gradient clipping."""

    def __init__(self, config: PotentialTrainingConfig, names: Sequence[str]) -> None:
        self.config = config
        self.decay = {
            name: next((v for k, v in config.weight_decay.items() if fnmatchcase(name, k)), 0.0)
            for name in names
        }
        self._compiled = mx.compile(self._update)

    def start(self, parameters: Mapping[str, mx.array]) -> dict[str, dict[str, mx.array]]:
        """Return empty moments. The largest second moment exists only with AMSGrad."""

        moments = ("mean", "square", "largest") if self.config.amsgrad else ("mean", "square")
        return {m: {name: mx.zeros_like(p) for name, p in parameters.items()} for m in moments}

    def __call__(
        self,
        parameters: dict[str, mx.array],
        gradient: dict[str, mx.array],
        moments: dict[str, dict[str, mx.array]],
        step: int,
        learning_rate: float,
    ) -> tuple[dict[str, mx.array], dict[str, dict[str, mx.array]]]:
        """Return the parameters and moments after step number ``step``, counted from 1."""

        config = self.config
        size = learning_rate / (1.0 - config.beta1**step)
        correction = 1.0 / math.sqrt(1.0 - config.beta2**step)
        dtype = next(iter(parameters.values())).dtype
        update = self._compiled if mx.default_device() == mx.gpu else self._update
        numbers = (mx.array(size, dtype=dtype), mx.array(correction, dtype=dtype))
        return update(parameters, gradient, moments, *numbers)

    def _update(self, parameters, gradient, moments, size, correction):
        config = self.config
        if config.clip_norm is not None:
            norm = mx.sqrt(sum(mx.sum(value * value) for value in gradient.values()))
            factor = mx.minimum(config.clip_norm / (norm + 1e-6), 1.0)
            gradient = {name: factor * value for name, value in gradient.items()}
        changed, new = {}, {name: {} for name in moments}
        for name, value in parameters.items():
            slope = gradient[name]
            if self.decay[name]:
                slope = slope + self.decay[name] * value
            mean = config.beta1 * moments["mean"][name] + (1.0 - config.beta1) * slope
            square = config.beta2 * moments["square"][name] + (1.0 - config.beta2) * slope * slope
            new["mean"][name], new["square"][name] = mean, square
            if config.amsgrad:
                square = mx.maximum(moments["largest"][name], square)
                new["largest"][name] = square
            changed[name] = value - size * mean / (mx.sqrt(square) * correction + config.epsilon)
        return changed, new


def _follow_average(
    offset: dict[str, mx.array],
    old: dict[str, mx.array],
    new: dict[str, mx.array],
    decay: mx.array,
) -> dict[str, mx.array]:
    """Update the difference between the average and the current weights.

    With a decay close to one, a stored FP32 average ignores changes below the rounding of
    ``weight / (1 - decay)`` and stops moving. The difference is small, and the last change of a
    weight is exact in FP32, so this form keeps following.
    """

    return {name: decay * (offset[name] - (new[name] - old[name])) for name in offset}


def _average_decay(limit: float, step: int) -> float:
    """Return the decay after ``step`` finished steps. The memory grows with the run."""

    return min(limit, (1.0 + step) / (10.0 + step))


class _State:
    """Everything that the next step depends on."""

    def __init__(self, free: dict[str, mx.array], optimizer: _Adam, average: bool) -> None:
        self.parameters = free
        self.moments = optimizer.start(free)
        self.offset = {k: mx.zeros_like(v) for k, v in free.items()} if average else {}
        self.best: dict[str, mx.array] = {}
        self.numbers: dict[str, Any] = {
            "step": 0,
            "sums": dict.fromkeys(_SUMS, 0.0),
            "history": [],
            "best_epoch": None,
            "best_loss": None,
        }

    def averaged(self) -> dict[str, mx.array]:
        """Return the weights for validation and for the result."""

        if not self.offset:
            return self.parameters
        return {name: value + self.offset[name] for name, value in self.parameters.items()}

    def groups(self) -> dict[str, dict[str, mx.array]]:
        """Return all arrays by group. The mappings are those of the state."""

        groups = {"parameters": self.parameters, "offset": self.offset, "best": self.best}
        return {**groups, **{f"moments.{name}": value for name, value in self.moments.items()}}


def _array_digest(arrays: Mapping[str, mx.array]) -> str:
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.asarray(arrays[name])
        digest.update(canonical_json_bytes([name, str(value.dtype), list(value.shape)]))
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def _save_checkpoint(path: Path, state: _State, identity: Mapping[str, Any]) -> None:
    arrays = {f"{g}/{name}": a for g, group in state.groups().items() for name, a in group.items()}
    metadata = {
        "format": _CHECKPOINT_FORMAT,
        "identity": canonical_json_bytes(identity).decode(),
        "numbers": canonical_json_bytes(state.numbers).decode(),
        "sha256": _array_digest(arrays),
    }
    # The file format of MLX has no FP64, so those arrays are stored by their bits.
    stored = {k: a.view(mx.uint64) if a.dtype == mx.float64 else a for k, a in arrays.items()}
    with _atomic_binary_writer(path) as file:
        mx.save_safetensors(file, stored, metadata=metadata)


def _load_checkpoint(
    path: Path, state: _State, identity: Mapping[str, Any], *, longer: bool
) -> None:
    """Restore a state and check that it belongs to this model, data and configuration."""

    _admission.admit(additional_bytes=2 * path.stat().st_size)
    try:
        arrays, metadata = mx.load(str(path), format="safetensors", return_metadata=True)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"cannot read the checkpoint {path}: {error}") from error
    if metadata.get("format") != _CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a training checkpoint of this version")
    arrays = {k: a.view(mx.float64) if a.dtype == mx.uint64 else a for k, a in arrays.items()}
    if _array_digest(arrays) != metadata["sha256"]:
        raise ValueError(f"the checkpoint {path} is damaged")
    stored = json.loads(metadata["identity"])
    current = json.loads(canonical_json_bytes(identity))
    if longer:
        stored["config"]["epochs"] = current["config"]["epochs"]
    if stored != current:
        changed = [
            f"{part}.{key}" if isinstance(current[part], dict) else part
            for part in current
            for key in (current[part] if isinstance(current[part], dict) else [None])
            if (stored[part] != current[part])
            and (key is None or stored[part].get(key) != current[part][key])
        ]
        raise ValueError(
            f"the checkpoint {path} belongs to another run, these inputs differ: {changed}. "
            "Use another checkpoint path to start a new run"
        )
    numbers = json.loads(metadata["numbers"])
    groups: dict[str, dict[str, mx.array]] = {name: {} for name in state.groups()}
    for name, value in arrays.items():
        group, _, key = name.partition("/")
        groups[group][key] = value
    state.parameters, state.offset, state.best = (
        {name: groups[group][name] for name in state.parameters if name in groups[group]}
        for group in ("parameters", "offset", "best")
    )
    state.moments = {
        name: {key: groups[f"moments.{name}"][key] for key in state.parameters}
        for name in state.moments
    }
    state.numbers = numbers


def _data_digest(frames: Sequence[LabeledFrame]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.structure_digest().encode())
        digest.update(np.array([frame.energy, frame.weight], dtype="<f8").tobytes())
        digest.update(frame.forces.astype("<f8").tobytes())
    return digest.hexdigest()


def _learning_rate(config: PotentialTrainingConfig, step: int, total: int) -> float:
    """Return the rate of the step after ``step`` finished ones."""

    if config.schedule == "constant":
        return config.learning_rate
    low, high = min(config.final_learning_rate, config.learning_rate), config.learning_rate
    return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * step / max(total, 1)))


def train_potential(
    model: PairPotential,
    training: Sequence[LabeledFrame],
    *,
    validation: Sequence[LabeledFrame] | None = None,
    config: PotentialTrainingConfig | None = None,
    checkpoint: str | Path | None = None,
    checkpoint_seconds: float = 60.0,
    on_step: Callable[[TrainingProgress], bool | None] | None = None,
) -> PotentialTrainingResult:
    """Fit a potential to energies and forces, or continue an interrupted fit.

    If the checkpoint file exists, training continues from it. The model, data and configuration
    must then be those of the first call. Only ``epochs`` may grow, and only with a constant
    learning rate, because the cosine schedule depends on it.

    Args:
        model: Model to train. Its parameters are replaced when the function returns.
        training: Training frames.
        validation: Frames that select the best epoch. They must come from other trajectories,
            see `mlx_atomistic.mlip_frames.split_frames`.
        config: Settings. The defaults are those of `PotentialTrainingConfig`.
        checkpoint: File for the state of the run. It is replaced as a whole, so an interruption
            never leaves a damaged file.
        checkpoint_seconds: Shortest time between two checkpoints. One more is written at the
            end.
        on_step: Function that is called after each step. Training stops with a checkpoint if it
            returns true.

    Returns:
        The model, the history and the state of the run.

    Raises:
        ValueError: If the inputs are inconsistent or the checkpoint belongs to another run.
        FloatingPointError: If the loss is not finite. The last checkpoint stays valid.
        MemoryError: If the shared compute budget does not admit a batch.
    """

    config = PotentialTrainingConfig() if config is None else config
    path = None if checkpoint is None else Path(checkpoint)
    names = list(model.parameters)
    chosen = [n for n in names if any(fnmatchcase(n, pattern) for pattern in config.trainable)]
    if not chosen:
        raise ValueError(f"no parameter matches the trainable patterns {config.trainable}")
    if unmatched := [p for p in config.weight_decay if not any(fnmatchcase(n, p) for n in names)]:
        raise ValueError(f"no parameter matches the weight_decay patterns {unmatched}")
    free = {name: model.parameters[name] for name in chosen}
    fixed = {name: value for name, value in model.parameters.items() if name not in free}
    identity = {
        "config": asdict(config),
        "model": model.describe(),
        "dtype": str(model.dtype),
        "fixed": _array_digest(fixed),
        "training": _data_digest(training),
        "validation": None if validation is None else _data_digest(validation),
    }
    optimizer = _Adam(config, chosen)
    state = _State(free, optimizer, config.average_decay is not None)
    if path is not None and path.exists():
        _load_checkpoint(path, state, identity, longer=config.schedule == "constant")
    # Moments, average, best weights, gradient, and one new generation of all of them.
    _admission.admit(additional_bytes=12 * sum(value.nbytes for value in free.values()))
    batches = _Batches(training, model, config.batch_size)
    held = None if validation is None else _Batches(validation, model, config.batch_size)
    run = _Run(model, config, optimizer, state, fixed, batches, held)
    saved = time.monotonic()
    finished = True
    working = batches.largest_workspace(model, training=True)
    with _bounded_metal_cache(working), _admission.workspace_scope():
        for progress in run.steps():
            stop = on_step is not None and bool(on_step(progress))
            if path is not None and (stop or time.monotonic() - saved >= checkpoint_seconds):
                _save_checkpoint(path, state, identity)
                saved = time.monotonic()
            if stop:
                finished = state.numbers["step"] >= run.total
                break
        else:
            if path is not None:
                _save_checkpoint(path, state, identity)
    best = state.best if held is not None and state.best else state.averaged()
    mx.eval(best)
    model.parameters = {name: best.get(name, model.parameters[name]) for name in names}
    history = tuple(state.numbers["history"])
    return PotentialTrainingResult(
        model=model,
        history=history,
        steps=state.numbers["step"],
        best_epoch=state.numbers["best_epoch"] if held or not history else len(history) - 1,
        finished=finished,
    )


@dataclass
class _Run:
    """The training loop, which advances a `_State` in place."""

    model: PairPotential
    config: PotentialTrainingConfig
    optimizer: _Adam
    state: _State
    fixed: dict[str, mx.array]
    batches: _Batches
    held: _Batches | None

    def __post_init__(self) -> None:
        self.total = self.config.epochs * len(self.batches)
        self.evaluator = _Evaluator(self.model, self.config)
        # A separate function keeps the stored weights as inputs. Together with the optimizer,
        # the compiler could replace their difference by the step before rounding.
        self._follow = mx.compile(_follow_average)

    def steps(self) -> Iterator[TrainingProgress]:
        """Take the remaining steps and yield after each one."""

        numbers, count = self.state.numbers, len(self.batches)
        while numbers["step"] < self.total:
            epoch, done = divmod(numbers["step"], count)
            for batch in self.batches.order(self.config.seed, epoch)[done:]:
                loss = self._step(batch)
                last = numbers["step"] % count == 0
                yield TrainingProgress(
                    numbers["step"], epoch, loss, self._finish_epoch(epoch) if last else None
                )

    def _step(self, batch: tuple[np.ndarray, _Shape]) -> float:
        state, config, step = self.state, self.config, self.state.numbers["step"]
        old = state.parameters
        loss, sums, gradient = self.evaluator(old, self.fixed, self.batches, batch, training=True)
        rate = _learning_rate(config, step, self.total)
        new, moments = self.optimizer(old, gradient, state.moments, step + 1, rate)
        offset = {}
        if config.average_decay is not None:
            decay = mx.array(_average_decay(config.average_decay, step), dtype=self.model.dtype)
            follow = self._follow if mx.default_device() == mx.gpu else _follow_average
            offset = follow(state.offset, old, new, decay)
        mx.eval(loss, sums, new, moments, offset)
        value = float(loss.item())
        if not math.isfinite(value):
            raise FloatingPointError(f"the loss is {value} in step {step + 1}")
        state.parameters, state.moments, state.offset = new, moments, offset
        _add_sums(state.numbers["sums"], self.batches, batch[0], sums)
        state.numbers["step"] = step + 1
        return value

    def _finish_epoch(self, epoch: int) -> dict[str, float]:
        state, numbers = self.state, self.state.numbers
        rate = _learning_rate(self.config, numbers["step"] - 1, self.total)
        record = {"epoch": epoch, "learning_rate": rate}
        errors = _errors(numbers["sums"], self.config)
        record |= {f"training_{name}": value for name, value in errors.items()}
        numbers["sums"] = dict.fromkeys(_SUMS, 0.0)
        if self.held is not None:
            averaged = state.averaged()
            errors = _evaluate(self.evaluator, {**averaged, **self.fixed}, self.held)
            record |= {f"validation_{name}": value for name, value in errors.items()}
            if numbers["best_loss"] is None or errors["loss"] < numbers["best_loss"]:
                numbers["best_loss"], numbers["best_epoch"] = errors["loss"], epoch
                mx.eval(averaged)
                state.best = averaged
        numbers["history"].append(record)
        return record


__all__ = [
    "EnergyForceErrors",
    "PairPotential",
    "PotentialTrainingConfig",
    "PotentialTrainingResult",
    "TrainingProgress",
    "evaluate_potential",
    "train_potential",
]
