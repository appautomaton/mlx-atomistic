"""PET (Point Edge Transformer) interatomic potential for MLX.

Every size and cutoff of a PET model comes from the settings stored in its checkpoint, so one
implementation serves all model sizes. `PETModel` is the network, and `PETForceTerm` connects
it to the MD code.

By default, MLX rounds the inputs of matrix products on some Apple GPUs (TF32). This model avoids
that rounding, so ``MLX_ENABLE_TF32=0`` is not needed. With the rounding, the energies of 12 test
structures had errors of up to 2.1e-3 eV/atom.

The energy depends on geometry through the edge vectors alone. Each atom first gets its own
cutoff, which holds a set number of neighbors. An edge is kept if it is shorter than the mean
cutoff of its two atoms. Attention then runs over the kept edges of each atom.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._edge_force_term import (
    EdgeForceTerm,
    # Existing code imports this function from here.
    _sum_scaled_compensated,  # noqa: F401
)
from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip_graph import (
    CAPACITY_BUCKETS,
    MAX_KEPT_EDGES,
    CandidateGraph,
    CandidateGraphManager,
    _active_atoms,
    edge_capacity,
    edge_derivatives,
    pack_edges,
)
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

if TYPE_CHECKING:
    from mlx_atomistic.pet_weights import PETWeights

SOLVER_MODES = ("polished", "upstream")

# Fixed numbers of the upstream code. They are the same for every model size and are not
# settings. In particular, the two sixteens are not the neighbor target of the XS model.
_BISECTION_STEPS = 16
_SMALLEST_CUTOFF_FRACTION = 1.0 / 16.0
_SMALLEST_SLOPE = 1e-6
_TAPER_MARGIN = 1e-6
_DISTANCE_OFFSET = 1e-15
_SMALLEST_FACTOR = 1e-15
_LAYER_NORM_EPSILON = 1e-5

# Settings that select the equations. Another value needs a different forward pass.
_FIXED_SETTINGS: dict[str, Any] = {
    "normalization": "RMSNorm",
    "activation": "SwiGLU",
    "transformer_type": "PreLN",
    "featurizer_type": "feedforward",
    "cutoff_function": "Bump",
    "adaptive_cutoff_method": "solver",
    "zbl": False,
    "system_conditioning": False,
}
# Settings of features that are switched off. They have no effect.
_INACTIVE_SETTINGS = frozenset({"max_charge", "max_spin_multiplicity"})
_V2_SETTINGS = {
    "smooth_attention_cutoff": True,
    "head_type": "per_target",
    "num_head_layers": 2,
    "readout_type": None,
}
_LONG_RANGE_SETTINGS = frozenset(
    {"enable", "use_ewald", "smearing", "kspace_resolution", "interpolation_nodes"}
)


@dataclass(frozen=True)
class PETConfig:
    """Sizes and cutoffs of one PET model.

    Lengths are in Angstrom. The two optional fields describe the v2 cutoff.

    Attributes:
        cutoff: Largest neighbor distance.
        cutoff_width: Width of the taper that switches edges off.
        cutoff_width_adaptive: Width of the taper that counts neighbors in the search for
            the cutoff of each atom.
        num_neighbors_adaptive: Neighbor count that the cutoff of each atom aims for.
        d_pet: Width of edge features and attention tokens.
        d_node: Width of node features.
        d_head: Hidden width of the readout heads.
        d_feedforward: Hidden width of the edge feed-forward block.
        num_heads: Number of attention heads.
        num_gnn_layers: Number of message-passing layers.
        num_attention_layers: Number of attention layers in each message-passing layer.
        attention_temperature: Extra divisor of the attention scores.
        atomic_types: Supported atomic numbers in increasing order. The position of an
            element is its row in the embedding tables.
        smooth_attention_cutoff: Use the smooth central attention and full self weights.
        neighbor_range: Inclusive training range for the neighbor target, if variable.
    """

    cutoff: float
    cutoff_width: float
    cutoff_width_adaptive: float
    num_neighbors_adaptive: int
    d_pet: int
    d_node: int
    d_head: int
    d_feedforward: int
    num_heads: int
    num_gnn_layers: int
    num_attention_layers: int
    attention_temperature: float
    atomic_types: tuple[int, ...]
    smooth_attention_cutoff: bool = False
    neighbor_range: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Check types, ranges, and the relations between sizes."""

        for field in fields(self):
            value = getattr(self, field.name)
            if field.type == "int":
                valid = isinstance(value, int) and not isinstance(value, bool) and value > 0
            elif field.type == "float":
                valid = isinstance(value, float) and math.isfinite(value) and value > 0
            else:
                continue
            if not valid:
                raise ValueError(f"{field.name} must be a positive {field.type}, got {value!r}")
        if not isinstance(self.smooth_attention_cutoff, bool):
            raise ValueError("smooth_attention_cutoff must be a bool")
        if self.neighbor_range is not None:
            bounds = self.neighbor_range
            if (
                not isinstance(bounds, tuple)
                or len(bounds) != 2
                or any(type(n) is not int for n in bounds)
                or not 1 <= bounds[0] <= self.num_neighbors_adaptive <= bounds[1]
            ):
                raise ValueError("neighbor_range must contain the positive neighbor target")
        if max(self.cutoff_width, self.cutoff_width_adaptive) >= self.cutoff:
            raise ValueError("cutoff widths must be smaller than the cutoff")
        if self.d_pet % self.num_heads:
            raise ValueError("d_pet must be divisible by num_heads")
        if self.d_node == self.d_pet:
            # Upstream then leaves out four modules of each attention layer.
            raise ValueError("d_node equal to d_pet is not supported")
        types = self.atomic_types
        if (
            not isinstance(types, tuple)
            or not types
            or any(not isinstance(z, int) or isinstance(z, bool) for z in types)
            or list(types) != sorted(set(types))
            or types[0] < 1
            or types[-1] > 118
        ):
            raise ValueError("atomic_types must be increasing atomic numbers in [1, 118]")

    @property
    def head_width(self) -> int:
        """Return the width of one attention head."""

        return self.d_pet // self.num_heads

    @property
    def attention_scale(self) -> float:
        """Return the factor that multiplies the attention scores."""

        return 1.0 / (math.sqrt(self.head_width) * self.attention_temperature)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], atomic_types: Sequence[int]) -> PETConfig:
        """Build the configuration from the settings stored in a checkpoint.

        Args:
            settings: The ``model_hypers`` mapping of the checkpoint. It must hold exactly
                the known settings.
            atomic_types: Atomic numbers that the checkpoint supports.

        Returns:
            The validated configuration.

        Raises:
            ValueError: If a setting is missing, unknown, out of range, or selects an
                equation that this implementation does not have.
        """

        if not isinstance(settings, Mapping):
            raise ValueError("settings must be a mapping")
        names = {field.name for field in fields(cls)} - {
            "atomic_types",
            "smooth_attention_cutoff",
            "neighbor_range",
        }
        fixed = _FIXED_SETTINGS
        known = names | fixed.keys() | _INACTIVE_SETTINGS | {"long_range"}
        bounds = None
        if "variable_num_neighbors_adaptive" in settings:
            bounds = settings["variable_num_neighbors_adaptive"]
            if not isinstance(bounds, list):
                raise ValueError("variable_num_neighbors_adaptive must be a list")
            fixed = {**fixed, **_V2_SETTINGS}
            known |= _V2_SETTINGS.keys() | {"variable_num_neighbors_adaptive"}
        _require_names("settings", settings, known)
        for name, expected in fixed.items():
            value = settings[name]
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"setting {name} must be {expected!r}, got {value!r}")
        long_range = settings["long_range"]
        if not isinstance(long_range, Mapping):
            raise ValueError("setting long_range must be a mapping")
        _require_names("long_range settings", long_range, _LONG_RANGE_SETTINGS)
        if long_range["enable"] is not False:
            raise ValueError("long-range electrostatics are not supported")
        return cls(
            **{name: settings[name] for name in names},
            atomic_types=tuple(atomic_types),
            smooth_attention_cutoff=settings.get("smooth_attention_cutoff", False),
            neighbor_range=None if bounds is None else tuple(bounds),
        )


def _require_names(label: str, values: Mapping[str, Any], known: frozenset[str] | set[str]) -> None:
    missing, unknown = sorted(known - values.keys()), sorted(map(str, values.keys() - known))
    if missing or unknown:
        raise ValueError(f"{label} do not match: missing {missing}, unknown {unknown}")


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _length(vectors: mx.array) -> mx.array:
    """Return vector lengths. A zero vector has length 0 and gradient 0 instead of NaN."""

    squared = mx.sum(vectors * vectors, axis=-1)
    positive = squared > 0
    return mx.where(positive, mx.sqrt(mx.where(positive, squared, 1.0)), 0.0)


def _taper_angle(distance: mx.array, radius: mx.array, width: float) -> mx.array:
    position = (distance - (radius - width)) / width
    return mx.pi * mx.clip(position, _TAPER_MARGIN, 1.0 - _TAPER_MARGIN)


def _taper(distance: mx.array, radius: mx.array, width: float) -> mx.array:
    """Return 1 below ``radius - width``, 0 above ``radius``, and a smooth step between."""

    angle = _taper_angle(distance, radius, width)
    # The sine is never zero here. A tangent would be infinite in the middle of the step.
    return mx.sigmoid(2.0 * mx.cos(angle) / mx.sin(angle))


def _taper_slope(distance: mx.array, radius: mx.array, width: float) -> mx.array:
    """Return the derivative of `_taper` with respect to the radius."""

    value = _taper(distance, radius, width)
    sine = mx.sin(_taper_angle(distance, radius, width))
    return (2.0 * math.pi / width) * value * (1.0 - value) / (sine * sine)


def _kept_width(graph: CandidateGraph, counts: mx.array, largest: int) -> int:
    # Only the hard-limit diagnostic needs the index of the offending atom.
    return edge_capacity(
        counts if largest > MAX_KEPT_EDGES else np.asarray([largest]),
        limit=MAX_KEPT_EDGES,
        atom_indices=graph.active_indices,
    )


def _smooth_center_weights(logits: mx.array, factors: mx.array) -> mx.array:
    """Normalize PET v2 center weights in linear space, with a unit center key."""

    # Capping bounds the exponentials. Two exclusive scans avoid subtracting a
    # dominant key from the total and never form a quadratic competitor matrix.
    preference = mx.exp(5.0 * mx.tanh(logits / 5.0))
    f = mx.where(factors > _SMALLEST_FACTOR, factors, mx.stop_gradient(factors))
    established = preference * f**8
    others = mx.cumsum(established, axis=-1, inclusive=False) + mx.cumsum(
        established, axis=-1, inclusive=False, reverse=True
    )
    # The center can have no competitors. Inside keys get their full weight.
    inside = factors >= 1.0
    denominator = mx.where(inside, 1.0, others + (1.0 - factors) * preference)
    weights = mx.where(inside, preference, f * preference * others / denominator)
    return weights / mx.sum(weights, axis=-1, keepdims=True)


class PETModel:
    """Per-atom energies of one PET model in FP32 or FP64.

    The search for the cutoff of each atom has two modes. ``"upstream"`` repeats the upstream
    code, whose search stops slightly early. Forces then differ from the exact derivative of
    the energy. ``"polished"`` adds one Newton step without gradient, which removes this
    difference.

    Attributes:
        config: Settings of the model.
        solver: Mode of the cutoff search.
        dtype: Floating-point type of all arrays.
    """

    def __init__(
        self,
        weights: PETWeights,
        *,
        solver: str = "polished",
        dtype: mx.Dtype = mx.float32,
        num_neighbors: int | None = None,
    ) -> None:
        """Copy the parameters to MLX arrays.

        Args:
            weights: Parameters from `load_pet_package` or `load_pet_checkpoint`.
            solver: ``"polished"`` for dynamics, or ``"upstream"`` to reproduce the upstream
                forces exactly.
            dtype: ``mx.float32`` or ``mx.float64``. FP64 needs the CPU device.
            num_neighbors: Fixed target for this model within the trained range.
                Defaults to the checkpoint target. This is not a cap on edges.

        Raises:
            ValueError: If ``solver`` or ``dtype`` is not supported.
        """

        if solver not in SOLVER_MODES:
            raise ValueError(f"solver must be one of {SOLVER_MODES}, got {solver!r}")
        if dtype not in (mx.float32, mx.float64):
            raise ValueError("dtype must be mx.float32 or mx.float64")
        config = weights.config
        if num_neighbors is not None:
            target = config.num_neighbors_adaptive
            low, high = config.neighbor_range or (target, target)
            if type(num_neighbors) is not int or not low <= num_neighbors <= high:
                raise ValueError(f"num_neighbors must be an integer in [{low}, {high}]")
            config = replace(config, num_neighbors_adaptive=num_neighbors)
        self.config = config
        self.solver = solver
        self.dtype = dtype
        self._energy_scale = weights.energy_scale
        self._inference_admission = _admission.Workspace()
        self._parameter_itemsize = 8 if dtype == mx.float64 else 4
        parameters = sum(value.size for value in weights.arrays.values())
        _admission.admit(additional_bytes=self._parameter_itemsize * parameters)
        self._arrays = {
            name: mx.array(value, dtype=dtype) for name, value in weights.arrays.items()
        }
        # Upstream leaves this epsilon at the resolution of the working precision.
        self._rms_epsilon = float(mx.finfo(dtype).eps)

    def atom_cutoffs(self, distance: mx.array, mask: mx.array) -> mx.array:
        """Find the cutoff of each atom that holds the target number of neighbors.

        The neighbor count is a sum of tapers plus a cubic term that alone reaches the target
        at the largest cutoff. It never decreases with the radius, so there is one solution.
        The gradient comes from one final Newton step on the count at the given distances.

        Args:
            distance: Length of every candidate edge, shape ``(A, K)``.
            mask: True for real edges, shape ``(A, K)``.

        Returns:
            The cutoff of each atom, shape ``(A,)``.
        """

        config = self.config
        largest, target = config.cutoff, config.num_neighbors_adaptive
        width = config.cutoff_width_adaptive
        smallest = largest * _SMALLEST_CUTOFF_FRACTION
        fixed = mx.stop_gradient(distance)

        def excess(radius: mx.array, lengths: mx.array) -> mx.array:
            counted = mx.where(mask, _taper(lengths, radius[:, None], width), 0.0)
            return mx.sum(counted, axis=1) + target * (radius / largest) ** 3 - target

        def slope(radius: mx.array) -> mx.array:
            slopes = mx.where(mask, _taper_slope(fixed, radius[:, None], width), 0.0)
            total = mx.sum(slopes, axis=1) + 3.0 * target * (radius / largest) ** 2 / largest
            return mx.maximum(total, _SMALLEST_SLOPE)

        low = mx.zeros(distance.shape[:1], dtype=self.dtype)
        high = low + largest
        radius = 0.5 * high
        for _ in range(_BISECTION_STEPS):
            below = excess(radius, fixed) <= 0
            low, high = mx.where(below, radius, low), mx.where(below, high, radius)
            radius = 0.5 * (low + high)
        if self.solver == "polished":
            radius = mx.clip(radius - excess(radius, fixed) / slope(radius), smallest, largest)
        radius = mx.stop_gradient(radius)
        step = excess(radius, distance) / mx.stop_gradient(slope(radius))
        return mx.clip(radius - step, smallest, largest)

    def atom_energies(
        self, species: mx.array, graph: CandidateGraph, vectors: mx.array, capacity: int
    ) -> tuple[mx.array, mx.array]:
        """Evaluate the network for every atom of a graph.

        This function can run inside ``mx.grad`` with respect to ``vectors``. Rejected
        candidates also get a gradient, because they count in the search for the cutoffs.
        Only first derivatives are correct, because the last step of that search treats the
        slope as a constant.

        Args:
            species: Row of each local atom in the element tables, shape ``(A,)``. The row is
                the position of the element in ``config.atomic_types``.
            graph: Candidate graph that covers ``config.cutoff``.
            vectors: Edge vectors of all candidates, shape ``(A, K, 3)``.
            capacity: Array width for the kept edges.

        Returns:
            Energies in eV without the composition energies, shape ``(A,)``, and the number
            of kept edges of each atom. Discard the energies if any count exceeds
            an explicit ``capacity``.
        """

        energies, counts, _ = self._forward(species, graph, vectors, capacity)
        return energies, counts

    def _admit_inference(self, atoms: int, candidates: int, capacity: int) -> None:
        config = self.config
        width = int(min(candidates, capacity)) + 1  # Attention includes the center.
        # Cutoff and ranking scratch, multihead score and softmax, token
        # projections and feed-forward activations. Allow saved activations
        # across layers because atom_energies also supports differentiation.
        cutoff = 32 * candidates
        attention = 4 * config.num_heads * width**2
        features = (8 * config.d_pet + 4 * config.d_feedforward) * width
        depth = config.num_gnn_layers * config.num_attention_layers
        self._inference_admission.check(
            self._parameter_itemsize * atoms * (cutoff + depth * (attention + features))
        )

    def _forward(
        self, species: mx.array, graph: CandidateGraph, vectors: mx.array, capacity: int | None
    ) -> tuple[mx.array, mx.array, int]:
        """Choose a width on first use or execute at a known width without a host read."""
        config, arrays = self.config, self._arrays
        if capacity is None:
            self._inference_admission.check(
                self._parameter_itemsize * 32 * graph.neighbors.size
            )
        elif capacity > 0:
            self._admit_inference(*graph.neighbors.shape, capacity)
        distance = _length(vectors) + _DISTANCE_OFFSET
        radius = self.atom_cutoffs(distance, graph.mask)
        pair_radius = 0.5 * (radius[:, None] + radius[graph.neighbors])
        keep = distance <= pair_radius
        if capacity is None:
            counts = mx.sum(mx.stop_gradient(keep & graph.mask), axis=1)
            capacity = _kept_width(graph, counts, int(mx.max(counts).item()))
            self._admit_inference(*graph.neighbors.shape, capacity)
        edges = pack_edges(graph, keep, capacity)

        taper = _taper(edges.gather(distance), edges.gather(pair_radius), config.cutoff_width)
        factors = mx.where(edges.mask, taper, 0.0)
        kept = edges.gather(vectors)
        length = mx.sqrt(mx.sum(kept * kept, axis=-1, keepdims=True) + _DISTANCE_OFFSET)
        geometry = mx.concatenate([kept, length], axis=-1)
        neighbors = species[edges.gather(graph.neighbors)]

        node = arrays["node_embedders.0.weight"][species]
        message = arrays["edge_embedder.weight"][neighbors]
        bias = self._attention_bias(factors, edges.mask)
        for layer in range(config.num_gnn_layers):
            inputs = [self._linear(f"gnn_layers.{layer}.edge_embedder", geometry)]
            if layer > 0:
                inputs.append(arrays[f"gnn_layers.{layer}.neighbor_embedder.weight"][neighbors])
            inputs.append(message)
            edge = self._mlp(f"gnn_layers.{layer}.compress", mx.concatenate(inputs, axis=-1))
            for block in range(config.num_attention_layers):
                name = f"gnn_layers.{layer}.trans.layers.{block}"
                node, edge = self._transformer_layer(name, node, edge, bias)
            opposite = edge.reshape(-1, config.d_pet)[edges.reverse]
            both = self._layer_norm(
                f"combination_norms.{layer}", mx.concatenate([edge, opposite], axis=-1)
            )
            message = message + edge + self._mlp(f"combination_mlps.{layer}", both)

        edge_energies = factors * self._readout("edge", message)
        energies = self._readout("node", node) + mx.sum(edge_energies, axis=1)
        return self._energy_scale * energies, edges.counts, capacity

    def _transformer_layer(
        self, name: str, node: mx.array, edge: mx.array, bias: tuple[mx.array, mx.array | None]
    ) -> tuple[mx.array, mx.array]:
        """Update the node and edge features of each atom with one attention layer."""

        center = self._linear(f"{name}.center_contraction", node)
        tokens = mx.concatenate([center[:, None], edge], axis=1)
        update = self._attention(
            f"{name}.attention", self._rms_norm(f"{name}.norm_attention", tokens), bias
        )
        node = node + self._linear(f"{name}.center_expansion", update[:, 0])
        node = node + self._gated(
            f"{name}.center_mlp", self._rms_norm(f"{name}.norm_center_features", node)
        )
        edge = edge + update[:, 1:]
        edge = edge + self._gated(f"{name}.mlp", self._rms_norm(f"{name}.norm_mlp", edge))
        return node, edge

    def _attention_bias(
        self, factors: mx.array, mask: mx.array
    ) -> tuple[mx.array, mx.array | None]:
        """Build shared neighbor biases and optional center factors once per graph."""

        logarithm = mx.log(mx.maximum(factors, _SMALLEST_FACTOR))
        edge = mx.where(factors > 0, logarithm, -mx.inf)
        center = mx.zeros((factors.shape[0], 1), dtype=self.dtype)
        bias = mx.concatenate([center, edge], axis=1)[:, None, None, :]
        if not self.config.smooth_attention_cutoff:
            return bias, None
        # A neighbor attends to itself at full weight, except in padded slots.
        slots = mx.arange(factors.shape[1] + 1)
        diagonal = slots[1:, None] == slots[None, :]
        bias = mx.where(diagonal & mask[:, None, :, None], 0.0, bias)
        keys = mx.concatenate([mx.ones_like(center), factors], axis=1)
        return bias, keys[:, None, None, :]

    def _attention(
        self, name: str, tokens: mx.array, bias: tuple[mx.array, mx.array | None]
    ) -> mx.array:
        # The attention built into MLX computes its softmax in FP32, so it is written out here.
        atoms, length, _ = tokens.shape
        config = self.config
        mixed = self._linear(f"{name}.input_linear", tokens)
        mixed = mixed.reshape(atoms, length, 3, config.num_heads, config.head_width)
        query, key, value = mixed.transpose(2, 0, 3, 1, 4)
        scores = config.attention_scale * matmul_fp32(query, key.swapaxes(-1, -2))
        additive, center_factors = bias
        if center_factors is None:
            weights = mx.softmax(scores + additive, axis=-1)
        else:
            center = _smooth_center_weights(scores[:, :, :1], center_factors)
            neighbors = mx.softmax(scores[:, :, 1:] + additive, axis=-1)
            weights = mx.concatenate([center, neighbors], axis=2)
        joined = matmul_fp32(weights, value).swapaxes(1, 2)
        return self._linear(f"{name}.output_linear", joined.reshape(tokens.shape))

    def _readout(self, side: str, features: mx.array) -> mx.array:
        hidden = _silu(self._mlp(f"{side}_heads.energy.0", features))
        return self._linear(f"{side}_last_layers.energy.0.energy___0", hidden)[..., 0]

    def _linear(self, name: str, x: mx.array) -> mx.array:
        return linear_fp32(x, self._arrays[f"{name}.weight"]) + self._arrays[f"{name}.bias"]

    def _mlp(self, name: str, x: mx.array) -> mx.array:
        return self._linear(f"{name}.2", _silu(self._linear(f"{name}.0", x)))

    def _gated(self, name: str, x: mx.array) -> mx.array:
        value, gate = mx.split(self._linear(f"{name}.w_in", x), 2, axis=-1)
        return self._linear(f"{name}.w_out", value * mx.sigmoid(gate))

    def _rms_norm(self, name: str, x: mx.array) -> mx.array:
        mean_square = mx.mean(x * x, axis=-1, keepdims=True)
        return self._arrays[f"{name}.weight"] * x / mx.sqrt(mean_square + self._rms_epsilon)

    def _layer_norm(self, name: str, x: mx.array) -> mx.array:
        centered = x - mx.mean(x, axis=-1, keepdims=True)
        variance = mx.mean(centered * centered, axis=-1, keepdims=True)
        scaled = centered / mx.sqrt(variance + _LAYER_NORM_EPSILON)
        return self._arrays[f"{name}.weight"] * scaled + self._arrays[f"{name}.bias"]


class PETForceTerm(EdgeForceTerm):
    """Force term for a PET model on all atoms or on a fixed set of active atoms.

    Positions are in Angstrom, energies in kJ/mol, and forces in kJ/mol/Angstrom. The term
    builds its own neighbor graph with all periodic images, so molecules, surfaces, small
    cells, and skewed cells all work. With active atoms, only these enter the model. All
    other atoms get exactly zero force.

    A constant composition energy belongs to each element. `energy_forces` leaves it out,
    because it would cost precision in FP32. `per_atom_energies` includes it. MD and ASE
    report the energy without it, so their energies differ from the upstream calculator by a
    constant for each composition. Forces, stress, and energy differences between structures
    of one composition do not depend on it.

    Each evaluation reads positions and edge counts on the host. The MD code therefore never
    compiles this term. Running it inside ``mx.compile`` is an error, and so is
    differentiating its energy, forces, or virial with MLX. `per_atom_energies` returns NumPy
    values, which MLX treats as constants. Use `energy_forces_virial` for derivatives.

    Attributes:
        model: The network.
        atomic_numbers: Atomic numbers of the complete system in atom order.
        name: Energy component label for MD diagnostics.
    """

    def __init__(
        self,
        weights: PETWeights,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        *,
        active_indices: Sequence[int] | np.ndarray | None = None,
        pbc: Sequence[bool] | None = None,
        skin: float = 0.5,
        solver: str = "polished",
        dtype: mx.Dtype = mx.float32,
        name: str = "pet",
        num_neighbors: int | None = None,
        energy_reference: Literal["default", "nsp"] = "default",
    ) -> None:
        """Bind a PET model to the elements of one system.

        Args:
            weights: Parameters from `load_pet_package` or `load_pet_checkpoint`.
            atomic_numbers: Atomic numbers of the complete system in atom order.
            active_indices: Atoms that enter the model. The default is all atoms.
            pbc: Periodicity of each axis. The default is periodic along all axes when a cell
                is given. An explicit value always applies, also when ASE atoms state another
                periodicity.
            skin: Extra radius of the neighbor graph. A larger value gives fewer rebuilds and
                more candidate edges.
            solver: Mode of the cutoff search. See `PETModel`.
            dtype: Floating-point type of the model. FP64 needs the CPU device.
            name: Energy component label for MD diagnostics.
            num_neighbors: Neighbor target within the trained range, fixed for this term.
            energy_reference: Isolated-atom reference for `per_atom_energies`.
                The default uses the checkpoint convention. ``"nsp"`` selects
                non-spin-polarized atoms, the v1.6 convention. This constant
                shift does not affect interaction energies, forces or stress.

        Raises:
            ValueError: If an element is not supported or an option is invalid.
        """

        numbers = np.array(atomic_numbers)
        if numbers.ndim != 1 or not numbers.size or not np.issubdtype(numbers.dtype, np.integer):
            raise ValueError("atomic_numbers must be a nonempty vector of integers")
        if energy_reference not in ("default", "nsp"):
            raise ValueError("energy_reference must be 'default' or 'nsp'")
        self.model = PETModel(weights, solver=solver, dtype=dtype, num_neighbors=num_neighbors)
        self.atomic_numbers = numbers
        self.name = name
        self._graphs = CandidateGraphManager(
            self.model.config.cutoff, skin=skin, pbc=pbc, active_indices=active_indices
        )
        self._capacity = CAPACITY_BUCKETS[0]
        self._atom_count = numbers.size
        active = numbers[_active_atoms(active_indices, numbers.size)]
        types = np.array(self.model.config.atomic_types)
        unsupported = sorted(set(active.tolist()) - set(types.tolist()))
        if unsupported:
            raise ValueError(f"the model does not support atomic numbers {unsupported}")
        species = np.searchsorted(types, active)
        self._species = mx.array(species, dtype=mx.int32)
        composition = weights.composition_energies
        if energy_reference == "nsp" and weights.nsp_composition_energies is not None:
            composition = weights.nsp_composition_energies
        self._composition = composition[species]

    def _derivatives(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        graph, vectors, energies, gradient = self._evaluate(positions, cell, derivative=True)
        return energies, *edge_derivatives(graph, vectors, gradient)

    def per_atom_energies(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None = None
    ) -> np.ndarray:
        """Return the complete energy of each atom in FP64.

        Args:
            positions: Positions of the complete system, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.

        Returns:
            Energies in kJ/mol including the composition energies, shape ``(N,)``. Inactive
            atoms have zero. The sum is the total energy of the model. The values are
            constants for MLX, so ``mx.grad`` gives zero for them.
        """

        graph, _, energies, _ = self._evaluate(positions, cell, derivative=False)
        energies_np = np.asarray(energies, dtype=np.float64)
        result = np.zeros(self._atom_count)
        result[graph.active_indices] = (energies_np + self._composition) * EV_TO_KJ_MOL_CODATA
        return result

    def _evaluate(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None,
        *,
        derivative: bool,
    ) -> tuple[CandidateGraph, mx.array, mx.array, mx.array | None]:
        """Return the graph, edge vectors, energies in eV, and gradient on edge vectors."""

        if np.shape(positions) != (self._atom_count, 3):
            raise ValueError(f"positions must have shape ({self._atom_count}, 3)")
        first_graph = self._graphs.graph is None
        graph, vectors = self._graphs.update_and_edge_vectors(
            positions, cell, dtype=self.model.dtype
        )
        # Size the first wide graph before attention. On subsequent evaluations
        # check for growth together with the outputs, with no extra host barrier.
        size_first = first_graph and graph.neighbors.shape[1] > self._capacity

        def energy(edge_vectors: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array, int]]:
            outputs = self.model._forward(
                self._species, graph, edge_vectors, None if size_first else self._capacity
            )
            return mx.sum(outputs[0]), outputs

        while True:
            if derivative:
                (_, (energies, counts, width)), gradient = mx.value_and_grad(energy)(vectors)
            else:
                (_, (energies, counts, width)), gradient = energy(vectors), None
            if size_first:
                # The exact degree already determined the width inside _forward.
                self._capacity = width
                return graph, vectors, energies, gradient
            max_edges = mx.max(counts)
            if derivative:
                mx.eval(energies, max_edges, gradient)
            else:
                mx.eval(energies, max_edges)
            largest = int(max_edges.item())
            if largest <= width:
                return graph, vectors, energies, gradient
            self._capacity = _kept_width(graph, counts, largest)
