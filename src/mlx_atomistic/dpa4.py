"""DPA4 interatomic potential for MLX, as used by the DPA-4.5 checkpoints.

DPA4 (also called SeZM) is an equivariant message-passing network. Each atom carries features
of degrees 0 to 4. A message rotates the features of the neighbor into a frame along the bond,
mixes them there with SO(2)-equivariant layers, and rotates the result back.

The DPA-4.5 settings make the network even under inversion and keep only the orders 0 and ±1
in the bond frame. Order 0 is then a spherical harmonic of the bond direction, and the orders
±1 are its derivatives along two directions normal to the bond. This module evaluates both as
polynomials of the bond direction, so it needs no Wigner matrices. The result does not depend
on the choice of the two normal directions.

Energy is the only network output. Forces and the virial are its derivatives. All matrix
products use FP32 operands on Metal, so ``MLX_ENABLE_TF32=0`` is not needed for accuracy.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip_graph import (
    MAX_KEPT_EDGES,
    CandidateGraph,
    CandidateGraphManager,
    edge_capacity,
    edge_derivatives,
    pack_edges,
)
from mlx_atomistic.pet import _sum_scaled_compensated
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

if TYPE_CHECKING:
    from mlx_atomistic.dpa4_weights import DPA4Weights

# Fixed numbers of the upstream code at the pinned revision. They are not settings.
_LENGTH_EPSILON = 1e-7
_SCALAR_NORM_EPSILON = 1e-7
_EQUIVARIANT_NORM_EPSILON = 1e-5
_NULL_MASS_EPSILON = 1e-7
_ENVELOPE_SERIES = (1.0, 4.0, 10.0, 20.0, 35.0)
_CHARGE_OFFSET = 100
_CHARGE_ROWS = 200
_MULTIPLICITY_ROWS = 100
_REFERENCE_CHARGE_SPIN = (0, 1)
_ELEMENT_COUNT = 118


@dataclass(frozen=True)
class DPA4Config:
    """Sizes of one DPA-4.5 network.

    Attributes:
        cutoff: Largest neighbor distance in Angstrom.
        channels: Width of the atom features.
        focus_channels: Width of the messages between neighbors.
        degrees: Largest degree of each interaction block. It must not decrease.
        mixing_layers: Number of SO(2) layers in each block.
        radial_functions: Number of Gaussian functions of the distance.
        radial_rank: Rank of the distance-dependent coupling between degrees.
        density_floor: Constant added to the neighbor count of an atom, in units of the mean
            count in the training data.
        tasks: Names of the training tasks. Each one is a level of theory with its own energy
            zero.
    """

    cutoff: float
    channels: int
    focus_channels: int
    degrees: tuple[int, ...]
    mixing_layers: tuple[int, ...]
    radial_functions: int
    radial_rank: int
    density_floor: float
    tasks: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject sizes that the equations of this module do not cover."""

        if not self.degrees or list(self.degrees) != sorted(self.degrees) or self.degrees[0] < 1:
            raise ValueError("degrees must be positive and must not decrease")
        if len(self.mixing_layers) != len(self.degrees) or min(self.mixing_layers) < 1:
            raise ValueError("mixing_layers must have one positive entry for each block")
        sizes = (self.channels, self.focus_channels, self.radial_functions, self.radial_rank)
        if min(sizes) < 1 or not self.tasks:
            raise ValueError("all sizes must be positive")
        if not (math.isfinite(self.cutoff) and self.cutoff > 0 and self.density_floor > 0):
            raise ValueError("cutoff and density_floor must be positive")

    @property
    def max_degree(self) -> int:
        """Largest degree of the atom features."""

        return self.degrees[-1]

    @property
    def hidden_channels(self) -> int:
        """Width of the grid product in the feed-forward blocks."""

        return _gated_width(self.channels)

    @property
    def readout_channels(self) -> int:
        """Width of the hidden layer that turns the atom features into an energy."""

        return _gated_width(self.channels + len(self.tasks))


def _gated_width(inputs: int) -> int:
    """Return the upstream width of a gated layer, 8/3 of its inputs in steps of 32."""

    return 32 * math.ceil(8.0 * inputs / 3.0 / 32.0)


def harmonic_tables(max_degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand real spherical harmonics and their gradients in monomials.

    The harmonics are solid harmonics scaled so that the squares of one degree sum to one on
    the unit sphere. Orders run from ``-l`` to ``l``. Signs follow the upstream basis, where
    degree 1 is ``(y, z, -x)``.

    Args:
        max_degree: Largest degree ``L``.

    Returns:
        Exponents of ``x``, ``y`` and ``z`` for each of ``M`` monomials with shape ``(M, 3)``,
        harmonic coefficients with shape ``(M, (L + 1)**2)``, and gradient coefficients with
        shape ``(M, 3, (L + 1)**2)``.
    """

    exponents = [
        (a, b, total - a - b)
        for total in range(max_degree + 1)
        for a in range(total, -1, -1)
        for b in range(total - a, -1, -1)
    ]
    row = {powers: index for index, powers in enumerate(exponents)}
    values = np.zeros((len(exponents), (max_degree + 1) ** 2))
    for degree in range(max_degree + 1):
        center = degree * (degree + 1)
        for order in range(degree + 1):
            # Terms are (-(x + iy) / 2)^p ((x - iy) / 2)^q z^s with p - q = order.
            total = np.zeros(len(exponents), dtype=np.complex128)
            norm = math.sqrt(math.factorial(degree + order) * math.factorial(degree - order))
            for q in range((degree - order) // 2 + 1):
                p, s = q + order, degree - order - 2 * q
                scale = norm * (-0.5) ** p * 0.5**q
                scale /= math.factorial(p) * math.factorial(q) * math.factorial(s)
                for i in range(p + 1):
                    for j in range(q + 1):
                        power = (p + q - i - j, i + j, s)
                        phase = 1j**i * (-1j) ** j
                        total[row[power]] += scale * math.comb(p, i) * math.comb(q, j) * phase
            if order == 0:
                values[:, center] = total.real
            else:
                values[:, center + order] = math.sqrt(2.0) * total.real
                values[:, center - order] = -math.sqrt(2.0) * total.imag
    gradients = np.zeros((len(exponents), 3, values.shape[1]))
    for index, powers in enumerate(exponents):
        for axis in range(3):
            if powers[axis]:
                lower = list(powers)
                lower[axis] -= 1
                gradients[row[tuple(lower)], axis] += powers[axis] * values[index]
    return np.array(exponents), values, gradients


def _degree_index(max_degree: int) -> np.ndarray:
    """Return the degree of each packed coefficient."""

    return np.repeat(np.arange(max_degree + 1), 2 * np.arange(max_degree + 1) + 1)


def _balance_weights(max_degree: int, channels: int) -> np.ndarray:
    """Return the weight of each coefficient in the norm that averages over degrees."""

    degree = _degree_index(max_degree)
    scale = 1.0 / ((max_degree + 1) * channels)
    return (scale / (2 * degree + 1)).astype(np.float32)


def _order_rescale(max_degree: int) -> np.ndarray:
    """Return the factors that compensate the dropped orders above one."""

    degree = _degree_index(max_degree)
    return np.where(degree > 1, np.sqrt((2.0 * degree + 1.0) / 3.0), 1.0).astype(np.float32)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _project(x: mx.array, weight: mx.array) -> mx.array:
    """Multiply the last axis by an input-by-output matrix, the layout of the checkpoint."""

    return linear_fp32(x, weight.T)


def _degree_linear(x: mx.array, weight: mx.array) -> mx.array:
    """Mix channels with one matrix for each degree. The degree axis is axis 1."""

    parts = [
        _project(x[:, degree * degree : (degree + 1) ** 2], weight[degree])
        for degree in range(weight.shape[0])
    ]
    return mx.concatenate(parts, axis=1)


def _tangent_frame(direction: mx.array) -> mx.array:
    """Return two unit vectors normal to each unit direction, shape ``(E, 2, 3)``.

    The sign of ``z`` selects one of two formulas, and each of them is smooth on its half of
    the sphere. The switch does not affect the energy, which does not depend on this choice.
    """

    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    sign = mx.stop_gradient(mx.where(z >= 0, mx.ones_like(z), -mx.ones_like(z)))
    a = -1.0 / (sign + z)
    b = x * y * a
    first = mx.stack([1.0 + sign * x * x * a, sign * b, -sign * x], axis=-1)
    second = mx.stack([b, sign + y * y * a, -y], axis=-1)
    return mx.stack([first, second], axis=1)


@dataclass(frozen=True)
class _Edges:
    """Geometry of the packed edges. ``E = A * M`` counts all slots, also unused ones."""

    neighbors: mx.array  # Local index of the neighbor, (E,).
    envelope: mx.array  # Smooth weight that is zero at the cutoff and in unused slots, (A, M).
    harmonics: mx.array  # Harmonics of the bond direction, (E, D).
    rotations: dict[int, mx.array]  # Map to the bond frame for each degree, (E, 3L + 1, D).
    inverse_root_count: mx.array  # One over the root of the floored neighbor count, (A, 1, 1).


class DPA4Model:
    """Per-atom energies of one DPA-4.5 network in FP32 or FP64.

    Attributes:
        config: Sizes of the network.
        dtype: Floating-point type of all arrays.
    """

    def __init__(self, weights: DPA4Weights, *, dtype: mx.Dtype = mx.float32) -> None:
        """Copy the parameters to MLX arrays.

        Args:
            weights: Parameters from `load_dpa4_package` or `load_dpa4_checkpoint`.
            dtype: ``mx.float32`` or ``mx.float64``. FP64 needs the CPU device.

        Raises:
            ValueError: If ``dtype`` is not supported.
        """

        if dtype not in (mx.float32, mx.float64):
            raise ValueError("dtype must be mx.float32 or mx.float64")
        self.config = weights.config
        self.dtype = dtype
        self._itemsize = 8 if dtype == mx.float64 else 4
        self._inference_admission = _admission.Workspace()
        parameters = sum(array.size for array in weights.arrays.values())
        _admission.admit(additional_bytes=self._itemsize * parameters)
        self._arrays = {name: self._constant(value) for name, value in weights.arrays.items()}

        degrees = sorted(set(self.config.degrees))
        exponents, values, gradients = harmonic_tables(self.config.max_degree)
        self._exponents = mx.array(exponents, dtype=mx.int32)
        self._harmonic_table = self._constant(values)
        self._gradient_table = self._constant(gradients.reshape(len(exponents), -1))
        self._degree_of = {
            degree: mx.array(_degree_index(degree), dtype=mx.int32) for degree in degrees
        }
        self._balance = {
            degree: self._constant(_balance_weights(degree, self.config.channels))
            for degree in degrees
        }
        self._rescale = {degree: self._constant(_order_rescale(degree)) for degree in degrees}

    def _constant(self, value: np.ndarray) -> mx.array:
        return mx.array(value, dtype=self.dtype)

    def atom_energies(
        self,
        species: mx.array,
        graph: CandidateGraph,
        vectors: mx.array,
        capacity: int,
        *,
        task: str,
        charge: int = 0,
        spin_multiplicity: int = 1,
    ) -> mx.array:
        """Evaluate the network for every atom of a graph.

        This function can run inside ``mx.grad`` with respect to ``vectors``.

        Args:
            species: Atomic number minus one of each atom, shape ``(A,)``.
            graph: Candidate graph that covers ``config.cutoff``.
            vectors: Vector from each atom to its candidates, shape ``(A, K, 3)``.
            capacity: Array width that holds the edges within the cutoff of every atom.
            task: One of ``config.tasks``.
            charge: Total charge of the system.
            spin_multiplicity: Spin multiplicity of the system.

        Returns:
            Network outputs in eV, shape ``(A,)``. They contain neither the energies of the
            isolated atoms nor the subtraction of `isolated_outputs`.

        Raises:
            ValueError: If the graph is shorter than the cutoff or a condition is invalid.
        """

        if graph.cutoff < self.config.cutoff:
            raise ValueError(
                f"the neighbor list covers {graph.cutoff} Angstrom, but the model needs "
                f"{self.config.cutoff} Angstrom"
            )
        self._admit_inference(species.shape[0], capacity)
        squared = mx.stop_gradient(mx.sum(vectors * vectors, axis=-1))
        edges = pack_edges(graph, squared < self.config.cutoff**2, capacity)
        return self._forward(
            species,
            edges.gather(graph.neighbors),
            edges.mask,
            edges.gather(vectors),
            task,
            self._condition(charge, spin_multiplicity),
        )

    def isolated_outputs(self, species: mx.array, *, task: str) -> mx.array:
        """Return the network outputs of isolated neutral singlet atoms.

        Upstream subtracts these outputs for every task that has a table of isolated-atom
        energies. A singlet atom without neighbors then has exactly its table energy. The
        tables seem to describe ground-state atoms instead, so absolute energies carry a
        constant error for each element. See `DPA4ForceTerm`.

        Args:
            species: Atomic number minus one of each atom, shape ``(A,)``.
            task: One of ``config.tasks``.

        Returns:
            Network outputs in eV, shape ``(A,)``.
        """

        atoms = species.shape[0]
        self._admit_inference(atoms, 1)
        vectors = mx.broadcast_to(self._constant(np.array([1.0, 0.0, 0.0])), (atoms, 1, 3))
        return self._forward(
            species,
            mx.arange(atoms, dtype=mx.int32)[:, None],
            mx.zeros((atoms, 1), dtype=mx.bool_),
            vectors,
            task,
            self._condition(*_REFERENCE_CHARGE_SPIN),
        )

    def _admit_inference(self, atoms: int, width: int) -> None:
        """Reserve the activations that one energy and its gradient keep alive."""

        self._inference_admission.check(
            self._itemsize * atoms * (width * self._floats_per_edge + self._floats_per_atom)
        )

    @property
    def _floats_per_edge(self) -> int:
        """Estimated numbers kept for each edge slot during one gradient evaluation."""

        config = self.config
        total = 0
        for degree, layers in zip(config.degrees, config.mixing_layers, strict=True):
            packed, local = (degree + 1) ** 2, 3 * degree + 1
            # Gathered and returned messages, then five activations for each SO(2) layer.
            total += config.focus_channels * (3 * packed + (5 * layers + 6) * local)
        return total + 16 * config.channels * (config.max_degree + 1)

    @property
    def _floats_per_atom(self) -> int:
        """Estimated numbers kept for each atom during one gradient evaluation."""

        config, grid = self.config, 0
        for block in range(len(config.degrees)):
            points = self._arrays[_grid_name(f"descriptor.blocks.{block}.ffns.0")].shape[0]
            packed = (config.degrees[block] + 1) ** 2
            grid += config.hidden_channels * (3 * points + 6 * packed)
            grid += 8 * config.channels * packed
        return 2 * grid

    def _condition(self, charge: int, spin_multiplicity: int) -> mx.array:
        """Return the shift of the element features for one charge and multiplicity."""

        name = "descriptor.charge_spin_embedding"
        inputs = mx.concatenate(
            [
                self._arrays[f"{name}.charge_embedding.adam_type_embedding"][
                    charge + _CHARGE_OFFSET
                ],
                self._arrays[f"{name}.spin_embedding.adam_type_embedding"][spin_multiplicity],
            ]
        )
        mixed = _project(inputs[None], self._arrays[f"{name}.mix_layer.w"])
        return _silu(mixed + self._arrays[f"{name}.mix_layer.b"])

    def _forward(
        self,
        species: mx.array,
        neighbors: mx.array,
        mask: mx.array,
        vectors: mx.array,
        task: str,
        condition: mx.array,
    ) -> mx.array:
        descriptor = self._descriptor(species, neighbors, mask, vectors, condition)
        return self._readout(descriptor, task)

    def _descriptor(
        self,
        species: mx.array,
        neighbors: mx.array,
        mask: mx.array,
        vectors: mx.array,
        condition: mx.array,
    ) -> mx.array:
        """Return the scalar features of each atom, shape ``(A, C)``."""

        config, arrays = self.config, self._arrays
        atoms, width = neighbors.shape
        flat = vectors.reshape(-1, 3)
        length = mx.sqrt(mx.sum(flat * flat, axis=-1, keepdims=True) + _LENGTH_EPSILON**2)
        edges = self._edges(neighbors, mask, flat, length)
        envelope = edges.envelope.reshape(-1, 1)

        offsets = length - arrays["descriptor.radial_basis.adam_freqs"]
        spacing = config.cutoff / (config.radial_functions - 1)
        basis = mx.exp(offsets * offsets * (-0.5 / (spacing * spacing)))
        basis = mx.where(mask.reshape(-1, 1), basis, 0.0)

        element = arrays["descriptor.type_embedding.adam_type_embedding"][species] + condition
        radial = _silu(_project(basis, arrays["descriptor.radial_embedding.net.0.w"]))
        radial = _project(radial, arrays["descriptor.radial_embedding.net.2.w"]) * envelope
        radial = radial.reshape(-1, config.max_degree + 1, config.channels)

        scalar = self._modulated_elements(species, element, edges, basis, flat, length)
        tensor = self._initial_tensors(edges, radial, atoms, width)
        x = mx.concatenate([scalar[:, None], tensor], axis=1)

        pair = element[:, None] + element[neighbors]
        radial = radial + pair.reshape(-1, 1, config.channels)
        for block, degree in enumerate(config.degrees):
            name = f"descriptor.blocks.{block}"
            size = (degree + 1) ** 2
            low = x[:, :size]
            low = low + self._convolution(name, block, low, edges, radial)
            normed = self._equivariant_norm(f"{name}.pre_ffn_norms.0", low, degree)
            low = low + self._grid_feed_forward(f"{name}.ffns.0", normed)
            # Rows above the degree of this block pass on unchanged to a later block.
            x = mx.concatenate([low, x[:, size:]], axis=1) if size < x.shape[1] else low

        x = self._equivariant_norm("descriptor.readout_norm", x, config.max_degree)
        return x[:, 0] + self._scalar_feed_forward("descriptor.output_ffn", x)

    def _edges(
        self, neighbors: mx.array, mask: mx.array, vectors: mx.array, length: mx.array
    ) -> _Edges:
        """Compute the weights and the maps to the bond frame."""

        config = self.config
        atoms, width = neighbors.shape
        u = mx.clip((config.cutoff - length) / config.cutoff, 0.0, 1.0)
        fraction = 1.0 - u
        series = mx.full(u.shape, _ENVELOPE_SERIES[-1], dtype=self.dtype)
        for coefficient in reversed(_ENVELOPE_SERIES[:-1]):
            series = coefficient + fraction * series
        squared = u * u
        envelope = mx.where(mask, (squared * squared * series).reshape(atoms, width), 0.0)

        mass = self._arrays["descriptor.envelope_mass"][0]
        count = mx.sum(envelope * envelope, axis=1) + config.density_floor * mass

        direction = vectors / length
        size = (config.max_degree + 1) ** 2
        monomials = self._monomials(direction)
        harmonics = _project(monomials, self._harmonic_table)
        gradients = _project(monomials, self._gradient_table).reshape(-1, 3, size)
        normal = matmul_fp32(_tangent_frame(direction), gradients)
        return _Edges(
            neighbors=neighbors.reshape(-1),
            envelope=envelope,
            harmonics=harmonics,
            rotations={
                degree: self._rotation(harmonics, normal, degree) for degree in self._degree_of
            },
            inverse_root_count=(1.0 / mx.sqrt(count))[:, None, None],
        )

    def _monomials(self, direction: mx.array) -> mx.array:
        powers = [mx.ones_like(direction), direction]
        for _ in range(self.config.max_degree - 1):
            powers.append(powers[-1] * direction)
        table = mx.stack(powers, axis=-1)
        x, y, z = (table[:, axis][:, self._exponents[:, axis]] for axis in range(3))
        return x * y * z

    def _rotation(self, harmonics: mx.array, normal: mx.array, degree: int) -> mx.array:
        """Assemble the rows of order 0, then of both normal directions."""

        size = (degree + 1) ** 2
        order_zero = mx.stack(
            [self._only(harmonics[:, :size], row) for row in range(degree + 1)], axis=1
        )
        scale = [math.sqrt(2.0 / (row * (row + 1))) for row in range(1, degree + 1)]
        order_one = [
            self._only(normal[:, axis, :size], row) * scale[row - 1]
            for axis in range(2)
            for row in range(1, degree + 1)
        ]
        return mx.concatenate([order_zero, mx.stack(order_one, axis=1)], axis=1)

    @staticmethod
    def _only(values: mx.array, degree: int) -> mx.array:
        """Set all packed coefficients of other degrees to zero."""

        start, stop = degree * degree, (degree + 1) ** 2
        return mx.pad(values[:, start:stop], [(0, 0), (start, values.shape[1] - stop)])

    def _modulated_elements(
        self,
        species: mx.array,
        element: mx.array,
        edges: _Edges,
        basis: mx.array,
        vectors: mx.array,
        length: mx.array,
    ) -> mx.array:
        """Scale and shift the element features by invariants of the neighbor density."""

        arrays, name = self._arrays, "descriptor.env_seed_embedding"
        atoms, width = edges.envelope.shape
        weight = edges.envelope.reshape(-1, 1) / length
        coordinates = mx.concatenate([weight, weight * (vectors / length)], axis=-1)

        hidden = _silu(_project(basis, arrays[f"{name}.rbf_proj_layer1.w"]))
        hidden = _project(hidden, arrays[f"{name}.rbf_proj_layer2.w"])
        kinds = arrays[f"{name}.env_type_embed.adam_type_embedding"][species]
        center = mx.broadcast_to(kinds[:, None], (atoms, width, kinds.shape[-1]))
        inputs = [hidden, kinds[edges.neighbors], center.reshape(-1, kinds.shape[-1])]
        hidden = _silu(_project(mx.concatenate(inputs, axis=-1), arrays[f"{name}.g_layer1.w"]))
        hidden = _project(hidden, arrays[f"{name}.g_layer2.w"])

        embedded = hidden.shape[-1]
        density = matmul_fp32(
            coordinates.reshape(atoms, width, 4).swapaxes(1, 2),
            hidden.reshape(atoms, width, embedded),
        )
        density = density * edges.inverse_root_count
        output = arrays[f"{name}.output_proj.w"]
        axes = output.shape[0] // embedded
        invariants = matmul_fp32(density.swapaxes(1, 2), density[:, :, :axes])
        logits = _project(invariants.reshape(atoms, -1), output)
        scale, shift = mx.split(mx.tanh(logits), 2, axis=-1)
        scale = scale * mx.exp(arrays["descriptor.film_scale_strength_log"])
        shift = shift * mx.exp(arrays["descriptor.film_shift_strength_log"])
        return element * (1.0 + scale) + shift

    def _initial_tensors(self, edges: _Edges, radial: mx.array, atoms: int, width: int) -> mx.array:
        """Sum the harmonics of all neighbors, weighted by the radial features."""

        parts = []
        for degree in range(1, self.config.max_degree + 1):
            harmonics = edges.harmonics[:, degree * degree : (degree + 1) ** 2]
            parts.append(
                matmul_fp32(
                    harmonics.reshape(atoms, width, -1).swapaxes(1, 2),
                    radial[:, degree].reshape(atoms, width, -1),
                )
            )
        return mx.concatenate(parts, axis=1) * edges.inverse_root_count

    def _convolution(
        self, block_name: str, block: int, x: mx.array, edges: _Edges, radial: mx.array
    ) -> mx.array:
        """Return the update of each atom from its neighbors."""

        arrays, name = self._arrays, f"{block_name}.so2_conv"
        degree = self.config.degrees[block]
        width = self.config.focus_channels
        atoms, slots = edges.envelope.shape
        normed = self._equivariant_norm(f"{block_name}.pre_so2_norm", x, degree)
        source = _degree_linear(normed, arrays[f"{name}.pre_focus_mix.weight"])

        # Orders 0 and ±1 in the bond frame, (E, L + 1, F) and (E, 2, L, F).
        local = matmul_fp32(edges.rotations[degree], source[edges.neighbors])
        zonal = local[:, : degree + 1]
        planar = local[:, degree + 1 :].reshape(-1, 2, degree, width)
        radial = _project(radial[:, : degree + 1], arrays[f"{name}.radial_hidden_proj.weight"])
        zonal, planar = self._mix_degrees(f"{name}.radial_degree_mixer", radial, zonal, planar)

        for layer in range(self.config.mixing_layers[block]):
            linear = f"{name}.so2_linears.{layer}"
            mixed_zonal = _project(
                zonal.reshape(-1, (degree + 1) * width), arrays[f"{linear}.weight_m0"]
            ).reshape(zonal.shape)
            mixed_planar = _project(
                planar.reshape(-1, 2, degree * width), arrays[f"{linear}.weight_m.0"]
            ).reshape(planar.shape)
            if layer < self.config.mixing_layers[block] - 1:
                scalar = mixed_zonal[:, 0]
                gate = arrays[f"{name}.non_linearities.{layer}.gate_linear.weight"]
                gates = mx.sigmoid(_project(scalar, gate)).reshape(-1, degree, width)
                mixed_zonal = mx.concatenate(
                    [_silu(scalar)[:, None], mixed_zonal[:, 1:] * gates], axis=1
                )
                mixed_planar = mixed_planar * gates[:, None]
            zonal, planar = zonal + mixed_zonal, planar + mixed_planar

        local = mx.concatenate([zonal, planar.reshape(-1, 2 * degree, width)], axis=1)
        message = matmul_fp32(edges.rotations[degree].swapaxes(1, 2), local)
        weights = self._attention(name, source[:, 0], edges, radial[:, 0])
        size = (degree + 1) ** 2
        update = matmul_fp32(weights[:, None], message.reshape(atoms, slots, size * width))
        update = update.reshape(atoms, size, width) * self._rescale[degree][:, None]

        scale = arrays[f"{name}.attn_output_gate_norm.adam_scale"]
        gate = _project(
            self._scalar_norm(source[:, 0], scale), arrays[f"{name}.adamw_attn_gate_w"][:, 0]
        )
        update = update * mx.sigmoid(gate)[:, None]
        return _degree_linear(update, arrays[f"{name}.post_focus_mix.weight"])

    def _mix_degrees(
        self, name: str, radial: mx.array, zonal: mx.array, planar: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Couple the degrees of each channel with matrices that depend on the distance."""

        basis = self._arrays[f"{name}.channel_basis"]
        rank, width = basis.shape
        degree = planar.shape[2]
        count = (degree + 1) ** 2
        compact = _project(
            radial.reshape(-1, (degree + 1) * width), self._arrays[f"{name}.weight"]
        ).reshape(-1, count + degree * degree, rank)

        def mix(kernel: mx.array, values: mx.array, size: int) -> mx.array:
            # The kernel axes are input degree, output degree and rank.
            kernel = kernel.reshape(-1, size, size, rank).transpose(0, 2, 3, 1)
            mixed = matmul_fp32(kernel.reshape(-1, size * rank, size), values)
            mixed = mixed.reshape(-1, size, rank, values.shape[-1] // width, width)
            return mx.sum(mixed * basis[:, None], axis=2)

        zonal = mix(compact[:, :count], zonal, degree + 1)[:, :, 0]
        pairs = planar.swapaxes(1, 2).reshape(-1, degree, 2 * width)
        planar = mix(compact[:, count:], pairs, degree).swapaxes(1, 2)
        return zonal, planar

    def _attention(self, name: str, scalars: mx.array, edges: _Edges, radial: mx.array) -> mx.array:
        """Return the weight of each neighbor, shape ``(A, M)``.

        The softmax also holds a constant null entry, so the weights of an atom sum to less
        than one and fade smoothly when a neighbor leaves the cutoff.
        """

        arrays = self._arrays
        atoms, slots = edges.envelope.shape
        normed = self._scalar_norm(scalars, arrays[f"{name}.attn_qk_norm.adam_scale"])
        query = _project(normed, arrays[f"{name}.attn_q_proj.weight"])
        key = _project(normed, arrays[f"{name}.attn_k_proj.weight"])
        key = key[edges.neighbors].reshape(atoms, slots, -1)
        logits = matmul_fp32(key, query[:, :, None])[..., 0] * query.shape[-1] ** -0.5
        bias = _project(radial, arrays[f"{name}.adamw_attn_logit_w"][:, 0])
        logits = logits + bias.reshape(atoms, slots)

        active = edges.envelope > 0
        safe = mx.where(active, edges.envelope, 1.0)
        logits = mx.where(active, logits + 2.0 * mx.log(safe), -mx.inf)
        null_mass = mx.logaddexp(arrays[f"{name}.adamw_attn_z_bias_raw"][0], self._constant(0.0))
        null = mx.broadcast_to(mx.log(null_mass + _NULL_MASS_EPSILON), (atoms, 1))
        return mx.softmax(mx.concatenate([null, logits], axis=1), axis=1)[:, 1:]

    def _scalar_norm(self, x: mx.array, scale: mx.array) -> mx.array:
        mean_square = mx.mean(x * x, axis=-1, keepdims=True)
        return x / mx.sqrt(mean_square + _SCALAR_NORM_EPSILON) * scale[0]

    def _equivariant_norm(self, name: str, x: mx.array, degree: int) -> mx.array:
        """Center the scalars and divide all rows by one length for each atom."""

        x = mx.concatenate([x[:, :1] - mx.mean(x[:, :1], axis=-1, keepdims=True), x[:, 1:]], axis=1)
        mean_square = mx.sum(mx.sum(x * x, axis=-1) * self._balance[degree], axis=1)
        scale = self._arrays[f"{name}.adam_scale"][self._degree_of[degree], 0]
        x = x / mx.sqrt(mean_square + _EQUIVARIANT_NORM_EPSILON)[:, None, None] * scale
        bias = self._arrays[f"{name}.bias"]
        return mx.concatenate([x[:, :1] + bias, x[:, 1:]], axis=1)

    def _grid_feed_forward(self, name: str, x: mx.array) -> mx.array:
        """Multiply two linear maps of the features at points of a sphere."""

        arrays, act = self._arrays, f"{name}.act"
        hidden = _degree_linear(x, arrays[f"{name}.so3_linear_1.weight"])
        pair = hidden[:, 0]
        left, right = mx.split(hidden, 2, axis=-1)
        left = _project(left, arrays[f"{act}.grid_op.left_proj.weight"])
        right = _project(right, arrays[f"{act}.grid_op.right_proj.weight"])
        to_grid = arrays[_grid_name(name)]
        field = linear_fp32(left.swapaxes(1, 2), to_grid)
        field = field * linear_fp32(right.swapaxes(1, 2), to_grid)
        from_grid = arrays[f"{act}.projector.from_grid_mat"]
        product = linear_fp32(field, from_grid).swapaxes(1, 2)
        product = _project(product, arrays[f"{act}.grid_op.out_proj.weight"])
        gate, scalar = self._scalar_path(act, pair)
        product = product * gate[:, None]
        product = mx.concatenate([product[:, :1] + scalar[:, None], product[:, 1:]], axis=1)
        return _degree_linear(product, arrays[f"{name}.so3_linear_2.weight"])

    def _scalar_feed_forward(self, name: str, x: mx.array) -> mx.array:
        """Fold all degrees into scalars through an inner product for each channel."""

        arrays, act = self._arrays, f"{name}.act"
        hidden = _degree_linear(x, arrays[f"{name}.so3_linear_1.weight"])
        left = _project(hidden, arrays[f"{act}.grid_op.left_proj.weight"])
        right = _project(hidden, arrays[f"{act}.grid_op.right_proj.weight"])
        degree = self._degree_of[self.config.max_degree]
        weight = 1.0 / (2.0 * degree.astype(self.dtype) + 1.0)
        product = mx.sum(left * right * weight[:, None], axis=1)
        product = _project(product, arrays[f"{act}.grid_op.out_proj.weight"])
        gate, scalar = self._scalar_path(act, hidden[:, 0])
        return _project(product * gate + scalar, arrays[f"{name}.so3_linear_2.weight"][0])

    def _scalar_path(self, act: str, pair: mx.array) -> tuple[mx.array, mx.array]:
        gate = mx.sigmoid(_project(pair, self._arrays[f"{act}.scalar_gate.weight"]))
        first, second = mx.split(pair, 2, axis=-1)
        return gate, _silu(first) * second

    def _readout(self, descriptor: mx.array, task: str) -> mx.array:
        """Turn the scalar features into one energy for each atom."""

        if task not in self.config.tasks:
            raise ValueError(f"task must be one of {self.config.tasks}, got {task!r}")
        arrays, name = self._arrays, "fitting_net.nets.networks.0"
        code = arrays["fitting_net.case_embd"][self.config.tasks.index(task)]
        code = mx.broadcast_to(code, (descriptor.shape[0], code.shape[0]))
        inputs = mx.concatenate([descriptor, code], axis=-1)
        hidden = _project(inputs, arrays[f"{name}.hidden_layers.0.w"])
        value, gate = mx.split(hidden + arrays[f"{name}.hidden_layers.0.b"], 2, axis=-1)
        return _project(value * _silu(gate), arrays[f"{name}.output_layer.w"])[:, 0]


def _grid_name(feed_forward: str) -> str:
    return f"{feed_forward}.act.projector.to_grid_mat"


@mx.custom_function
def _from_host(value: mx.array, *sources: mx.array) -> mx.array:
    """Return ``value`` and record that it depends on ``sources``."""

    del sources
    return value


def _refuse_gradient(*_: object) -> None:
    # The graph is built on the host, so MLX would silently return a zero gradient here.
    raise RuntimeError(
        "DPA4ForceTerm cannot be differentiated by MLX, use energy_forces_virial instead"
    )


_from_host.vjp(_refuse_gradient)
_from_host.jvp(_refuse_gradient)


class DPA4ForceTerm:
    """Energy, forces and virial of a DPA-4.5 network for one system.

    Positions are in Angstrom, energies in kJ/mol, and forces in kJ/mol/Angstrom. The term
    builds its own neighbor graph with all periodic images, so molecules, small cells and
    skewed cells all work.

    `energy_forces` leaves out the constant energy of each element, because it would cost
    precision in FP32. `per_atom_energies` includes it. Forces, virial and energy differences
    between structures of one composition do not depend on it.

    Do not subtract tabulated atom energies to get an atomization or cohesive energy. The
    official code refers each atom to its singlet state, and this module reproduces that. The
    result has an error of up to a few eV for each atom. Evaluate the free atoms with this
    class and their ground-state multiplicity instead. Forces are not affected.

    Dynamics with this term has not been validated yet. The term cannot run inside
    ``mx.compile``, and MLX cannot differentiate through it.

    Attributes:
        model: The network.
        atomic_numbers: Atomic numbers in atom order.
        task: Training task that selects the level of theory.
        charge: Total charge of the system.
        spin_multiplicity: Spin multiplicity of the system.
        name: Energy component label for diagnostics.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    supports_compile = False
    length_unit = "angstrom"

    def __init__(
        self,
        weights: DPA4Weights,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        *,
        task: str,
        charge: int = 0,
        spin_multiplicity: int = 1,
        pbc: Sequence[bool] | None = None,
        skin: float = 0.5,
        dtype: mx.Dtype = mx.float32,
        name: str = "dpa4",
    ) -> None:
        """Bind the network to the elements and the electronic state of one system.

        Args:
            weights: Parameters from `load_dpa4_package` or `load_dpa4_checkpoint`.
            atomic_numbers: Atomic numbers in atom order.
            task: One of ``weights.config.tasks``, for example ``"OMol25"`` for molecules or
                ``"Omat24"`` for inorganic crystals. Energies of different tasks are not
                comparable.
            charge: Total charge from -100 to 99.
            spin_multiplicity: Spin multiplicity from 1 to 99.
            pbc: Periodicity of each axis. The default is periodic along all axes when a cell
                is given.
            skin: Extra radius of the neighbor graph. A larger value gives fewer rebuilds.
            dtype: Floating-point type of the network. FP64 needs the CPU device.
            name: Energy component label for diagnostics.

        Raises:
            ValueError: If the task has no reference energy for an element, or if an option
                is invalid.
        """

        numbers = np.array(atomic_numbers)
        if numbers.ndim != 1 or not numbers.size or not np.issubdtype(numbers.dtype, np.integer):
            raise ValueError("atomic_numbers must be a nonempty vector of integers")
        if np.any((numbers < 1) | (numbers > _ELEMENT_COUNT)):
            raise ValueError(f"atomic numbers must be between 1 and {_ELEMENT_COUNT}")
        config = weights.config
        if task not in config.tasks:
            raise ValueError(f"task must be one of {config.tasks}, got {task!r}")
        for label, value, low, high in (
            ("charge", charge, -_CHARGE_OFFSET, _CHARGE_ROWS - _CHARGE_OFFSET - 1),
            ("spin_multiplicity", spin_multiplicity, 1, _MULTIPLICITY_ROWS - 1),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{label} must be an integer from {low} to {high}")
        row = config.tasks.index(task)
        reference = weights.element_energies[row]
        unknown = sorted({int(z) for z in numbers if reference[z - 1] == 0.0})
        if unknown:
            raise ValueError(f"task {task} has no reference energy for atomic numbers {unknown}")

        self.model = DPA4Model(weights, dtype=dtype)
        self.atomic_numbers = numbers
        self.task, self.charge, self.spin_multiplicity = task, charge, spin_multiplicity
        self.name = name
        self._graphs = CandidateGraphManager(config.cutoff, skin=skin, pbc=pbc)
        self._capacity = 0
        self._species = mx.array(numbers - 1, dtype=mx.int32)
        self._element_energies = reference[numbers - 1]
        self._isolated: mx.array | None = None
        if weights.isolated_atom_tasks[row]:
            kinds, inverse = np.unique(numbers - 1, return_inverse=True)
            outputs = self.model.isolated_outputs(mx.array(kinds, dtype=mx.int32), task=task)
            self._isolated = outputs[mx.array(inverse, dtype=mx.int32)]
            mx.eval(self._isolated)

    def energy_forces(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the interaction energy and the forces.

        Args:
            positions: Positions of all atoms, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.
            pairs: Unused. The term builds its own graph.

        Returns:
            Scalar energy without the element energies, and forces of shape ``(N, 3)``.
        """

        energy, forces, _ = self.energy_forces_virial(positions, cell, pairs)
        return energy, forces

    def energy_forces_virial(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return the interaction energy, the forces, and the virial.

        The virial is the negative energy derivative for a strain of the cell and all
        positions. The stress is ``-(W + W^T) / 2`` divided by the volume.

        Args:
            positions: Positions of all atoms, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.
            pairs: Unused. The term builds its own graph.

        Returns:
            Scalar energy and forces as in `energy_forces`, and the virial in kJ/mol with
            shape ``(3, 3)``.
        """

        del pairs
        graph, vectors, energies, gradient = self._evaluate(positions, cell, derivative=True)
        forces, strain = edge_derivatives(graph, vectors, gradient)
        scale = mx.array(EV_TO_KJ_MOL_CODATA, dtype=self.model.dtype)
        energy = _sum_scaled_compensated(energies, self.model.dtype)
        matrix = cell.matrix if isinstance(cell, Cell) else cell
        sources = [source for source in (positions, matrix) if isinstance(source, mx.array)]
        results = (energy, forces * scale, strain * (-scale))
        return tuple(_from_host(result, *sources) for result in results)

    def per_atom_energies(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None = None
    ) -> np.ndarray:
        """Return the complete energy of each atom in FP64.

        Args:
            positions: Positions of all atoms, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.

        Returns:
            Energies in kJ/mol including the element energies, shape ``(N,)``. Their sum is the
            total energy that the upstream code reports. MLX treats the values as constants.
        """

        _, _, energies, _ = self._evaluate(positions, cell, derivative=False)
        outputs = np.asarray(energies, dtype=np.float64)
        return (outputs + self._element_energies) * EV_TO_KJ_MOL_CODATA

    def _evaluate(
        self,
        positions: np.ndarray | mx.array,
        cell: Cell | np.ndarray | None,
        *,
        derivative: bool,
    ) -> tuple[CandidateGraph, mx.array, mx.array, mx.array | None]:
        """Return the graph, edge vectors, energies in eV, and gradient on edge vectors."""

        if np.shape(positions) != (self._species.shape[0], 3):
            raise ValueError(f"positions must have shape ({self._species.shape[0]}, 3)")
        graph, vectors = self._graphs.update_and_edge_vectors(
            positions, cell, dtype=self.model.dtype
        )
        inside = (mx.sum(vectors * vectors, axis=-1) < self.model.config.cutoff**2) & graph.mask
        # Every edge within the cutoff must fit, so the width follows the largest count.
        counts = np.asarray(mx.sum(inside, axis=1))
        self._capacity = edge_capacity(counts, limit=MAX_KEPT_EDGES, minimum=self._capacity)

        def energy(edge_vectors: mx.array) -> tuple[mx.array, mx.array]:
            outputs = self.model.atom_energies(
                self._species,
                graph,
                edge_vectors,
                self._capacity,
                task=self.task,
                charge=self.charge,
                spin_multiplicity=self.spin_multiplicity,
            )
            if self._isolated is not None:
                outputs = outputs - self._isolated
            return mx.sum(outputs), outputs

        if derivative:
            (_, energies), gradient = mx.value_and_grad(energy)(vectors)
            mx.eval(energies, gradient)
        else:
            (_, energies), gradient = energy(vectors), None
            mx.eval(energies)
        return graph, vectors, energies, gradient


__all__ = ["DPA4Config", "DPA4ForceTerm", "DPA4Model", "harmonic_tables"]
