"""MACE interatomic potential for MLX, for training from scratch and for molecular dynamics.

MACE is an equivariant message-passing network. Each layer projects the features of the
neighbors of an atom on radial functions and spherical harmonics, which gives densities ``A``.
Products of up to three densities describe two-, three- and four-body terms, so few layers are
enough. The energy of an atom is a sum of readouts of its features.

`MACEConfig` holds all settings, `MACEModel` the network with its parameters, and
`MACEForceTerm` connects a model to the MD code. The features that atoms pass on between layers
have degrees up to ``L``: scalars for ``L = 0``, also vectors for ``L = 1``, and also tensors of
degree 2 for ``L = 2``. ``L`` is separate from ``l_max``, the largest degree of the harmonics. The
interaction that turns neighbors into densities is linear in the features, or nonlinear with a
gate and with small networks that see the elements of both atoms.

Two choices make the evaluation cheaper without changing the function that the network
represents. A linear interaction has radial functions of the distance alone, so each pair of atoms
is evaluated once. The products of densities use one symmetric basis function for each independent
product.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Any, Literal, NamedTuple

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import AtomicGeneration
from mlx_atomistic._edge_force_term import EdgeForceTerm
from mlx_atomistic._harmonics import (
    couples,
    coupling,
    degree_slice,
    harmonic_tables,
    projection,
)
from mlx_atomistic._metal_precision import linear_fp32, matmul_fp32
from mlx_atomistic._sparse_contraction import (
    ChannelProduct,
    PairContraction,
    selected_route,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip_graph import (
    CandidateGraph,
    CandidateGraphManager,
    PairList,
    pad_count,
    pair_table,
    stack_pairs,
)
from mlx_atomistic.mlip_weights import (
    MLIP_ARTIFACT_KIND,
    MLIP_PACKAGE_SCHEMA_VERSION,
    load_mlip_safetensors_package,
)
from mlx_atomistic.tensornet2 import EV_TO_KJ_MOL_CODATA

# Names the equations that give saved settings and parameters their meaning. `MACEModel` lists what
# it fixes. A change that gives the same file another energy needs a new version.
MACE_CONVENTION = "mlx-atomistic.mace.v1"
# The same equations with messages of higher degree. A model with scalar messages keeps the first
# version, so older versions of this package can read it.
MACE_MESSAGE_CONVENTION = "mlx-atomistic.mace.v2"
# The same equations with the settings in ``_GENERAL_SETTINGS``.
MACE_GENERAL_CONVENTION = "mlx-atomistic.mace.v3"

# Scales SiLU so that its mean square is one for a standard normal input.
_SILU_SCALE = 1.6765324703310907
# The same for the sigmoid that gates features of higher degree in nonlinear interactions.
_GATE_SCALE = 1.8462285453386054
# Hidden width of the network for the density of neighbors, and the constant that keeps the layer
# norm finite. Published nonlinear models have these values.
_NEIGHBOR_DENSITY_WIDTH, _NORM_EPSILON = 64, 1e-5
# Constants of the Agnesi transform in the published MACE models, https://doi.org/10.1063/5.0158783
_AGNESI_A, _AGNESI_P, _AGNESI_Q = 1.0805, 4.5791, 0.9183
# Ziegler-Biersack-Littmark repulsion in eV and Angstrom, with the rounded constants of published
# MACE models: exponent of the atomic number, screening length, Coulomb constant, and the
# coefficients and rates of the screening function.
_ZBL_POWER, _ZBL_LENGTH, _ZBL_COULOMB = 0.3, 0.4543 * 0.529, 14.3996
_ZBL_SCREENING = ((0.1818, 3.2), (0.5099, 0.9423), (0.2802, 0.4028), (0.02817, 0.2016))
# Number of times that the arrays of one forward pass are alive at the peak, without and with the
# gradient of a loss on forces. These bounds cover measured peaks for 1 to 1000 atoms, 4 to 512
# channels, up to 89 elements and every message degree. The plain route also copies the radial
# functions to every directed edge.
_LIVE_COPIES = {"kernel": (2, 6), "plain": (8, 16)}
# Small arrays occupy whole pages of memory, which only shows in the smallest evaluations.
_PAGE_BYTES = 1_000_000
# Entries that identify an original file, with their types.
_SOURCE_ENTRIES = {"sha256": str, "byte_size": int, "head": str, "convention": str}
# Values of one more entry, ``readout_heads``. Only a file has it whose energy depends on it.
_READOUT_HEADS = ("separate", "mixed")


@dataclass(frozen=True)
class MACEConfig:
    """Settings of one MACE model.

    Energies are in eV and lengths in Angstrom.

    Attributes:
        elements: Supported atomic numbers in increasing order.
        cutoff: Largest neighbor distance.
        channels: Number of feature channels. Multiples of four run faster on Metal.
        l_max: Largest degree of the harmonics, from 1 to 3.
        correlation: Largest number of densities in one product, from 1 to 3.
        layers: Number of message-passing layers, from 1 to 3.
        bessel_functions: Number of Bessel functions of the distance.
        cutoff_power: Power of the polynomial cutoff. Higher values keep it close to 1 for
            longer.
        radial_widths: Hidden widths of the network that turns the Bessel functions into radial
            functions.
        readout_width: Hidden width of the readout in the last layer.
        mean_neighbors: Mean number of neighbors in the training data. It divides the densities.
        reference_energies: Energy of an isolated atom of each element, in the order of
            ``elements``.
        scale: Factor of the network output.
        shift: Constant that is added to the scaled output of each atom.
        first_residual: Add the old features to the message in the first layer, as in the later
            layers. Without it, the channel mixing of the first densities depends on the element
            of the atom instead.
        agnesi_radii: Covalent radius of each element, in the order of ``elements``. With them,
            the Bessel functions take the Agnesi transform of the distance. An empty tuple keeps
            the plain distance.
        message_degree: Largest degree ``L`` of the features that atoms pass on between layers,
            from 0 to 2 and at most ``l_max``. 0 passes scalars, 1 adds vectors, and 2 adds
            tensors of degree 2. Features of the last layer are scalars, so a model with one
            layer does not depend on it.
        nonlinear: Use nonlinear interactions in all layers. Small networks then see the
            elements of both atoms of a pair, the densities pass through a gate, and a trained
            number divides them. It starts at the root of ``mean_neighbors``, which has no other
            use in these models.
        edge_channels: Number of channels of the features that travel to the neighbors, one value
            for each layer. Fewer channels than ``channels`` save time and memory, because this
            work is done for every pair. An empty tuple keeps all channels.
        shared_product: Use one weight of each product of densities for all elements.
        readout: Network that turns the features of the last layer into energies. ``"mlp"`` has
            one hidden layer, ``"deep"`` has two hidden layers and biases, and ``"linear"`` has
            none.
        repulsion_radii: Covalent radius of each element, in the order of ``elements``. With
            them, the energy has the Ziegler-Biersack-Littmark repulsion of two nuclei, which
            ends at the sum of their radii. That sum should not exceed ``cutoff``. An empty tuple
            leaves the repulsion out.
        repulsion_scale: Factor of the repulsion. ``scale`` does not apply to it.
    """

    elements: tuple[int, ...]
    cutoff: float
    channels: int = 128
    l_max: int = 3
    correlation: int = 3
    layers: int = 2
    bessel_functions: int = 8
    cutoff_power: int = 5
    radial_widths: tuple[int, ...] = (64, 64, 64)
    readout_width: int = 16
    mean_neighbors: float = 1.0
    reference_energies: tuple[float, ...] = ()
    scale: float = 1.0
    shift: float = 0.0
    first_residual: bool = True
    agnesi_radii: tuple[float, ...] = ()
    message_degree: int = 0
    nonlinear: bool = False
    edge_channels: tuple[int, ...] = ()
    shared_product: bool = False
    readout: str = "mlp"
    repulsion_radii: tuple[float, ...] = ()
    repulsion_scale: float = 1.0

    def __post_init__(self) -> None:
        """Check all settings and fill in zero reference energies."""

        elements = tuple(self.elements)
        if (
            not elements
            or any(type(z) is not int for z in elements)
            or list(elements) != sorted(set(elements))
            or elements[0] < 1
            or elements[-1] > 118
        ):
            raise ValueError("elements must be increasing atomic numbers in [1, 118]")
        for name, low, high in (
            ("channels", 1, None),
            ("l_max", 1, 3),
            ("correlation", 1, 3),
            ("layers", 1, 3),
            ("bessel_functions", 1, None),
            # Forces need a continuous slope at zero distance only for powers above one.
            ("cutoff_power", 2, None),
            ("readout_width", 1, None),
            ("message_degree", 0, 2),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < low or (high is not None and value > high):
                limit = f"from {low} to {high}" if high else f"of at least {low}"
                raise ValueError(f"{name} must be an integer {limit}, got {value!r}")
        if self.message_degree > self.l_max:
            raise ValueError("message_degree must not exceed l_max")
        widths = tuple(self.radial_widths)
        if not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("radial_widths must hold at least one positive integer")
        energies = tuple(float(e) for e in self.reference_energies) or (0.0,) * len(elements)
        if len(energies) != len(elements):
            raise ValueError("reference_energies must have one value for each element")
        for name in ("first_residual", "nonlinear", "shared_product"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be True or False")
        if self.nonlinear and not self.first_residual:
            raise ValueError("nonlinear interactions must have first_residual")
        edges = tuple(self.edge_channels)
        if edges and (
            len(edges) != self.layers or any(type(count) is not int or count < 1 for count in edges)
        ):
            raise ValueError("edge_channels must have one positive integer for each layer")
        if self.readout not in ("mlp", "deep", "linear"):
            raise ValueError("readout must be 'mlp', 'deep' or 'linear'")
        radii = {}
        for name in ("agnesi_radii", "repulsion_radii"):
            given = radii[name] = tuple(float(radius) for radius in getattr(self, name))
            if given and (len(given) != len(elements) or not all(0 < r < math.inf for r in given)):
                raise ValueError(f"{name} must have one positive value for each element")
        numbers = {
            name: float(getattr(self, name))
            for name in ("cutoff", "mean_neighbors", "scale", "shift", "repulsion_scale")
        }
        if not all(map(math.isfinite, (*numbers.values(), *energies))):
            raise ValueError(f"{', '.join(numbers)} and energies must be finite")
        for name in ("cutoff", "mean_neighbors", "scale", "repulsion_scale"):
            if numbers[name] <= 0:
                raise ValueError(f"{name} must be positive")
        for name, value in {
            **numbers,
            "elements": elements,
            "radial_widths": widths,
            "reference_energies": energies,
            "edge_channels": edges,
            **radii,
        }.items():
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as JSON-compatible values.

        Settings that are newer than the convention of the model are left out. Older versions of
        this package can therefore read each model whose convention they know.
        """

        values = asdict(self)
        convention = _convention(self)
        if convention != MACE_GENERAL_CONVENTION:
            for name in _GENERAL_SETTINGS:
                del values[name]
        if convention == MACE_CONVENTION:
            del values["message_degree"]
        return {key: list(v) if isinstance(v, tuple) else v for key, v in values.items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> MACEConfig:
        """Rebuild settings from `to_dict`.

        Args:
            values: Mapping with exactly the names that `to_dict` gives for these settings.

        Returns:
            The checked settings.

        Raises:
            ValueError: If a name is missing or unknown, or a value is invalid.
        """

        names = {field.name for field in fields(cls)}
        optional = {"message_degree", *_GENERAL_SETTINGS}
        if isinstance(values, Mapping) and names - optional <= set(values) <= names:
            result = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})
            names = set(result.to_dict())
            if set(values) == names:
                return result
        raise ValueError(f"settings must have exactly the names {sorted(names)}")


# Settings that need the third convention unless all of them have their default values.
_GENERAL_SETTINGS = (
    "nonlinear",
    "edge_channels",
    "shared_product",
    "readout",
    "repulsion_radii",
    "repulsion_scale",
)


def _convention(config: MACEConfig) -> str:
    """Return the version of the equations that these settings need."""

    defaults = {field.name: field.default for field in fields(config)}
    if any(getattr(config, name) != defaults[name] for name in _GENERAL_SETTINGS):
        return MACE_GENERAL_CONVENTION
    return MACE_MESSAGE_CONVENTION if config.message_degree else MACE_CONVENTION


# Products of three densities for the output degrees 1 and 2, as the degrees
# ``(first, second, partial, third)``. The first two densities couple to a partial result, and that
# couples with the third density. The published form also passes through partial degrees above 2 and
# through partial results of the other parity. Its products are linear combinations of the ones
# here, which `tests/test_mace.py` proves. Low partial degrees are cheap, and most of them are
# products of two densities that a layer needs anyway.
_TRIPLES = {
    1: (
        (0, 1, 1, 0),
        (1, 2, 1, 0),
        (2, 3, 1, 0),
        (1, 1, 0, 1),
        (1, 1, 2, 3),
        (2, 2, 0, 1),
        (2, 2, 2, 1),
        (3, 3, 0, 1),
        (3, 3, 2, 1),
        (2, 3, 1, 2),
        (2, 2, 2, 3),
        (3, 3, 2, 3),
    ),
    2: (
        (0, 2, 2, 0),
        (1, 1, 2, 0),
        (1, 3, 2, 0),
        (2, 2, 2, 0),
        (3, 3, 2, 0),
        (1, 1, 0, 2),
        (1, 1, 2, 2),
        (2, 3, 1, 1),
        (1, 2, 1, 3),
        (1, 3, 2, 2),
        (2, 2, 0, 2),
        (3, 3, 0, 2),
        (2, 3, 1, 3),
        (3, 3, 2, 2),
    ),
}


def _triples(l_max: int, output: int) -> list[tuple[int, int, int, int]]:
    """List the products of three densities for one output degree, as in ``_TRIPLES``."""

    if output:
        return [path for path in _TRIPLES[output] if max(path) <= l_max]
    # An invariant couples the two higher degrees to the lowest one, because that needs the
    # fewest partial results.
    return [
        (second, third, first, first)
        for first, second, third in combinations_with_replacement(range(l_max + 1), 3)
        if couples(first, second, third)
    ]


class _Products:
    """Independent products of one to three densities for each output degree.

    The order is by output degree, then by the number of densities, then as in `_triples`. The
    products of two densities are in lexicographic order of their degrees.
    """

    def __init__(self, l_max: int, correlation: int, degree: int = 0) -> None:
        """Prepare the tables.

        Args:
            l_max: Largest degree of the densities.
            correlation: Largest number of densities in one product.
            degree: Largest output degree.
        """

        outputs, size = range(degree + 1), (l_max + 1) ** 2
        pairs = [
            (first, second, output)
            for output in outputs
            for first, second in combinations_with_replacement(range(l_max + 1), 2)
            if correlation > 1 and couples(output, first, second)
        ]
        triples = [
            (output, *path)
            for output in outputs
            for path in _triples(l_max, output)
            if correlation > 2
        ]
        # The products of two densities come first and double as partial results.
        partials = dict.fromkeys([*pairs, *(path[1:4] for path in triples)], 0)
        # Layers with scalar output keep the numbers of the first convention to the last bit.
        # Their partial results have a tensor of unit norm, and not each component of them.
        couple = projection if degree else coupling
        table, row = [], 0
        for first, second, partial in partials:
            partials[first, second, partial] = row
            tensor = couple(partial, first, second)
            for m, i, j in np.argwhere(tensor).tolist():
                table.append((first**2 + i, second**2 + j, row + m, tensor[m, i, j]))
            row += 2 * partial + 1
        self._second = ChannelProduct(table, (size, size, row))
        closing, row = [], 0
        for output, first, second, partial, third in triples:
            if output:
                tensor = projection(output, third, partial)
            else:
                norm = math.sqrt(2 * partial + 1) if degree else 1.0
                tensor = np.eye(2 * partial + 1)[None] / norm
            low = partials[first, second, partial]
            for m, i, j in np.argwhere(tensor).tolist():
                closing.append((third**2 + i, low + j, row + m, tensor[m, i, j]))
            row += 2 * output + 1
        self._third = ChannelProduct(closing, (size, self._second.sizes[2], row))

        self.correlation = correlation
        # Output degree and number of densities of each product, in order.
        kinds = []
        # Rows of each output degree among the products of two and of three densities.
        self._rows: list[tuple[slice, slice]] = []
        pair_row = triple_row = 0
        for output in outputs:
            pair_count = sum(pair[2] == output for pair in pairs)
            triple_count = sum(path[0] == output for path in triples)
            kinds += [(output, 1), *[(output, 2)] * pair_count, *[(output, 3)] * triple_count]
            pair_end = pair_row + (2 * output + 1) * pair_count
            triple_end = triple_row + (2 * output + 1) * triple_count
            self._rows.append((slice(pair_row, pair_end), slice(triple_row, triple_end)))
            pair_row, triple_row = pair_end, triple_end
        self.degrees, self.orders = np.array(kinds).T
        self.count = len(kinds)
        self.row_count = int(np.sum(2 * self.degrees + 1))

    def __call__(self, density: mx.array) -> mx.array:
        """Evaluate all products.

        Args:
            density: Densities, shape ``(A, (l_max + 1)^2, C)``.

        Returns:
            Array of shape ``(A, R, C)``. A product with output degree ``l`` takes ``2 l + 1``
            rows, one for each order.
        """

        parts = []
        if self.correlation > 1:
            second = self._second(density, density)
        if self.correlation > 2:
            third = self._third(density, second)
        for output, (pairs, triples) in enumerate(self._rows):
            parts.append(density[:, degree_slice(output)])
            if self.correlation > 1:
                parts.append(second[:, pairs])
            if self.correlation > 2:
                parts.append(third[:, triples])
        return mx.concatenate(parts, axis=1)

    def messages(self, density: mx.array, weights: mx.array) -> list[mx.array]:
        """Sum the products of each output degree with weights.

        Args:
            density: Densities, shape ``(A, (l_max + 1)^2, C)``.
            weights: Weight of each product for each atom, shape ``(A, K, C)``.

        Returns:
            One array of shape ``(A, 2 l + 1, C)`` for each output degree ``l``.
        """

        values = self(density)
        atoms, _, channels = values.shape
        result, row, first = [], 0, 0
        for output in range(len(self._rows)):
            orders, count = 2 * output + 1, int(np.sum(self.degrees == output))
            block = values[:, row : row + count * orders]
            block = block.reshape(atoms, count, orders, channels)
            chosen = weights[:, first : first + count, None]
            result.append(mx.sum(block * chosen, axis=1))
            row, first = row + count * orders, first + count
        return result


def _density_paths(l_max: int, degree: int) -> list[tuple[int, int, int]]:
    """List the couplings of features with harmonics.

    Args:
        l_max: Largest degree of the harmonics and the densities.
        degree: Largest degree of the features.

    Returns:
        Degrees of the density, the feature and the harmonic for each coupling, in lexicographic
        order. Their sum is even, because inversion must not change a density in another way
        than a harmonic of the same degree.
    """

    return [
        (output, feature, harmonic)
        for output in range(l_max + 1)
        for feature in range(degree + 1)
        for harmonic in range(l_max + 1)
        if couples(output, feature, harmonic)
    ]


def _neighbor_sum(l_max: int, degree: int, *, directed: bool = False) -> PairContraction:
    """Build the projection of neighbor features on harmonics.

    The rows of the result are sorted by the degree of the density, then by its order, then by the
    path. All inputs of one matrix of the channel mixing are then side by side.
    """

    paths = _density_paths(l_max, degree)
    table, row = [], 0
    for output in range(l_max + 1):
        own = [index for index, path in enumerate(paths) if path[0] == output]
        for position, index in enumerate(own):
            _, feature, harmonic = paths[index]
            tensor = projection(output, feature, harmonic)
            for m, i, y in np.argwhere(tensor).tolist():
                target = row + m * len(own) + position
                table.append((index, feature**2 + i, harmonic**2 + y, target, tensor[m, i, y]))
        row += (2 * output + 1) * len(own)
    sizes = (len(paths), (degree + 1) ** 2, (l_max + 1) ** 2, row)
    odd = [harmonic % 2 == 1 for harmonic in range(l_max + 1) for _ in range(2 * harmonic + 1)]
    return PairContraction(table, sizes, odd, directed=directed)


class MACEModel:
    """A MACE network with its parameters.

    The parameters are a flat mapping from names to arrays, all in the layout output by input.
    ``Z`` is the number of elements, ``C`` the number of channels, ``B`` the number of Bessel
    functions and ``L`` the message degree. ``t`` counts layers from 0. A layer takes features up
    to the degree ``I`` and gives features up to the degree ``O``. ``I`` is 0 in the first layer and
    ``L`` afterwards, and ``O`` is 0 in the last layer and ``L`` before.

    | Name | Shape | Use |
    | --- | --- | --- |
    | ``embedding.weight`` | ``(Z, C)`` | Initial features of each element |
    | ``layers.t.skip.weight`` | ``(Z, min(I, O) + 1, C, C)`` | Residual of the old features |
    | ``layers.t.up.weight`` | ``(I + 1, C, C)`` | Features that go to the neighbors |
    | ``layers.t.radial.i.weight`` | hidden widths | Radial network, the last has ``P C`` outputs |
    | ``layers.t.mix.weight`` | ``(P, C, C)`` | Channel mixing of the density of each path |
    | ``layers.t.product.weight`` | ``(Z, K, C)`` | Weight of each product for each element |
    | ``layers.t.out.weight`` | ``(O + 1, C, C)`` | Channel mixing of the message |
    | ``readouts.t.0.weight`` | ``(1, C)`` | Linear readout, in all layers but the last |
    | ``readouts.t.0.weight``, ``readouts.t.1.weight`` | ``(W, C)``, ``(1, W)`` | Last readout |

    ``skip``, ``up`` and ``out`` hold one matrix for each degree. The axis of the degrees is absent
    if there is only degree 0. Without ``first_residual``, the first layer has no ``skip``, and its
    ``mix`` has the shape ``(Z, P, C, C)``.

    ``P`` counts the paths of the density, which are triples of the degrees of the density, the
    feature and the harmonic. Their sum is even and they satisfy the triangle rule. ``K`` counts
    the independent products for all output degrees up to ``O``. For ``l_max = 3``, ``P`` is 4, 10
    or 17 for ``I`` from 0 to 2, and ``K`` is 13, 29 or 49 for ``O`` from 0 to 2.

    Weights start as standard normal numbers, as in the published MACE recipes, so their learning
    rates apply. Weights of products are divided by the number of products with the same output
    degree and the same number of densities. The convention version of a saved model fixes these
    choices:

    - Radial basis: ``sqrt(2 / cutoff) sin(n pi d / cutoff) / d`` times the polynomial cutoff of
      the distance, where ``d`` is the distance or its Agnesi transform.
    - Harmonics: orders from ``-l`` to ``l``, degree 1 is ``sqrt(3) (y, z, -x)``, and the squares
      of a degree sum to ``2 l + 1``. The direction points from the atom to its neighbor.
    - Features: packed by degree and in the basis of the harmonics. All have natural parity, so
      inversion changes the sign of degree 1.
    - Couplings: two degrees couple to a third with a positive multiple of the integral of the
      three harmonics. The tensor of each output component has unit norm. A factor of degree 0
      changes nothing.
    - Paths: sorted by the degree of the density, then of the feature, then of the harmonic.
    - Products: sorted by output degree, then by the number of densities. Those of two densities
      follow in lexicographic order of their degrees. Those of three densities follow in the
      lexicographic order of their sorted degrees, and ``_TRIPLES`` lists the partial results.
    - Divisors: the root of the number of inputs of each matrix, the root of ``Z`` for
      ``embedding``, the root of ``Z C`` for matrices that depend on the element, and
      ``mean_neighbors`` for the densities. The inputs of ``mix`` are the channels of all paths
      that end in the same degree.
    - Activation: SiLU, scaled to a mean square of one for standard normal input.
    - Energy: ``scale`` times the sum of all readouts, plus ``shift``, plus ``repulsion_scale``
      times half of the repulsion from each neighbor, plus the reference energy.

    **Nonlinear interactions** replace the linear one from ``up`` to ``mix`` in all layers. With
    ``E`` channels on the edges, ``D = l_max + 1`` and ``G`` paths that end in a scalar, the
    parameters of a layer are those of the table with these differences:

    | Name | Shape | Use |
    | --- | --- | --- |
    | ``skip.weight`` | ``(min(I, O) + 1, C, C)`` | Residual, the same for all elements |
    | ``radial.i.weight``, ``radial.i.bias`` | hidden widths, last ``P E`` | Radial network |
    | ``radial.i.norm.weight``, ``radial.i.norm.bias`` | hidden width | Layer norm |
    | ``density.i.*`` | hidden width 64, one output | Network for the density of neighbors |
    | ``divisor.weight`` | ``(2,)`` | Constant and factor of the density of neighbors |
    | ``mix.weight`` | ``(P, C, E)`` | Channel mixing of the density of each path |
    | ``gate.weight`` | ``(l_max, G, C, E)`` | Gates of degree 1 to ``l_max`` from the scalars |
    | ``own.weight`` | ``(I + 1, C, E)`` | Features of the atom itself in the density |
    | ``own_gate.weight`` | ``(l_max, C, E)`` | Gates from the scalars of the atom itself |
    | ``remix.weight`` | ``(D, C, C)`` | Channel mixing after the gate |

    - Input of both networks: the Bessel functions without the cutoff, then a one-hot element of
      the neighbor, then one of the atom that receives. Their matrices have no divisor. Layer
      norm with the constant 1e-5 and SiLU without a scale follow each hidden matrix.
    - Radial functions: the output of the network times the cutoff polynomial.
    - Density of neighbors: the sum of ``tanh(q^2)`` times the cutoff polynomial, where ``q`` is
      the output of the second network. ``divisor[0]`` plus ``divisor[1]`` times this sum divides
      the mixed densities and gates. The contribution of the atom itself is added after that.
    - Gate: scalars pass through the scaled SiLU. Each channel of a higher degree is multiplied by
      the sigmoid of its gate, scaled to a mean square of one for standard normal input.
    - First weights: uniform between plus and minus the inverse root of the number of inputs in
      the two networks, one and zero for the norms, as in published models. The columns of the
      elements start at zero, and the divisor at the root of ``mean_neighbors``.

    **Other settings.** ``edge_channels`` sets ``E`` for each layer, also with linear interactions.
    ``up`` then has the shape ``(I + 1, E, C)``, ``mix`` has ``(P, C, E)``, and the radial network
    has ``P E`` outputs. With ``shared_product``, ``product`` has the shape ``(1, K, C)``. A
    ``"linear"`` readout has only ``0.weight`` with the shape ``(1, C)``. A ``"deep"`` readout has
    the matrices ``0.weight``, ``1.weight`` and ``2.weight`` with the shapes ``(W, C)``, ``(W, W)``
    and ``(1, W)``, and a ``bias`` without a divisor for the last two.

    **Repulsion.** The energy of a pair is ``14.3996 z_i z_j / r`` in eV times the universal
    screening function of ``r / a`` with ``a = 0.4543 * 0.529 / (z_i^0.3 + z_j^0.3)``, times the
    cutoff polynomial with the sum of both radii as its range.

    Attributes:
        config: Settings of the model.
        parameters: Current parameters.
        source: Origin of the first parameters if they come from an original MACE file, else
            ``None``. It holds the SHA-256 and size of the file, the selected head and the
            conventions of the file, and ``readout_heads`` if the energy depends on it. Later
            training does not change it.
    """

    def __init__(
        self,
        config: MACEConfig,
        *,
        seed: int = 0,
        parameters: Mapping[str, mx.array | np.ndarray] | None = None,
        dtype: mx.Dtype = mx.float32,
        source: Mapping[str, str | int] | None = None,
    ) -> None:
        """Create a model with random or given parameters.

        Args:
            config: Settings of the model.
            seed: Seed of the random parameters.
            parameters: Parameters to use instead of random ones.
            dtype: ``mx.float32`` or ``mx.float64``. FP64 needs the CPU device.
            source: Origin of the parameters, as in the attribute. `load` sets it.

        Raises:
            ValueError: If the type is not supported, or the parameters or the source do not fit.
        """

        if dtype not in (mx.float32, mx.float64):
            raise ValueError("dtype must be mx.float32 or mx.float64")
        if source is not None:
            types = {name: type(value) for name, value in source.items() if name != "readout_heads"}
            rule = source.get("readout_heads", _READOUT_HEADS[0])
            if parameters is None or types != _SOURCE_ENTRIES or rule not in _READOUT_HEADS:
                raise ValueError(
                    f"source needs parameters and the entries {sorted(_SOURCE_ENTRIES)}, and "
                    f"readout_heads can only be one of {_READOUT_HEADS}"
                )
        self.config = config
        self.dtype = dtype
        self.source = None if source is None else dict(source)
        shapes = parameter_shapes(config)
        count = sum(math.prod(shape) for shape in shapes.values())
        _admission.admit(additional_bytes=(8 + dtype.size) * count)
        if parameters is None:
            parameters = _random_parameters(config, shapes, seed)
        found = {name: tuple(value.shape) for name, value in parameters.items()}
        if found != shapes:
            wrong = sorted(k for k in found.keys() | shapes.keys() if found.get(k) != shapes.get(k))
            raise ValueError(f"parameters do not fit the settings: {wrong}")
        self.parameters = {name: mx.array(parameters[name], dtype=dtype) for name in shapes}

        degrees = np.arange(config.l_max + 1)
        degree = np.repeat(degrees, 2 * degrees + 1)
        exponents, harmonics, _ = harmonic_tables(config.l_max)
        self._exponents = exponents
        # Squares of one degree sum to 2l + 1 on the unit sphere.
        self._harmonics = (harmonics * np.sqrt(2.0 * degree + 1.0)).T
        used = {0, config.message_degree}
        # By the largest degree of the features that enter a layer, and of those that leave it.
        self._neighbors = {
            given: _neighbor_sum(config.l_max, given, directed=config.nonlinear) for given in used
        }
        self._products = {
            given: _Products(config.l_max, config.correlation, given) for given in used
        }
        self._bessel = np.arange(1, config.bessel_functions + 1) * math.pi / config.cutoff

    # A trainer needs only the members below, `parameters` and `dtype`.

    @property
    def cutoff(self) -> float:
        """Largest neighbor distance in Angstrom."""

        return self.config.cutoff

    @property
    def elements(self) -> tuple[int, ...]:
        """Supported atomic numbers in increasing order."""

        return self.config.elements

    @property
    def reference_energies(self) -> np.ndarray:
        """Energy of an isolated atom of each element in eV, in FP64."""

        return np.array(self.config.reference_energies)

    def describe(self) -> dict[str, Any]:
        """Return the settings that identify this model, without its parameters.

        A model from an original file also names that file, the head, and ``readout_heads`` if the
        energy depends on it. Saved models, training checkpoints and MD state therefore do not
        accept another file, head or rule.
        """

        result = {
            "model": "mace",
            "convention": _convention(self.config),
            "settings": self.config.to_dict(),
        }
        if self.source is not None:
            result["source"] = dict(self.source)
        return result

    def workspace_bytes(self, atoms: int, pairs: int, *, training: bool) -> int:
        """Estimate the memory that one evaluation with derivatives keeps alive.

        Args:
            atoms: Number of atoms.
            pairs: Number of pairs, each counted once.
            training: Include the gradient of a loss on forces for the parameters.

        Returns:
            Number of bytes without the parameters themselves.
        """

        config = self.config
        route = selected_route(self.dtype)
        size, elements = (config.l_max + 1) ** 2, len(config.elements)
        # A nonlinear radial network has an evaluation for each direction of a pair.
        directions = 2 if config.nonlinear else 1
        inputs = config.bessel_functions + (2 * elements if config.nonlinear else 0)
        hidden = sum(config.radial_widths)
        if config.nonlinear:
            # Each hidden layer also keeps the values before and after its norm.
            hidden = 2 * (hidden + _NEIGHBOR_DENSITY_WIDTH)
        radial = directions * (3 * hidden + 4 * inputs) + 4 * size
        numbers = 0
        for layer in range(config.layers):
            given, wanted = _layer_degrees(config, layer)
            edge = _edge_channels(config, layer)
            neighbors, products = self._neighbors[given], self._products[wanted]
            paths, _, _, rows = neighbors.sizes
            # The plain route stores the product of each radial function with each component of the
            # features that it applies to.
            stored = directions * paths if route == "kernel" else neighbors.group_count
            # A late cutoff makes one more copy of the radial functions.
            for_pair = radial + (3 if config.nonlinear else 2) * stored * edge
            for_atom = 4 * rows * edge
            own = 4 * size + 6 * products.row_count + 8 * (wanted + 1) ** 2
            if config.nonlinear:
                # Values before and after the gate, and the gates.
                own += 8 * size
            else:
                # A matrix for each element is applied to all atoms before the selection.
                own += 3 * elements * (min(given, wanted) + 1) ** 2
            numbers += atoms * (for_atom + own * config.channels) + pairs * for_pair
        if not config.first_residual:
            numbers += atoms * config.channels * 2 * elements * size
        # Every evaluation makes scaled copies of the matrices, whatever the number of atoms.
        numbers += sum(array.size for array in self.parameters.values())
        return self.dtype.size * _LIVE_COPIES[route][training] * numbers + _PAGE_BYTES

    def atomic_energies(
        self,
        parameters: Mapping[str, mx.array],
        species: mx.array,
        pairs: PairList,
        vectors: mx.array,
    ) -> mx.array:
        """Evaluate the interaction energy of every atom.

        The result can be differentiated any number of times for ``parameters`` and
        ``vectors``.

        Args:
            parameters: Parameters with the names and shapes of `parameters`.
            species: Position of the element of each atom in ``elements``, shape ``(A,)``.
            pairs: Pairs of atoms within the cutoff. Longer pairs have no effect.
            vectors: Vector from the first to the second atom of each pair, shape ``(P, 3)``.
                Padding must hold a vector longer than the cutoff.

        Returns:
            Energies in eV without the reference energies, shape ``(A,)``.
        """

        config = self.config
        total = 0.0
        layers = self._layers(parameters, species, pairs, vectors)
        for layer, features in enumerate(layers):
            # The energy is a scalar, so features of higher degree reach it through later layers.
            total = total + self._readout(parameters, layer, features[0][:, 0])
        energies = config.scale * total + config.shift
        if config.repulsion_radii:
            energies = energies + config.repulsion_scale * self._repulsion(species, pairs, vectors)
        return energies

    def save(self, destination: str | Path) -> dict[str, Any]:
        """Publish the model as a directory with checksums.

        The directory holds ``model.safetensors`` with the parameters in FP32, ``config.json``
        with the settings and the convention version, and ``artifact-manifest.json`` with the
        size and SHA-256 of both. An FP64 model is rounded.

        Args:
            destination: Directory to create. It must not exist.

        Returns:
            The published manifest.

        Raises:
            FileExistsError: If ``destination`` exists.
        """

        with AtomicGeneration(
            destination=Path(destination),
            artifact_kind=MLIP_ARTIFACT_KIND,
            artifact_schema_version=MLIP_PACKAGE_SCHEMA_VERSION,
            identity={"model": "mace"},
        ) as generation:
            single = {name: array.astype(mx.float32) for name, array in self.parameters.items()}
            mx.save_safetensors(str(generation.path("model.safetensors")), single)
            generation.write_json("config.json", self.describe())
            return generation.publish()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        head: str | None = None,
        readout_heads: Literal["separate", "mixed"] | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> MACEModel:
        """Load a saved model or an original file of the MACE authors.

        The model is complete in memory afterwards, and nothing is written. An original file is
        read as data, so nothing in it can run. If it has several heads, the model gets the one
        that you name. To build a model from arrays without a file, give the settings and
        ``parameters`` to the constructor.

        Args:
            path: Directory that `save` has written, or a file that ``torch.save(model)`` of the
                MACE authors has written, usually with the suffix ``.model``. A file with the name
                of a known release must have the size and SHA-256 of that release.
            head: Name of the head of an original file. A file with several heads needs it. For a
                saved model it must be the head that the model was made from.
            readout_heads: Rule for the hidden channels of several heads in the biased readout of
                an original file. With ``"separate"``, a head uses only its own channels in both
                hidden layers, as in mace-torch 0.3.15 and later. With ``"mixed"``, the second
                hidden layer also takes the channels of the other heads, as in mace-torch 0.3.14.
                The file does not say which rule its training has used. If the energy depends on
                it, this choice is needed and becomes part of `describe`. Other original files
                give the same model with every choice. For a saved model it must be the recorded
                choice.
            dtype: Floating-point type of the model. FP64 needs the CPU device.

        Returns:
            The model.

        Raises:
            ArtifactIntegrityError: If a saved model is incomplete or changed.
            ValueError: If the path holds another kind of model, a convention version or a part of
                a network that this code does not know, or if ``head`` or ``readout_heads`` is
                unknown, or missing where it is needed.
        """

        path = Path(path)
        if path.is_file():
            return _load_original(path, head, readout_heads, dtype)
        stored = load_mlip_safetensors_package(path)
        if stored.config.get("model") != "mace":
            raise ValueError(f"{path} does not hold a MACE model")
        convention = stored.config.get("convention")
        known = (MACE_CONVENTION, MACE_MESSAGE_CONVENTION, MACE_GENERAL_CONVENTION)
        if convention not in known:
            raise ValueError(
                f"{path} uses the MACE convention {convention!r}, but this version of "
                f"mlx-atomistic reads only {', '.join(map(repr, known))}"
            )
        if set(stored.config) - {"source"} != {"model", "convention", "settings"}:
            raise ValueError(f"{path} has unknown or missing entries in its description")
        config = MACEConfig.from_dict(stored.config["settings"])
        if convention != _convention(config):
            raise ValueError(f"{path} has settings that do not belong to {convention!r}")
        source = stored.config.get("source")
        if head is not None and head != (source or {}).get("head"):
            raise ValueError(f"{path} was not made from a head {head!r}")
        if readout_heads is not None and readout_heads != (source or {}).get("readout_heads"):
            raise ValueError(f"{path} was not made with readout_heads={readout_heads!r}")
        return cls(config, parameters=stored.weights, dtype=dtype, source=source)

    def _layers(
        self,
        parameters: Mapping[str, mx.array],
        species: mx.array,
        pairs: PairList,
        vectors: mx.array,
    ) -> Iterator[list[mx.array]]:
        """Yield the features that leave each layer, ``(A, 2 l + 1, C)`` for each degree ``l``."""

        config = self.config
        kinds = (species[:, None] == mx.arange(len(config.elements))).astype(vectors.dtype)
        edges = self._edges(species, kinds, pairs, vectors)
        # A product with the one-hot matrix looks up a table. Unlike a gather, its gradient sums
        # over the atoms in a fixed order.
        embedding = matmul_fp32(kinds, parameters["embedding.weight"])
        features = [(embedding / math.sqrt(len(config.elements)))[:, None]]
        for layer in range(config.layers):
            weights = _Layer(parameters, f"layers.{layer}.")
            products = self._products[_layer_degrees(config, layer)[1]]
            density = self._density(weights, features, kinds, edges)
            # One row holds the weights for each element, or a single row those for all of them.
            chosen = weights["product"]
            if not config.shared_product:
                table = chosen
                chosen = matmul_fp32(kinds, table.reshape(table.shape[0], -1))
                chosen = chosen.reshape(len(species), *table.shape[1:])
            messages = products.messages(density, chosen)
            messages = [_mix(m, _of_degree(weights["out"], d)) for d, m in enumerate(messages)]
            if layer > 0 or config.first_residual:
                # Degrees that the old features do not have get no residual.
                for d in range(min(len(features), len(messages))):
                    if config.nonlinear:
                        old = _mix(features[d], _of_degree(weights["skip"], d))
                    else:
                        skip = _of_degree(weights["skip"], d, axis=1)
                        old = _mix_by_element(features[d], skip, kinds)
                    messages[d] = messages[d] + old
            features = messages
            yield features

    def _edges(
        self, species: mx.array, kinds: mx.array, pairs: PairList, vectors: mx.array
    ) -> _Edges:
        """Evaluate everything on the pairs that does not depend on the layer."""

        length = mx.sqrt(mx.sum(vectors * vectors, axis=-1, keepdims=True))
        envelope = _envelope(length / self.config.cutoff, self.config.cutoff_power)
        bessel = self._bessel_basis(species, pairs, length)
        harmonics = self._angular_basis(vectors / length)
        if not self.config.nonlinear:
            # The radial network has no bias, so its output vanishes at the cutoff with its input.
            return _Edges(bessel * envelope, None, harmonics, pairs)
        # The columns are the Bessel functions, the element of the neighbor that sends its
        # features, and the element of the atom that receives them. The second half of the rows has
        # the two atoms of each pair in the other order.
        first, second = (kinds[mx.maximum(ends, 0)] for ends in (pairs.first, pairs.second))
        rows = [mx.concatenate(parts, axis=1) for parts in ((second, first), (first, second))]
        bessel = mx.concatenate([bessel, bessel], axis=0)
        inputs = mx.concatenate([bessel, mx.concatenate(rows, axis=0)], axis=1)
        return _Edges(inputs, mx.concatenate([envelope, envelope], axis=0), harmonics, pairs)

    def _bessel_basis(self, species: mx.array, pairs: PairList, length: mx.array) -> mx.array:
        """Return the Bessel functions without the cutoff, ``(P, B)``."""

        config, dtype = self.config, length.dtype
        distance = length
        if config.agnesi_radii:
            ratio = length / (0.5 * _pair_sum(config.agnesi_radii, species, pairs, dtype))
            # Positive exponents only, so that short distances do not overflow.
            rise = _AGNESI_A * ratio**_AGNESI_P / (1.0 + ratio ** (_AGNESI_P - _AGNESI_Q))
            distance = 1.0 / (1.0 + rise)
        frequencies = mx.array(self._bessel, dtype=dtype)
        return math.sqrt(2.0 / config.cutoff) * mx.sin(frequencies * distance) / distance

    def _angular_basis(self, unit: mx.array) -> mx.array:
        """Return the harmonics of unit vectors, ``(P, D^2)``."""

        ones = mx.ones_like(unit[:, :1])
        columns = [[ones], [ones], [ones]]
        for axis in range(3):
            for _ in range(self.config.l_max):
                columns[axis].append(columns[axis][-1] * unit[:, axis : axis + 1])
        monomials = mx.concatenate(
            [columns[0][a] * columns[1][b] * columns[2][c] for a, b, c in self._exponents.tolist()],
            axis=1,
        )
        return linear_fp32(monomials, mx.array(self._harmonics, dtype=unit.dtype))

    def _density(
        self, weights: _Layer, features: Sequence[mx.array], kinds: mx.array, edges: _Edges
    ) -> mx.array:
        """Project the neighbors on harmonics and mix the channels, ``(A, D^2, C)``."""

        config = self.config
        degree = len(features) - 1
        up = weights["up"]
        sent = [_mix(block, _of_degree(up, d)) for d, block in enumerate(features)]
        joined = mx.concatenate(sent, axis=1) if degree else sent[0]
        counts = [path[0] for path in _density_paths(config.l_max, degree)]
        counts = [counts.count(d) for d in range(config.l_max + 1)]
        radial = self._radial_functions(weights, edges)
        radial = radial.reshape(-1, sum(counts), joined.shape[-1])
        density = self._neighbors[degree](radial, joined, edges.harmonics, edges.pairs)
        # The channels of all paths that end in one degree are side by side.
        blocks, row = [], 0
        for d, count in enumerate(counts):
            rows = (2 * d + 1) * count
            blocks.append(density[:, row : row + rows].reshape(len(density), 2 * d + 1, -1))
            row += rows
        if config.nonlinear:
            return self._gated_density(weights, sent, blocks, edges)
        mix, mixed, path = weights["mix"], [], 0
        for d, (block, count) in enumerate(zip(blocks, counts, strict=True)):
            if mix.ndim == 4:
                mixed.append(_mix_by_element(block, mix[:, d], kinds))
            else:
                mixed.append(_mix(block, _joined_paths(mix[path : path + count])))
            path += count
        return mx.concatenate(mixed, axis=1) / config.mean_neighbors

    def _radial_functions(self, weights: _Layer, edges: _Edges) -> mx.array:
        """Return all radial functions side by side, with one row for each pair or direction."""

        depth = len(self.config.radial_widths)
        if self.config.nonlinear:
            # The biases keep the network from vanishing at the cutoff, so the cutoff comes last.
            return _normalized_network(weights, "radial", depth, edges.inputs) * edges.envelope
        radial = edges.inputs
        for index in range(depth):
            radial = _activate(_mix(radial, weights[f"radial.{index}"]))
        return _mix(radial, weights[f"radial.{depth}"])

    def _gated_density(
        self,
        weights: _Layer,
        sent: Sequence[mx.array],
        blocks: Sequence[mx.array],
        edges: _Edges,
    ) -> mx.array:
        """Mix the raw densities with the own features and pass them through a gate."""

        config, pairs = self.config, edges.pairs
        weight = _normalized_network(weights, "density", 1, edges.inputs)
        weight = mx.tanh(weight * weight) * edges.envelope
        near = weight[pairs.directed_slots()] * mx.abs(pairs.signs)[..., None]
        divisor = weights["divisor"]
        divisor = divisor[0] + divisor[1] * mx.sum(near, axis=1, keepdims=True)
        mixed, path = [], 0
        for d, block in enumerate(blocks):
            count = block.shape[-1] // sent[0].shape[-1]
            matrix = _joined_paths(weights["mix"][path : path + count])
            own = _of_degree(weights["own"], d) if d < len(sent) else None
            if d == 0:
                # The scalars also give one gate for each channel of each higher degree.
                gates = [_joined_paths(gate) for gate in weights["gate"]]
                matrix = mx.concatenate([matrix, *gates], axis=0)
                own = mx.concatenate([own, *weights["own_gate"]], axis=0)
            value = _mix(block, matrix) / divisor
            if own is not None:
                value = value + _mix(sent[d], own)
            if d == 0:
                gates = _GATE_SCALE * mx.sigmoid(value[..., config.channels :])
                gates = mx.split(gates, config.l_max, axis=-1)
                value = _activate(value[..., : config.channels])
            else:
                value = value * gates[d - 1]
            mixed.append(_mix(value, weights["remix"][d]))
            path += count
        return mx.concatenate(mixed, axis=1)

    def _repulsion(self, species: mx.array, pairs: PairList, vectors: mx.array) -> mx.array:
        """Return half of the repulsion of each atom from its neighbors in eV, ``(A,)``."""

        config, dtype = self.config, vectors.dtype
        length = mx.sqrt(mx.sum(vectors * vectors, axis=-1, keepdims=True))
        charges = np.array(config.elements, dtype=float)
        rate = _pair_sum(charges**_ZBL_POWER, species, pairs, dtype) / _ZBL_LENGTH
        screening = sum(c * mx.exp(-e * rate * length) for c, e in _ZBL_SCREENING)
        number = mx.array(charges, dtype=dtype)[species]
        product = number[mx.maximum(pairs.first, 0)] * number[mx.maximum(pairs.second, 0)]
        energy = _ZBL_COULOMB * product[:, None] * screening / length
        reach = _pair_sum(config.repulsion_radii, species, pairs, dtype)
        energy = energy * _envelope(length / reach, config.cutoff_power)
        # Pairs beyond the cutoff are in the list by chance, so they must not count.
        energy = mx.where(length < config.cutoff, energy, 0.0)
        near = energy[pairs.slots] * mx.abs(pairs.signs)[..., None]
        return 0.5 * mx.sum(near, axis=1)[:, 0]

    def _readout(
        self, parameters: Mapping[str, mx.array], layer: int, features: mx.array
    ) -> mx.array:
        weights = _Layer(parameters, f"readouts.{layer}.")
        output = _mix(features, weights["0"])
        if layer == self.config.layers - 1:
            if self.config.readout == "mlp":
                output = _mix(_activate(output), weights["1"])
            elif self.config.readout == "deep":
                for index in ("1", "2"):
                    output = _mix(_activate(output), weights[index]) + weights.bias(index)
        return output[:, 0]


def _load_original(
    path: Path, head: str | None, readout_heads: str | None, dtype: mx.Dtype
) -> MACEModel:
    from mlx_atomistic._mace_source import SOURCE_CONVENTION, read_mace
    from mlx_atomistic._module_archive import KNOWN_RELEASES, read_module_archive

    size, digest = KNOWN_RELEASES.get(path.name, (None, None))
    stored = read_module_archive(path, expected_sha256=digest, expected_byte_size=size)
    result = read_mace(stored.root, head=head, readout_heads=readout_heads)
    source = {
        "sha256": stored.sha256,
        "byte_size": stored.byte_size,
        "head": result.head,
        "convention": SOURCE_CONVENTION,
    }
    if result.readout_heads is not None:
        source["readout_heads"] = result.readout_heads
    return MACEModel(result.config, parameters=result.parameters, dtype=dtype, source=source)


class _Edges(NamedTuple):
    """Values on the pairs that all layers use.

    ``inputs`` enters the radial networks, and ``envelope`` multiplies their output if it is not
    ``None``. Both have one row for each pair, or for each direction of a pair in the order of
    `PairContraction`.
    """

    inputs: mx.array
    envelope: mx.array | None
    harmonics: mx.array
    pairs: PairList


class _Layer:
    """Parameters of one layer by their short names."""

    def __init__(self, parameters: Mapping[str, mx.array], prefix: str) -> None:
        self._parameters, self._prefix = parameters, prefix

    def __getitem__(self, name: str) -> mx.array:
        return self._parameters[f"{self._prefix}{name}.weight"]

    def bias(self, name: str) -> mx.array:
        return self._parameters[f"{self._prefix}{name}.bias"]


def _envelope(x: mx.array, power: int) -> mx.array:
    """Return the polynomial cutoff of a distance ``x`` in units of its range."""

    # The factored form of the polynomial has no cancellation near the cutoff.
    series = 0.0
    for k in reversed(range(power)):
        series = series * x + (k + 1) * (k + 2) / 2
    gap = 1.0 - x
    return mx.where(x < 1.0, gap * gap * gap * series, 0.0)


def _pair_sum(
    values: Sequence[float] | np.ndarray, species: mx.array, pairs: PairList, dtype: mx.Dtype
) -> mx.array:
    """Add a constant of the elements of both atoms of each pair, ``(P, 1)``."""

    own = mx.array(values, dtype=dtype)[species]
    return (own[mx.maximum(pairs.first, 0)] + own[mx.maximum(pairs.second, 0)])[:, None]


def _joined_paths(weight: mx.array) -> mx.array:
    """Join the matrices of several paths to one that takes the channels of all of them."""

    return weight.swapaxes(0, 1).reshape(weight.shape[1], -1)


def _normalized_network(weights: _Layer, name: str, depth: int, x: mx.array) -> mx.array:
    """Apply a network with biases and with a layer norm and SiLU after each hidden matrix."""

    for index in range(depth + 1):
        x = linear_fp32(x, weights[f"{name}.{index}"]) + weights.bias(f"{name}.{index}")
        if index < depth:
            x = x - mx.mean(x, axis=-1, keepdims=True)
            x = x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + _NORM_EPSILON)
            norm = f"{name}.{index}.norm"
            x = x * weights[norm] + weights.bias(norm)
            x = x * mx.sigmoid(x)
    return x


def _layer_degrees(config: MACEConfig, layer: int) -> tuple[int, int]:
    """Return the largest degree of the features that enter a layer, and of those that leave it."""

    degree = config.message_degree
    return degree if layer > 0 else 0, degree if layer < config.layers - 1 else 0


def _edge_channels(config: MACEConfig, layer: int) -> int:
    return config.edge_channels[layer] if config.edge_channels else config.channels


def _of_degree(weight: mx.array, degree: int, axis: int = 0) -> mx.array:
    """Select the matrix of one degree. Weights of scalars alone have no axis for the degree."""

    if weight.ndim == axis + 2:
        return weight
    return weight[:, degree] if axis else weight[degree]


def _mix(x: mx.array, weight: mx.array) -> mx.array:
    """Apply an output-by-input matrix, divided by the root of the number of inputs."""

    # Scaling the small matrix saves a pass over the large output.
    return linear_fp32(x, weight / math.sqrt(weight.shape[-1]))


def _mix_by_element(x: mx.array, weight: mx.array, kinds: mx.array) -> mx.array:
    """Apply the output-by-input matrix that belongs to the element of each atom.

    Args:
        x: Values with the atoms first and the channels last.
        weight: One matrix for each element.
        kinds: One-hot rows with the element of each atom.

    Returns:
        Array with the shape of ``x``, except for the number of channels.
    """

    elements, outputs, inputs = weight.shape
    rows = mx.broadcast_to(x.reshape(-1, inputs), (elements, x.size // inputs, inputs))
    mixed = matmul_fp32(rows, weight.swapaxes(1, 2) / math.sqrt(elements * inputs))
    chosen = kinds.T.reshape(elements, len(x), *([1] * (x.ndim - 1)))
    return mx.sum(mixed.reshape(elements, *x.shape[:-1], outputs) * chosen, axis=0)


def _activate(x: mx.array) -> mx.array:
    return _SILU_SCALE * x * mx.sigmoid(x)


def parameter_shapes(config: MACEConfig) -> dict[str, tuple[int, ...]]:
    """Return the shape of every parameter. `MACEModel` explains the names.

    Args:
        config: Settings of the model.

    Returns:
        Mapping from names to shapes in a fixed order.
    """

    elements, channels = len(config.elements), config.channels
    square = (channels, channels)

    def for_degrees(count: int, *matrix: int) -> tuple[int, ...]:
        """Return one matrix for each degree, without an axis for a single degree."""

        return matrix if count == 1 else (count, *matrix)

    shapes: dict[str, tuple[int, ...]] = {"embedding.weight": (elements, channels)}

    def add_network(name: str, widths: Sequence[int]) -> None:
        """Add a network from inputs to outputs with the parts of its kind."""

        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:], strict=False)):
            shapes[f"{name}.{index}.weight"] = (outputs, inputs)
            if config.nonlinear:
                shapes[f"{name}.{index}.bias"] = (outputs,)
                if index < len(widths) - 2:
                    shapes[f"{name}.{index}.norm.weight"] = (outputs,)
                    shapes[f"{name}.{index}.norm.bias"] = (outputs,)

    for layer in range(config.layers):
        name = f"layers.{layer}."
        given, wanted = _layer_degrees(config, layer)
        edge = _edge_channels(config, layer)
        paths = len(_density_paths(config.l_max, given))
        products = _Products(config.l_max, config.correlation, wanted).count
        mix = (paths, channels, edge)
        skip = for_degrees(min(given, wanted) + 1, *square)
        inputs = config.bessel_functions
        if config.nonlinear:
            shapes[name + "skip.weight"] = skip
            inputs += 2 * elements
        elif layer > 0 or config.first_residual:
            shapes[name + "skip.weight"] = (elements, *skip)
        else:
            mix = (elements, *mix)
        shapes[name + "up.weight"] = for_degrees(given + 1, edge, channels)
        add_network(name + "radial", (inputs, *config.radial_widths, paths * edge))
        if config.nonlinear:
            add_network(name + "density", (inputs, _NEIGHBOR_DENSITY_WIDTH, 1))
            shapes[name + "divisor.weight"] = (2,)
        shapes[name + "mix.weight"] = mix
        if config.nonlinear:
            # Every degree of the features has one path that ends in a scalar.
            shapes[name + "gate.weight"] = (config.l_max, given + 1, channels, edge)
            shapes[name + "own.weight"] = for_degrees(given + 1, channels, edge)
            shapes[name + "own_gate.weight"] = (config.l_max, channels, edge)
            shapes[name + "remix.weight"] = (config.l_max + 1, *square)
        rows = 1 if config.shared_product else elements
        shapes[name + "product.weight"] = (rows, products, channels)
        shapes[name + "out.weight"] = for_degrees(wanted + 1, *square)
        name, width = f"readouts.{layer}.", config.readout_width
        if layer < config.layers - 1 or config.readout == "linear":
            shapes[name + "0.weight"] = (1, channels)
            continue
        shapes[name + "0.weight"] = (width, channels)
        if config.readout == "deep":
            shapes[name + "1.weight"] = (width, width)
            shapes[name + "1.bias"] = (width,)
            shapes[name + "2.weight"] = (1, width)
            shapes[name + "2.bias"] = (1,)
        else:
            shapes[name + "1.weight"] = (1, width)
    return shapes


def _random_parameters(
    config: MACEConfig, shapes: Mapping[str, tuple[int, ...]], seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    parameters = {name: rng.standard_normal(shape) for name, shape in shapes.items()}
    for layer in range(config.layers):
        name = f"layers.{layer}."
        wanted = _layer_degrees(config, layer)[1]
        products = _Products(config.l_max, config.correlation, wanted)
        # Products of one order and one output degree share a unit of variance.
        kinds = list(zip(products.degrees, products.orders, strict=True))
        counts = np.array([kinds.count(kind) for kind in kinds])
        parameters[name + "product.weight"] /= counts[:, None]
        if not config.nonlinear:
            continue
        # These networks have no divisors, so their weights start small, as in published models.
        for network, depth in (("radial", len(config.radial_widths)), ("density", 1)):
            for index in range(depth + 1):
                part = f"{name}{network}.{index}."
                weight = np.zeros(shapes[part + "weight"])
                # The columns of the elements start at zero, where published models start with
                # numbers below 0.001. The network then treats all elements alike at first.
                inputs = weight.shape[1] if index else config.bessel_functions
                size = inputs**-0.5
                weight[:, :inputs] = rng.uniform(-size, size, (len(weight), inputs))
                parameters[part + "weight"] = weight
                parameters[part + "bias"] = rng.uniform(-size, size, len(weight))
                if index < depth:
                    parameters[part + "norm.weight"] = np.ones(len(weight))
                    parameters[part + "norm.bias"] = np.zeros(len(weight))
        # Contributions of random sign add up like the root of their number. Published models start
        # with the constant 20, which is between this value and the number for dense systems.
        parameters[name + "divisor.weight"] = np.array([math.sqrt(config.mean_neighbors), 0.0])
    for name in parameters:
        if name.startswith("readouts.") and name.endswith(".bias"):
            parameters[name] = np.zeros(shapes[name])
    return parameters


class MACEForceTerm(EdgeForceTerm):
    """Force term for a MACE model on all atoms of one system.

    Positions are in Angstrom, energies in kJ/mol, and forces in kJ/mol/Angstrom. The term
    builds its own neighbor graph with all periodic images, so molecules, surfaces, small cells
    and skewed cells all work. It evaluates every pair of the list, also in the skin. Pairs
    beyond the cutoff contribute exactly zero.

    `energy_forces` leaves out the reference energies of the elements, because they would cost
    precision in FP32. `per_atom_energies` includes them. Forces, stress, and energy differences
    between structures of one composition do not depend on them.

    On Metal the network is compiled once for each array shape. MLX cannot differentiate through
    this term. Use `energy_forces_virial` for derivatives.

    Attributes:
        model: The network. Later changes of its parameters take effect.
        atomic_numbers: Atomic numbers in atom order.
        name: Energy component label for MD diagnostics.
    """

    def __init__(
        self,
        model: MACEModel,
        atomic_numbers: Sequence[int] | np.ndarray | mx.array,
        *,
        pbc: Sequence[bool] | None = None,
        skin: float = 0.5,
        name: str = "mace",
    ) -> None:
        """Bind a model to the elements of one system.

        Args:
            model: Trained model.
            atomic_numbers: Atomic numbers in atom order.
            pbc: Periodicity of each axis. The default is periodic along all axes when a cell is
                given.
            skin: Extra radius of the neighbor graph. A larger value gives fewer rebuilds and
                more pairs to evaluate.
            name: Energy component label for MD diagnostics.

        Raises:
            ValueError: If the model does not support an element. Also if its source is the
                published MACE-MH-1 and the head has no reference energy for an element in that
                file.
        """

        numbers = np.array(atomic_numbers)
        if numbers.ndim != 1 or not numbers.size or not np.issubdtype(numbers.dtype, np.integer):
            raise ValueError("atomic_numbers must be a nonempty vector of integers")
        elements = np.array(model.elements)
        unsupported = sorted(set(numbers.tolist()) - set(model.elements))
        if unsupported:
            raise ValueError(f"the model does not support atomic numbers {unsupported}")
        if model.source is not None:
            from mlx_atomistic._module_archive import RELEASE_ELEMENTS

            # The source decides alone. Other reference energies do not teach a head an element.
            head = model.source["head"]
            known = RELEASE_ELEMENTS.get((model.source["sha256"], head))
            if known is not None and (missing := sorted(set(numbers.tolist()) - known)):
                raise ValueError(
                    f"head {head!r} has no reference energy for atomic numbers {missing} in the "
                    "published file. Use another head. To train it for these elements, build a "
                    "MACEModel with their reference energies and without source"
                )
        self.model = model
        self.atomic_numbers = numbers
        self.name = name
        self._atom_count = numbers.size
        species = np.searchsorted(elements, numbers)
        self._species = mx.array(species, dtype=mx.int32)
        self._references = model.reference_energies[species]
        self._graphs = CandidateGraphManager(model.cutoff, skin=skin, pbc=pbc)
        self._listed_graph: CandidateGraph | None = None
        self._pairs: PairList | None = None
        self._admission = _admission.Workspace()
        self._compiled = mx.compile(self._value_and_gradient)

    def per_atom_energies(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None = None
    ) -> np.ndarray:
        """Return the complete energy of each atom in FP64.

        Args:
            positions: Positions of all atoms, shape ``(N, 3)``.
            cell: Row-vector cell, or ``None`` for a molecule.

        Returns:
            Energies in kJ/mol including the reference energies, shape ``(N,)``. The values are
            constants for MLX, so ``mx.grad`` gives zero for them.
        """

        energies, _, _ = self._derivatives(positions, cell)
        return (np.asarray(energies, dtype=np.float64) + self._references) * EV_TO_KJ_MOL_CODATA

    def _derivatives(
        self, positions: np.ndarray | mx.array, cell: Cell | np.ndarray | None
    ) -> tuple[mx.array, mx.array, mx.array]:
        if np.shape(positions) != (self._atom_count, 3):
            raise ValueError(f"positions must have shape ({self._atom_count}, 3)")
        dtype = self.model.dtype
        graph, vectors = self._graphs.update_and_edge_vectors(positions, cell, dtype=dtype)
        if graph is not self._listed_graph:
            self._list_pairs(graph)
        self._admission.check(
            self.model.workspace_bytes(self._atom_count, self._source.size, training=False)
        )
        far = mx.array([2.0 * self.model.cutoff, 0.0, 0.0], dtype=dtype)
        listed = mx.where(self._used, vectors.reshape(-1, 3)[self._source], far)
        # On the CPU, compilation would start a C++ compiler for every new shape.
        evaluate = self._compiled if mx.default_device() == mx.gpu else self._value_and_gradient
        return evaluate(self.model.parameters, self._species, self._pairs.arrays(), listed)

    def _list_pairs(self, graph: CandidateGraph) -> None:
        """Convert a new graph. Sizes never shrink, so a rebuild rarely changes the shapes."""

        table = pair_table(graph)
        count, width = 0, 0
        if self._pairs is not None:
            count, width = self._pairs.first.size, self._pairs.width
        count = pad_count(len(table.first), minimum=count)
        width = pad_count(table.neighbors.shape[1], minimum=width)
        self._pairs = stack_pairs(
            [table], atoms=self._atom_count, pairs=count, width=width, dtype=self.model.dtype
        )
        source = np.zeros(count, dtype=np.int32)
        source[: len(table.source)] = table.source
        self._source = mx.array(source)
        self._used = self._pairs.first[:, None] >= 0
        self._listed_graph = graph

    def _value_and_gradient(
        self,
        parameters: Mapping[str, mx.array],
        species: mx.array,
        arrays: tuple[mx.array, ...],
        vectors: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return atom energies, forces and the strain derivative in eV."""

        pairs = PairList(*arrays)
        (energies,), (gradient,) = mx.vjp(
            lambda v: self.model.atomic_energies(parameters, species, pairs, v),
            [vectors],
            [mx.ones(species.shape, dtype=vectors.dtype)],
        )
        strain = mx.sum(vectors[:, :, None] * gradient[:, None, :], axis=0)
        return energies, pairs.forces(gradient), strain


__all__ = [
    "MACE_CONVENTION",
    "MACE_GENERAL_CONVENTION",
    "MACE_MESSAGE_CONVENTION",
    "MACEConfig",
    "MACEForceTerm",
    "MACEModel",
    "parameter_shapes",
]
