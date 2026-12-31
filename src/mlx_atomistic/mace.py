"""MACE interatomic potential for MLX, for training from scratch and for molecular dynamics.

MACE is an equivariant message-passing network. Each layer projects the features of the
neighbors of an atom on radial functions and spherical harmonics, which gives densities ``A``.
Products of up to three densities describe two-, three- and four-body terms, so few layers are
enough. The energy of an atom is a sum of readouts of its features.

`MACEConfig` holds all settings, `MACEModel` the network with its parameters, and
`MACEForceTerm` connects a model to the MD code. Messages between atoms are scalar (``L = 0``) in
this version.

Two choices make the evaluation cheaper without changing the function that the network
represents. The radial functions depend on the distance alone, so each pair of atoms is evaluated
once. The products of densities use one symmetric basis function for each invariant.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic._artifact_identity import AtomicGeneration
from mlx_atomistic._edge_force_term import EdgeForceTerm
from mlx_atomistic._harmonics import coupling, degree_slice, harmonic_tables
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

# Scales SiLU so that its mean square is one for a standard normal input.
_SILU_SCALE = 1.6765324703310907
# Constants of the Agnesi transform in the published MACE models, https://doi.org/10.1063/5.0158783
_AGNESI_A, _AGNESI_P, _AGNESI_Q = 1.0805, 4.5791, 0.9183
# Number of times that the arrays of one forward pass are alive at the peak, without and with the
# gradient of a loss on forces. These bounds cover measured peaks for 125 to 1000 atoms, 32 to 256
# channels and up to 40 elements. The plain route also copies the radial functions to every
# directed edge.
_LIVE_COPIES = {"kernel": (2, 6), "plain": (8, 16)}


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
        ):
            value = getattr(self, name)
            if type(value) is not int or value < low or (high is not None and value > high):
                limit = f"from {low} to {high}" if high else f"of at least {low}"
                raise ValueError(f"{name} must be an integer {limit}, got {value!r}")
        widths = tuple(self.radial_widths)
        if not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("radial_widths must hold at least one positive integer")
        energies = tuple(float(e) for e in self.reference_energies) or (0.0,) * len(elements)
        if len(energies) != len(elements):
            raise ValueError("reference_energies must have one value for each element")
        if type(self.first_residual) is not bool:
            raise ValueError("first_residual must be True or False")
        radii = tuple(float(radius) for radius in self.agnesi_radii)
        if radii and (len(radii) != len(elements) or not all(0 < r < math.inf for r in radii)):
            raise ValueError("agnesi_radii must have one positive value for each element")
        numbers = {
            name: float(getattr(self, name))
            for name in ("cutoff", "mean_neighbors", "scale", "shift")
        }
        if not all(map(math.isfinite, (*numbers.values(), *energies))):
            raise ValueError("cutoff, mean_neighbors, scale, shift and energies must be finite")
        if min(numbers["cutoff"], numbers["mean_neighbors"], numbers["scale"]) <= 0:
            raise ValueError("cutoff, mean_neighbors and scale must be positive")
        for name, value in {
            **numbers,
            "elements": elements,
            "radial_widths": widths,
            "reference_energies": energies,
            "agnesi_radii": radii,
        }.items():
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as JSON-compatible values."""

        values = asdict(self)
        return {key: list(v) if isinstance(v, tuple) else v for key, v in values.items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> MACEConfig:
        """Rebuild settings from `to_dict`.

        Args:
            values: Mapping with exactly the names of the attributes.

        Returns:
            The checked settings.

        Raises:
            ValueError: If a name is missing or unknown, or a value is invalid.
        """

        names = {field.name for field in fields(cls)}
        if not isinstance(values, Mapping) or set(values) != names:
            raise ValueError(f"settings must have exactly the names {sorted(names)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


class _InvariantProducts:
    """Independent invariant products of one to three densities.

    The order is the density of degree 0, then one square norm for each degree, then one triple
    for each set of degrees with an even sum that satisfies the triangle rule. Each coupling
    tensor has unit Frobenius norm.
    """

    def __init__(self, l_max: int, correlation: int) -> None:
        self.correlation = correlation
        squares: list[tuple[int, int, int, float]] = []
        for degree in range(l_max + 1):
            block = degree_slice(degree)
            weight = 1.0 / math.sqrt(2 * degree + 1)
            squares += [(m, m, degree, weight) for m in range(block.start, block.stop)]
        self.square_count = l_max + 1
        self.triples = [
            (first, second, third)
            for first in range(l_max + 1)
            for second in range(first, l_max + 1)
            for third in range(second, l_max + 1)
            if (first + second + third) % 2 == 0 and third <= first + second
        ]
        # A triple couples the two higher degrees to the lowest one, because that needs the
        # fewest intermediate values. With degree 0 they are the squares from above.
        partial = self.square_count
        closing: list[tuple[int, int, int, float]] = []
        if correlation == 3:
            for output, (first, second, third) in enumerate(self.triples):
                if first == 0:
                    closing.append((0, second, output, 1.0))
                    continue
                tensor = coupling(first, second, third)
                lows = [degree_slice(degree).start for degree in (first, second, third)]
                for m1, m2, m3 in np.argwhere(tensor):
                    squares.append((lows[1] + m2, lows[2] + m3, partial + m1, tensor[m1, m2, m3]))
                size = 2 * first + 1
                closing += [(lows[0] + m, partial + m, output, 1.0) for m in range(size)]
                partial += size
        size = (l_max + 1) ** 2
        self._second = ChannelProduct(squares, (size, size, partial))
        self._third = ChannelProduct(closing, (size, partial, len(self.triples)))
        self.count = 1 + (correlation > 1) * self.square_count
        self.count += (correlation > 2) * len(self.triples)
        self.orders = np.array([1] + [2] * self.square_count + [3] * len(self.triples))[
            : self.count
        ]

    def __call__(self, density: mx.array) -> mx.array:
        parts = [density[:, :1]]
        if self.correlation > 1:
            second = self._second(density, density)
            parts.append(second[:, : self.square_count])
            if self.correlation > 2:
                parts.append(self._third(density, second))
        return mx.concatenate(parts, axis=1)


class MACEModel:
    """A MACE network with its parameters.

    The parameters are a flat mapping from names to arrays, all in the layout output by input.
    ``Z`` is the number of elements, ``C`` the number of channels, ``D = l_max + 1``, ``B`` the
    number of Bessel functions and ``K`` the number of invariant products. ``t`` counts layers
    from 0.

    | Name | Shape | Use |
    | --- | --- | --- |
    | ``embedding.weight`` | ``(Z, C)`` | Initial features of each element |
    | ``layers.t.skip.weight`` | ``(Z, C, C)`` | Residual of the old features for each element |
    | ``layers.t.up.weight`` | ``(C, C)`` | Features that go to the neighbors |
    | ``layers.t.radial.i.weight`` | hidden widths | Radial network, the last has ``D C`` outputs |
    | ``layers.t.mix.weight`` | ``(D, C, C)`` | Channel mixing of the density of each degree |
    | ``layers.t.product.weight`` | ``(Z, K, C)`` | Weight of each product for each element |
    | ``layers.t.out.weight`` | ``(C, C)`` | Channel mixing of the message |
    | ``readouts.t.0.weight`` | ``(1, C)`` | Linear readout, in all layers but the last |
    | ``readouts.t.0.weight``, ``readouts.t.1.weight`` | ``(W, C)``, ``(1, W)`` | Last readout |

    Without ``first_residual``, the first layer has no ``skip``, and its ``mix`` has the shape
    ``(Z, D, C, C)``. Features of higher degree would add paths to ``mix`` and one matrix for
    each degree to ``skip`` and ``out``.

    Weights start as standard normal numbers, as in the published MACE recipes, so their learning
    rates apply. The convention version of a saved model fixes these choices:

    - Radial basis: ``sqrt(2 / cutoff) sin(n pi d / cutoff) / d`` times the polynomial cutoff of
      the distance, where ``d`` is the distance or its Agnesi transform.
    - Harmonics: orders from ``-l`` to ``l``, degree 1 is ``sqrt(3) (y, z, -x)``, and the squares
      of a degree sum to ``2 l + 1``. The direction points from the atom to its neighbor.
    - Products: the density of degree 0, the square norm of each degree, then the triples of
      degrees in lexicographic order. Each coupling tensor has unit Frobenius norm. That of a
      triple is the positive multiple of the integral of the three harmonics.
    - Divisors: the root of the number of inputs of each matrix, the root of ``Z`` for
      ``embedding``, the root of ``Z C`` for matrices that depend on the element, and
      ``mean_neighbors`` for the densities.
    - Activation: SiLU, scaled to a mean square of one for standard normal input.
    - Energy: ``scale`` times the sum of all readouts, plus ``shift``, plus the reference energy.

    Attributes:
        config: Settings of the model.
        parameters: Current parameters.
    """

    def __init__(
        self,
        config: MACEConfig,
        *,
        seed: int = 0,
        parameters: Mapping[str, mx.array | np.ndarray] | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        """Create a model with random or given parameters.

        Args:
            config: Settings of the model.
            seed: Seed of the random parameters.
            parameters: Parameters to use instead of random ones.
            dtype: ``mx.float32`` or ``mx.float64``. FP64 needs the CPU device.

        Raises:
            ValueError: If the type is not supported or the parameters do not fit.
        """

        if dtype not in (mx.float32, mx.float64):
            raise ValueError("dtype must be mx.float32 or mx.float64")
        self.config = config
        self.dtype = dtype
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
        size = len(degree)
        self._neighbors = PairContraction(
            [(p, 0, m, m, 1.0) for m, p in enumerate(degree.tolist())],
            (config.l_max + 1, 1, size, size),
            degree % 2 == 1,
        )
        self._products = _InvariantProducts(config.l_max, config.correlation)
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
        """Return the settings that identify the function of this model."""

        return {
            "model": "mace",
            "convention": MACE_CONVENTION,
            "settings": self.config.to_dict(),
        }

    def workspace_bytes(self, atoms: int, pairs: int, *, training: bool) -> int:
        """Estimate the memory that one evaluation with derivatives keeps alive.

        Args:
            atoms: Number of atoms.
            pairs: Number of pairs, each counted once.
            training: Include the gradient of a loss on forces for the parameters.

        Returns:
            Number of bytes without the parameters.
        """

        config = self.config
        size, degrees = (config.l_max + 1) ** 2, config.l_max + 1
        radial = 3 * sum(config.radial_widths) + 4 * (config.bessel_functions + size)
        for_pair = radial + 2 * degrees * config.channels
        # A matrix for each element is applied to all atoms before the selection.
        elements = 2 * len(config.elements)
        for_atom = config.channels * (6 * size + 4 * self._products.count + 8 + elements)
        numbers = config.layers * (atoms * for_atom + pairs * for_pair)
        if not config.first_residual:
            numbers += atoms * config.channels * elements * size
        return self.dtype.size * _LIVE_COPIES[selected_route(self.dtype)][training] * numbers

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
        basis, harmonics = self._edge_basis(species, pairs, vectors)
        kinds = (species[:, None] == mx.arange(len(config.elements))).astype(vectors.dtype)
        # A product with the one-hot matrix looks up a table. Unlike a gather, its gradient sums
        # over the atoms in a fixed order.
        features = matmul_fp32(kinds, parameters["embedding.weight"])
        features = features / math.sqrt(len(config.elements))
        total = 0.0
        for layer in range(config.layers):
            weights = _Layer(parameters, f"layers.{layer}.")
            density = self._density(weights, features, kinds, basis, harmonics, pairs)
            products = self._products(density / config.mean_neighbors)
            table = weights["product"]
            chosen = matmul_fp32(kinds, table.reshape(table.shape[0], -1)).reshape(products.shape)
            message = _mix(mx.sum(products * chosen, axis=1), weights["out"])
            if layer > 0 or config.first_residual:
                message = message + _mix_by_element(features, weights["skip"], kinds)
            features = message
            total = total + self._readout(parameters, layer, features)
        return config.scale * total + config.shift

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
    def load(cls, path: str | Path, *, dtype: mx.Dtype = mx.float32) -> MACEModel:
        """Load a saved model.

        The model is complete in memory afterwards, and nothing is written. To build a model from
        arrays without a file, give the settings and ``parameters`` to the constructor.

        Args:
            path: Path of a model that `save` has written.
            dtype: Floating-point type of the model. FP64 needs the CPU device.

        Returns:
            The model.

        Raises:
            ArtifactIntegrityError: If the files are incomplete or changed.
            ValueError: If the path holds another kind of model, or a MACE model with a
                convention version that this code does not know.
        """

        stored = load_mlip_safetensors_package(path)
        if stored.config.get("model") != "mace":
            raise ValueError(f"{path} does not hold a MACE model")
        convention = stored.config.get("convention")
        if convention != MACE_CONVENTION:
            raise ValueError(
                f"{path} uses the MACE convention {convention!r}, but this version of "
                f"mlx-atomistic reads only {MACE_CONVENTION!r}"
            )
        if set(stored.config) != {"model", "convention", "settings"}:
            raise ValueError(f"{path} has unknown or missing entries in its description")
        config = MACEConfig.from_dict(stored.config["settings"])
        return cls(config, parameters=stored.weights, dtype=dtype)

    def _edge_basis(
        self, species: mx.array, pairs: PairList, vectors: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Return the Bessel functions with cutoff, ``(P, B)``, and the harmonics, ``(P, D^2)``."""

        config, dtype = self.config, vectors.dtype
        length = mx.sqrt(mx.sum(vectors * vectors, axis=-1, keepdims=True))
        x = length / config.cutoff
        # The factored form of the polynomial has no cancellation near the cutoff.
        series = 0.0
        for k in reversed(range(config.cutoff_power)):
            series = series * x + (k + 1) * (k + 2) / 2
        gap = 1.0 - x
        envelope = mx.where(x < 1.0, gap * gap * gap * series, 0.0)
        distance = length
        if config.agnesi_radii:
            radii = mx.array(config.agnesi_radii, dtype=dtype)[species]
            sums = radii[mx.maximum(pairs.first, 0)] + radii[mx.maximum(pairs.second, 0)]
            ratio = length / (0.5 * sums[:, None])
            # Positive exponents only, so that short distances do not overflow.
            rise = _AGNESI_A * ratio**_AGNESI_P / (1.0 + ratio ** (_AGNESI_P - _AGNESI_Q))
            distance = 1.0 / (1.0 + rise)
        frequencies = mx.array(self._bessel, dtype=dtype)
        bessel = math.sqrt(2.0 / config.cutoff) * mx.sin(frequencies * distance) / distance

        unit = vectors / length
        columns = [[mx.ones_like(length)], [mx.ones_like(length)], [mx.ones_like(length)]]
        for axis in range(3):
            for _ in range(config.l_max):
                columns[axis].append(columns[axis][-1] * unit[:, axis : axis + 1])
        monomials = mx.concatenate(
            [columns[0][a] * columns[1][b] * columns[2][c] for a, b, c in self._exponents.tolist()],
            axis=1,
        )
        return bessel * envelope, linear_fp32(monomials, mx.array(self._harmonics, dtype=dtype))

    def _density(
        self,
        weights: _Layer,
        features: mx.array,
        kinds: mx.array,
        basis: mx.array,
        harmonics: mx.array,
        pairs: PairList,
    ) -> mx.array:
        """Project the neighbors on harmonics and mix the channels, ``(A, D^2, C)``."""

        config = self.config
        # The radial network has no bias, so its output vanishes at the cutoff with ``basis``.
        radial = basis
        for index in range(len(config.radial_widths)):
            radial = _activate(_mix(radial, weights[f"radial.{index}"]))
        radial = _mix(radial, weights[f"radial.{len(config.radial_widths)}"])
        radial = radial.reshape(-1, config.l_max + 1, config.channels)
        sent = _mix(features, weights["up"])[:, None]
        density = self._neighbors(radial, sent, harmonics, pairs)
        mix = weights["mix"]
        blocks = [density[:, degree_slice(degree)] for degree in range(config.l_max + 1)]
        if mix.ndim == 4:
            mixed = [_mix_by_element(b, mix[:, d], kinds) for d, b in enumerate(blocks)]
        else:
            mixed = [_mix(block, mix[d]) for d, block in enumerate(blocks)]
        return mx.concatenate(mixed, axis=1)

    def _readout(
        self, parameters: Mapping[str, mx.array], layer: int, features: mx.array
    ) -> mx.array:
        output = _mix(features, parameters[f"readouts.{layer}.0.weight"])
        if layer == self.config.layers - 1:
            output = _mix(_activate(output), parameters[f"readouts.{layer}.1.weight"])
        return output[:, 0]


class _Layer:
    """Parameters of one layer by their short names."""

    def __init__(self, parameters: Mapping[str, mx.array], prefix: str) -> None:
        self._parameters, self._prefix = parameters, prefix

    def __getitem__(self, name: str) -> mx.array:
        return self._parameters[f"{self._prefix}{name}.weight"]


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
        Array with the shape of ``x``.
    """

    elements, _, inputs = weight.shape
    rows = mx.broadcast_to(x.reshape(-1, inputs), (elements, x.size // inputs, inputs))
    mixed = matmul_fp32(rows, weight.swapaxes(1, 2) / math.sqrt(elements * inputs))
    chosen = kinds.T.reshape(elements, len(x), *([1] * (x.ndim - 1)))
    return mx.sum(mixed.reshape(elements, *x.shape) * chosen, axis=0)


def _activate(x: mx.array) -> mx.array:
    return _SILU_SCALE * x * mx.sigmoid(x)


def parameter_shapes(config: MACEConfig) -> dict[str, tuple[int, ...]]:
    """Return the shape of every parameter. `MACEModel` explains the names.

    Args:
        config: Settings of the model.

    Returns:
        Mapping from names to shapes in a fixed order.
    """

    elements, channels, degrees = len(config.elements), config.channels, config.l_max + 1
    products = _InvariantProducts(config.l_max, config.correlation).count
    shapes: dict[str, tuple[int, ...]] = {"embedding.weight": (elements, channels)}
    for layer in range(config.layers):
        name = f"layers.{layer}."
        mix = (degrees, channels, channels)
        if layer > 0 or config.first_residual:
            shapes[name + "skip.weight"] = (elements, channels, channels)
        else:
            mix = (elements, *mix)
        shapes[name + "up.weight"] = (channels, channels)
        widths = (config.bessel_functions, *config.radial_widths, degrees * channels)
        for index, (inputs, outputs) in enumerate(zip(widths, widths[1:], strict=False)):
            shapes[f"{name}radial.{index}.weight"] = (outputs, inputs)
        shapes[name + "mix.weight"] = mix
        shapes[name + "product.weight"] = (elements, products, channels)
        shapes[name + "out.weight"] = (channels, channels)
        if layer < config.layers - 1:
            shapes[f"readouts.{layer}.0.weight"] = (1, channels)
        else:
            shapes[f"readouts.{layer}.0.weight"] = (config.readout_width, channels)
            shapes[f"readouts.{layer}.1.weight"] = (1, config.readout_width)
    return shapes


def _random_parameters(
    config: MACEConfig, shapes: Mapping[str, tuple[int, ...]], seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    parameters = {name: rng.standard_normal(shape) for name, shape in shapes.items()}
    # Products of one order share a unit of variance.
    orders = _InvariantProducts(config.l_max, config.correlation).orders
    counts = np.array([np.sum(orders == order) for order in orders])
    for layer in range(config.layers):
        parameters[f"layers.{layer}.product.weight"] /= counts[:, None]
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
            ValueError: If the model does not support an element.
        """

        numbers = np.array(atomic_numbers)
        if numbers.ndim != 1 or not numbers.size or not np.issubdtype(numbers.dtype, np.integer):
            raise ValueError("atomic_numbers must be a nonempty vector of integers")
        elements = np.array(model.elements)
        unsupported = sorted(set(numbers.tolist()) - set(model.elements))
        if unsupported:
            raise ValueError(f"the model does not support atomic numbers {unsupported}")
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


__all__ = ["MACE_CONVENTION", "MACEConfig", "MACEForceTerm", "MACEModel", "parameter_shapes"]
