"""A published standard MACE with scalar messages in NumPy, and its conversion to our parameters.

The equations and conventions were read in the upstream source. No upstream code or weights are
used here, and all weights are random. This version differs from `mlx_atomistic.mace` where
upstream does:

- Edge vectors point from the neighbor to the atom, and degree 1 is ``sqrt(3) (y, z, x)``.
- Products follow an ordered recursion. It couples the densities from left to right through all
  intermediate degrees, which gives 1, 4 and 23 paths for one to three densities up to degree 3.
- The constant of the activation is an estimate from samples.
- A first layer without the residual applies a common matrix and then one for the element.
- Matrices are stored input by output.

`PublishedMACE.convert` maps the weights to ours. Every step is linear in the weights that it
converts, so no published model of this form is out of reach. Positions can be complex, because a
step along the imaginary axis gives forces without a difference of close numbers.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import cache

import mlx.core as mx
import numpy as np

from mlx_atomistic._harmonics import degree_slice, harmonic_tables
from mlx_atomistic.mace import MACEConfig, _Products
from tests.helpers import mace_reference

SAMPLED_SILU_SCALE = 1.679177


def harmonics(unit, l_max):
    """Return the packed harmonics of a unit vector with all signs positive."""
    x, y, z = unit
    values = [1.0]
    values += [math.sqrt(3) * y, math.sqrt(3) * z, math.sqrt(3) * x]
    values += [
        math.sqrt(15) * x * y,
        math.sqrt(15) * y * z,
        math.sqrt(5) / 2 * (3 * z * z - 1),
        math.sqrt(15) * x * z,
        math.sqrt(15) / 2 * (x * x - y * y),
    ]
    values += [
        math.sqrt(35 / 8) * (3 * x * x * y - y**3),
        math.sqrt(105) * x * y * z,
        math.sqrt(21 / 8) * y * (5 * z * z - 1),
        math.sqrt(7) / 2 * (5 * z**3 - 3 * z),
        math.sqrt(21 / 8) * x * (5 * z * z - 1),
        math.sqrt(105) / 2 * (x * x - y * y) * z,
        math.sqrt(35 / 8) * (x**3 - 3 * x * y * y),
    ]
    return np.array(values[: (l_max + 1) ** 2])


def block(degree):
    return slice(degree**2, (degree + 1) ** 2)


def random_units(count, seed):
    points = np.random.default_rng(seed).normal(size=(count, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


@cache
def rotation_matrices():
    """Return the action of two random rotations on the harmonics of each degree up to 5."""
    points, result = random_units(40, 0), []
    exponents, table, _ = harmonic_tables(5)

    def higher(p):
        # Only partial results have these degrees, so the choice of their basis cancels.
        return np.prod(np.asarray(p) ** exponents, axis=1) @ table

    for seed in (1, 2):
        turn, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
        turn = turn * np.sign(np.linalg.det(turn))
        before = np.array([harmonics(p, 3) for p in points])
        after = np.array([harmonics(turn @ p, 3) for p in points])
        fits = [np.linalg.lstsq(before[:, block(d)], after[:, block(d)])[0].T for d in range(4)]
        before = np.array([higher(p) for p in points])
        after = np.array([higher(turn @ p) for p in points])
        for d in (4, 5):
            own = degree_slice(d)
            fits.append(np.linalg.lstsq(before[:, own], after[:, own])[0].T)
        result.append(fits)
    return result


@cache
def wigner(first, second, third):
    """Return the invariant tensor of three degrees with unit norm, also for an odd sum."""
    size = (2 * first + 1) * (2 * second + 1) * (2 * third + 1)
    rows = [
        np.kron(np.kron(turn[first], turn[second]), turn[third]) - np.eye(size)
        for turn in rotation_matrices()
    ]
    _, values, vectors = np.linalg.svd(np.concatenate(rows))
    assert values[-1] < 1e-12 and (size == 1 or values[-2] > 1e-3)
    tensor = vectors[-1]
    # Any fixed rule for the sign will do, because the conversion finds it from the tensors.
    tensor = tensor * np.sign(tensor @ np.random.default_rng(3).normal(size=size))
    return tensor.reshape(2 * first + 1, 2 * second + 1, 2 * third + 1)


@cache
def ordered_products(l_max, order, output=0):
    """Couple ``order`` densities from left to right to one degree of natural parity.

    Partial results have any degree and any parity that can still reach the output.

    Returns:
        Array of shape ``(paths, 2 output + 1, size, ...)`` with one axis for each density.
        Invariants have no axis for the output.
    """
    size = (l_max + 1) ** 2
    paths = [(d, (-1) ** d, np.eye(size)[block(d)]) for d in range(l_max + 1)]
    for step in range(1, order):
        longer, last = [], step == order - 1
        for (left, parity, tensor), right in itertools.product(paths, range(l_max + 1)):
            highest = left + right
            for degree in range(abs(left - right), highest + 1):
                # The last density has a degree up to l_max, so higher values never arrive.
                if degree > output + l_max or (last and degree != output):
                    continue
                joined = np.zeros((2 * degree + 1, *tensor.shape[1:], size))
                joined[..., block(right)] = math.sqrt(2 * degree + 1) * np.einsum(
                    "ijl,j...->i...l", wigner(degree, left, right), tensor
                )
                longer.append((degree, parity * (-1) ** right, joined))
        paths = longer
    wanted = output, (-1) ** output
    result = np.array([tensor for degree, parity, tensor in paths if (degree, parity) == wanted])
    return result if output else result[:, 0]


def contract(tensors, density):
    """Apply coupling tensors to the density of one atom, ``(paths, channels)``."""
    values = np.repeat(tensors[..., None], density.shape[1], axis=-1)
    for _ in range(tensors.ndim - 1):
        values = np.einsum("p...mc,mc->p...c", values, density)
    return values


def silu(x):
    return SAMPLED_SILU_SCALE * x / (1 + np.exp(-x))


@dataclass
class PublishedMACE:
    """A model of the published form with random weights."""

    config: MACEConfig
    seed: int = 0
    weights: dict = field(init=False)

    def __post_init__(self):
        config = self.config
        elements, channels, degrees = len(config.elements), config.channels, config.l_max + 1
        shapes = {"node_embedding": (elements, channels)}
        for t in range(config.layers):
            widths = (config.bessel_functions, *config.radial_widths, degrees * channels)
            shapes[f"{t}.linear_up"] = (channels, channels)
            for i, pair in enumerate(itertools.pairwise(widths)):
                shapes[f"{t}.conv_tp_weights.{i}"] = pair
            shapes[f"{t}.linear"] = (degrees, channels, channels)
            shapes[f"{t}.skip_tp"] = (channels, elements, channels)
            for order in range(1, config.correlation + 1):
                paths = len(ordered_products(config.l_max, order))
                shapes[f"{t}.product.{order}"] = (elements, paths, channels)
            shapes[f"{t}.product.linear"] = (channels, channels)
            shapes[f"{t}.readout"] = (channels, 1)
        if not config.first_residual:
            shapes["0.skip_tp"] = (degrees, channels, elements, channels)
        shapes[f"{config.layers - 1}.readout"] = (channels, config.readout_width)
        shapes["last_readout"] = (config.readout_width, 1)
        rng = np.random.default_rng(self.seed)
        self.weights = {name: rng.normal(size=shape) for name, shape in shapes.items()}

    def linear(self, name, x):
        return x @ self.weights[name] / math.sqrt(x.shape[-1])

    def radial_basis(self, distance, first, second):
        config, p = self.config, self.config.cutoff_power
        x = distance / config.cutoff
        envelope = (
            1
            - (p + 1) * (p + 2) / 2 * x**p
            + p * (p + 2) * x ** (p + 1)
            - p * (p + 1) / 2 * x ** (p + 2)
        )
        if config.agnesi_radii:
            s = distance / (0.5 * (config.agnesi_radii[first] + config.agnesi_radii[second]))
            distance = 1 / (1 + 1.0805 * s**0.9183 / (1 + s ** (0.9183 - 4.5791)))
        n = np.arange(1, config.bessel_functions + 1)
        waves = np.sin(n * np.pi / config.cutoff * distance)
        return math.sqrt(2 / config.cutoff) * waves / distance * envelope

    def products(self, layer, element, density):
        """Return the message of one atom before the last linear map."""
        total = 0
        for order in range(1, self.config.correlation + 1):
            values = contract(ordered_products(self.config.l_max, order), density)
            total = total + np.sum(self.weights[f"{layer}.product.{order}"][element] * values, 0)
        return total

    def atomic_energies(self, numbers, positions, cell):
        """Return the energies without the reference energies in eV."""
        config = self.config
        species = [config.elements.index(int(z)) for z in numbers]
        elements, channels = len(config.elements), config.channels
        edges = []
        for shift in itertools.product(range(-2, 3), repeat=3):
            if cell is None and any(shift):
                continue
            offset = 0 if cell is None else np.array(shift) @ cell
            for sender, receiver in itertools.product(range(len(species)), repeat=2):
                vector = positions[receiver] - (positions[sender] + offset)
                distance = np.sqrt(np.sum(vector * vector))
                if (sender != receiver or any(shift)) and distance.real < config.cutoff:
                    basis = self.radial_basis(distance, species[sender], species[receiver])
                    angular = harmonics(vector / distance, config.l_max)
                    edges.append((sender, receiver, basis, angular))
        features = self.weights["node_embedding"][species] / math.sqrt(elements)
        total = 0
        for t in range(config.layers):
            sent = self.linear(f"{t}.linear_up", features)
            density = np.zeros((len(species), (config.l_max + 1) ** 2, channels), complex)
            for sender, receiver, value, angular in edges:
                for i in range(len(config.radial_widths)):
                    value = silu(self.linear(f"{t}.conv_tp_weights.{i}", value))
                value = self.linear(f"{t}.conv_tp_weights.{len(config.radial_widths)}", value)
                value = value.reshape(config.l_max + 1, channels)
                for d in range(config.l_max + 1):
                    part = angular[block(d)][:, None] * (value[d] * sent[sender])
                    density[receiver, block(d)] += part
            new = np.zeros((len(species), channels), complex)
            residual = t > 0 or config.first_residual
            skip = self.weights[f"{t}.skip_tp"] / math.sqrt(elements * channels)
            for i, z in enumerate(species):
                mixed = np.zeros_like(density[i])
                for d in range(config.l_max + 1):
                    part = density[i, block(d)] @ self.weights[f"{t}.linear"][d]
                    part = part / math.sqrt(channels) / config.mean_neighbors
                    mixed[block(d)] = part if residual else part @ skip[d][:, z]
                new[i] = self.linear(f"{t}.product.linear", self.products(t, z, mixed))
                if residual:
                    new[i] += features[i] @ skip[:, z]
            features = new
            value = self.linear(f"{t}.readout", features)
            if t == config.layers - 1:
                value = self.linear("last_readout", silu(value))
            total = total + value[:, 0]
        return config.scale * total + config.shift

    def energies_and_forces(self, numbers, positions, cell):
        """Return real energies and forces from a step along the imaginary axis."""
        forces = np.zeros_like(positions)
        for index in np.ndindex(positions.shape):
            moved = positions.astype(complex)
            moved[index] += 1e-30j
            forces[index] = -np.sum(self.atomic_energies(numbers, moved, cell)).imag / 1e-30
        return self.atomic_energies(numbers, positions + 0j, cell).real, forces

    def convert(self):
        """Return our parameters for the same energy."""
        config, weights = self.config, self.weights
        activation = SAMPLED_SILU_SCALE / mace_reference.SILU_SCALE
        last = config.layers - 1
        result = {"embedding.weight": weights["node_embedding"]}
        orders = range(1, config.correlation + 1)
        table = np.concatenate([product_map(config.l_max, order) for order in orders])
        table = table[:, : _Products(config.l_max, config.correlation).count]
        for t in range(config.layers):
            name = f"layers.{t}."
            result[name + "up.weight"] = weights[f"{t}.linear_up"].T
            for i in range(len(config.radial_widths) + 1):
                # The scale of an activation moves into the next matrix.
                scale = activation if i else 1.0
                result[f"{name}radial.{i}.weight"] = scale * weights[f"{t}.conv_tp_weights.{i}"].T
            mix = weights[f"{t}.linear"].swapaxes(1, 2)
            if t == 0 and not config.first_residual:
                skip = weights["0.skip_tp"].transpose(2, 0, 3, 1)
                result[name + "mix.weight"] = skip @ mix / math.sqrt(config.channels)
            else:
                result[name + "mix.weight"] = mix
                result[name + "skip.weight"] = weights[f"{t}.skip_tp"].transpose(1, 2, 0)
            ordered = np.concatenate([weights[f"{t}.product.{n}"] for n in orders], axis=1)
            result[name + "product.weight"] = np.einsum("pk,zpc->zkc", table, ordered)
            result[name + "out.weight"] = weights[f"{t}.product.linear"].T
            result[f"readouts.{t}.0.weight"] = weights[f"{t}.readout"].T
        result[f"readouts.{last}.1.weight"] = activation * weights["last_readout"].T
        return result


@cache
def product_map(l_max, order):
    """Express the ordered products of one order in all of our products.

    Returns:
        Matrix ``M`` with one row for each path, so that ``ordered = M ours``.
    """
    size = (l_max + 1) ** 2
    units = random_units(60, 5)
    ours = np.array([np.concatenate(mace_reference.harmonics(u, l_max)) for u in units])
    # Their direction is the opposite of ours.
    theirs = np.array([harmonics(-u, l_max) for u in units])
    change = np.linalg.lstsq(ours, theirs)[0].T
    density = np.random.default_rng(6).normal(size=(60, size, 1))
    basis = _Products(l_max, 3)
    chosen = basis.orders == order
    values = np.array(basis(mx.array(density, dtype=mx.float64)))[:, chosen, 0]
    tensors = ordered_products(l_max, order)
    expected = np.array([contract(tensors, change @ sample)[:, 0] for sample in density])
    fit, *_ = np.linalg.lstsq(values, expected)
    error = np.abs(values @ fit - expected).max()
    assert error < 1e-12 * np.abs(expected).max(), "our products do not span the ordered ones"
    table = np.zeros((len(tensors), len(chosen)))
    table[:, chosen] = fit.T
    return table
