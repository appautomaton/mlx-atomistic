"""Separate NumPy FP64 implementation of MACE with plain loops.

It shares no table and no function with `mlx_atomistic.mace`. Harmonics are written out by hand,
and couplings come from a numerical integral over the sphere. Every directed edge is evaluated on
its own, and each layer follows the equations without any reordering.
"""

from __future__ import annotations

import itertools
import math
from functools import cache

import numpy as np

SILU_SCALE = 1.6765324703310907
GATE_SCALE = 1.8462285453386054
# Products of three densities by output degree. The first two couple to the third number, and the
# result couples with the last one.
TRIPLES = {
    0: ["0000", "1100", "2200", "3300", "1211", "2311", "2222", "3322"],
    1: ["0110", "1210", "2310", "1101", "1123", "2201", "2221", "3301", "3321", "2312", "2223"]
    + ["3323"],
    2: ["0220", "1120", "1320", "2220", "3320", "1102", "1122", "2311", "1213", "1322", "2202"]
    + ["3302", "2313", "3322"],
}


def harmonics(vector, l_max):
    """Return one array per degree. The squares of degree ``l`` sum to ``2 l + 1``."""
    x, y, z = np.asarray(vector) / np.linalg.norm(vector)
    degrees = [
        [1.0],
        [math.sqrt(3) * y, math.sqrt(3) * z, -math.sqrt(3) * x],
        [
            -math.sqrt(15) * x * y,
            math.sqrt(15) * y * z,
            math.sqrt(5) / 2 * (3 * z * z - 1),
            -math.sqrt(15) * x * z,
            math.sqrt(15) / 2 * (x * x - y * y),
        ],
        [
            math.sqrt(35 / 8) * (3 * x * x * y - y**3),
            -math.sqrt(105) * x * y * z,
            math.sqrt(21 / 8) * y * (5 * z * z - 1),
            math.sqrt(7) / 2 * (5 * z**3 - 3 * z),
            -math.sqrt(21 / 8) * x * (5 * z * z - 1),
            math.sqrt(105) / 2 * (x * x - y * y) * z,
            -math.sqrt(35 / 8) * (x**3 - 3 * x * y * y),
        ],
    ]
    return [np.array(values) for values in degrees[: l_max + 1]]


def sphere_points():
    """Return points and weights that integrate polynomials up to degree 15 exactly."""
    nodes, weights = np.polynomial.legendre.leggauss(8)
    angles = 2 * np.pi * np.arange(16) / 16
    points = [
        (math.sqrt(1 - z * z) * math.cos(a), math.sqrt(1 - z * z) * math.sin(a), z)
        for z in nodes
        for a in angles
    ]
    return np.array(points), np.repeat(weights / 32, 16)


def triple_coupling(first, second, third):
    """Integrate three harmonics and scale the tensor to unit norm."""
    points, weights = sphere_points()
    values = [harmonics(point, 3) for point in points]
    tensor = np.zeros((2 * first + 1, 2 * second + 1, 2 * third + 1))
    for weight, value in zip(weights, values, strict=True):
        tensor += weight * np.multiply.outer(
            np.multiply.outer(value[first], value[second]), value[third]
        )
    return tensor / np.linalg.norm(tensor)


def allowed(*degrees):
    """Return whether three harmonics have an integral that is not zero for all orders."""
    return sum(degrees) % 2 == 0 and 2 * max(degrees) <= sum(degrees)


@cache
def combine(output, first, second):
    """Return the coupling of two degrees to a third with a unit norm for each component."""
    return math.sqrt(2 * output + 1) * triple_coupling(output, first, second)


def agnesi(distance, radius):
    """Published transform of the distance for half the sum of two covalent radii."""
    a, p, q = 1.0805, 4.5791, 0.9183
    s = distance / radius
    return 1 / (1 + a * s**q / (1 + s ** (q - p)))


def silu(x):
    return SILU_SCALE * x / (1 + np.exp(-x))


def cutoff_polynomial(distance, cutoff, power):
    """Expanded cutoff polynomial."""
    if distance >= cutoff:
        return 0.0
    x, p = distance / cutoff, power
    return (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )


def repulsion(first, second, distance, reach, power):
    """Screened Coulomb repulsion of two nuclei with their atomic numbers in eV."""
    length = 0.4543 * 0.529 / (first**0.3 + second**0.3)
    terms = [(0.1818, 3.2), (0.5099, 0.9423), (0.2802, 0.4028), (0.02817, 0.2016)]
    screening = sum(c * math.exp(-e * distance / length) for c, e in terms)
    value = 14.3996 * first * second / distance * screening
    return value * cutoff_polynomial(distance, reach, power)


def radial_basis(distance, cutoff, count, power, transformed=None, bare=False):
    """Bessel functions of the distance or its transform, times the cutoff unless ``bare``."""
    envelope = 1.0 if bare else cutoff_polynomial(distance, cutoff, power)
    d = distance if transformed is None else transformed
    return np.array(
        [
            math.sqrt(2 / cutoff) * math.sin(n * math.pi * d / cutoff) / d * envelope
            for n in range(1, count + 1)
        ]
    )


def directed_edges(positions, cell, pbc, cutoff):
    """List ``(i, j, x_j - x_i + shift)`` for all images by brute force."""
    positions = np.asarray(positions, dtype=float)
    reach = [0, 0, 0]
    if cell is not None:
        spacing = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
        reach = [int(np.ceil(cutoff / s)) + 1 for s in spacing] * np.array(pbc)
    edges = []
    for shift in itertools.product(*(range(-n, n + 1) for n in reach)):
        offset = np.zeros(3) if cell is None else np.array(shift, float) @ cell
        for i, j in itertools.product(range(len(positions)), repeat=2):
            vector = positions[j] - positions[i] + offset
            if (i != j or any(shift)) and vector @ vector < cutoff**2:
                edges.append((i, j, vector))
    return edges


class ReferenceMACE:
    """Atomic energies of one model for one structure."""

    def __init__(self, config, parameters):
        self.config = config
        self.weights = {name: np.array(value, dtype=float) for name, value in parameters.items()}

    def matrix(self, name, degree, axis=0):
        """Return the matrix of one degree. The axis of the degrees can be absent."""
        weight = self.weights[name]
        return weight if weight.ndim == axis + 2 else weight.take(degree, axis)

    def network(self, name, depth, value):
        """Apply biases, layer norms and SiLU without its constant to the values of one edge."""
        weights = self.weights
        for index in range(depth + 1):
            part = f"{name}.{index}."
            value = weights[part + "weight"] @ value + weights[part + "bias"]
            if index < depth:
                value = (value - np.mean(value)) / math.sqrt(np.var(value) + 1e-5)
                value = weights[part + "norm.weight"] * value + weights[part + "norm.bias"]
                value = value / (1 + np.exp(-value))
        return value

    def gated_density(self, layer, species, features, edges):
        """Return the densities of a nonlinear interaction, ``(atoms, orders, channels)``."""
        config, weights, name = self.config, self.weights, f"layers.{layer}."
        channels, atoms, l_max = config.channels, len(features[0]), config.l_max
        given, elements = len(features) - 1, len(config.elements)
        paths = [p for p in itertools.product(range(l_max + 1), repeat=3) if p[1] <= given]
        paths = sorted(p for p in paths if allowed(*p))
        up = [self.matrix(name + "up.weight", d) for d in range(given + 1)]
        sent = [block @ up[d].T / math.sqrt(channels) for d, block in enumerate(features)]
        width = sent[0].shape[-1]
        raw = [np.zeros((atoms, 2 * path[0] + 1, width)) for path in paths]
        near = np.zeros(atoms)
        for i, j, vector in edges:
            distance = np.linalg.norm(vector)
            sender, receiver = np.eye(elements)[species[j]], np.eye(elements)[species[i]]
            bessel = self.basis(species[i], species[j], distance, bare=True)
            inputs = np.concatenate([bessel, sender, receiver])
            gap = cutoff_polynomial(distance, config.cutoff, config.cutoff_power)
            radial = gap * self.network(name + "radial", len(config.radial_widths), inputs)
            near[i] += gap * math.tanh(self.network(name + "density", 1, inputs)[0] ** 2)
            angular = harmonics(vector, l_max)
            for p, (output, feature, degree) in enumerate(paths):
                tensor = combine(output, feature, degree)
                part = np.einsum("mab,ac,b->mc", tensor, sent[feature][j], angular[degree])
                raw[p][i] += radial[p * width : (p + 1) * width] * part
        constant, factor = weights[name + "divisor.weight"]
        result = [np.zeros((atoms, 2 * degree + 1, channels)) for degree in range(l_max + 1)]
        scalars = [p for p, path in enumerate(paths) if path[0] == 0]
        own = [self.matrix(name + "own.weight", d) for d in range(given + 1)]
        for i in range(atoms):
            divisor = constant + factor * near[i]
            for degree in range(l_max + 1):
                ends = [p for p, path in enumerate(paths) if path[0] == degree]
                value = np.zeros((2 * degree + 1, channels))
                for p in ends:
                    matrix = weights[name + "mix.weight"][p]
                    value += raw[p][i] @ matrix.T / math.sqrt(len(ends) * width) / divisor
                if degree <= given:
                    value += sent[degree][i] @ own[degree].T / math.sqrt(width)
                if degree == 0:
                    value = silu(value)
                else:
                    gate = weights[name + "own_gate.weight"][degree - 1] @ sent[0][i, 0]
                    gate = gate / math.sqrt(width)
                    for position, p in enumerate(scalars):
                        matrix = weights[name + "gate.weight"][degree - 1, position]
                        scale = math.sqrt(len(scalars) * width) * divisor
                        gate = gate + matrix @ raw[p][i, 0] / scale
                    value = value * GATE_SCALE / (1 + np.exp(-gate))
                remix = weights[name + "remix.weight"][degree]
                result[degree][i] = value @ remix.T / math.sqrt(channels)
        return result

    def basis(self, first, second, distance, bare=False):
        """Return the Bessel functions of one edge between two elements."""
        config, transformed = self.config, None
        if config.agnesi_radii:
            radii = config.agnesi_radii
            transformed = agnesi(distance, (radii[first] + radii[second]) / 2)
        count, power = config.bessel_functions, config.cutoff_power
        return radial_basis(distance, config.cutoff, count, power, transformed, bare)

    def radial(self, layer, value):
        """Return the radial functions of one edge, ``(paths, channels)``."""
        config = self.config
        count = len(config.radial_widths)
        for index in range(count + 1):
            weight = self.weights[f"layers.{layer}.radial.{index}.weight"]
            value = weight @ value / math.sqrt(weight.shape[1])
            if index < count:
                value = silu(value)
        edge = self.weights[f"layers.{layer}.up.weight"].shape[-2]
        return value.reshape(-1, edge)

    def density(self, layer, species, features, edges):
        """Return one array ``(atoms, orders, channels)`` for each degree.

        ``features`` holds one array of the same layout for each degree of the features.
        """
        config = self.config
        channels, atoms = config.channels, len(features[0])
        mix = self.weights[f"layers.{layer}.mix.weight"]
        degrees = range(config.l_max + 1)
        paths = [p for p in itertools.product(degrees, range(len(features)), degrees)]
        paths = sorted(p for p in paths if allowed(*p))
        edge = mix.shape[-1]
        raw = [np.zeros((atoms, 2 * path[0] + 1, edge)) for path in paths]
        for i, j, vector in edges:
            distance = np.linalg.norm(vector)
            radial = self.radial(layer, self.basis(species[i], species[j], distance))
            angular = harmonics(vector, config.l_max)
            for p, (output, given, degree) in enumerate(paths):
                up = self.matrix(f"layers.{layer}.up.weight", given)
                sent = [up @ row / math.sqrt(channels) for row in features[given][j]]
                tensor = combine(output, given, degree)
                for m, a, b in np.argwhere(np.abs(tensor) > 1e-12):
                    raw[p][i, m] += tensor[m, a, b] * radial[p] * sent[a] * angular[degree][b]
        mixed = [np.zeros((atoms, 2 * degree + 1, channels)) for degree in degrees]
        for p, (output, *_) in enumerate(paths):
            inputs = edge * sum(path[0] == output for path in paths)
            for i, m in np.ndindex(raw[p].shape[:2]):
                if layer == 0 and not config.first_residual:
                    matrix = mix[species[i], p] / math.sqrt(len(config.elements))
                else:
                    matrix = mix[p]
                mixed[output][i, m] += matrix @ raw[p][i, m] / math.sqrt(inputs)
        return mixed

    def products(self, density, output=0):
        """Return the products of one atom with one output degree, ``(K, orders, channels)``."""
        config = self.config

        def couple(degree, first, second, left, right):
            tensor = combine(degree, first, second)
            result = np.zeros((2 * degree + 1, config.channels))
            for m, i, j in np.ndindex(tensor.shape):
                result[m] += tensor[m, i, j] * left[i] * right[j]
            return result

        values, degrees = [density[output]], range(config.l_max + 1)
        if config.correlation > 1:
            for a, b in itertools.combinations_with_replacement(degrees, 2):
                if allowed(output, a, b):
                    values.append(couple(output, a, b, density[a], density[b]))
        if config.correlation > 2:
            for a, b, partial, c in (map(int, path) for path in TRIPLES[output]):
                if max(a, b, c) <= config.l_max:
                    pair = couple(partial, a, b, density[a], density[b])
                    values.append(couple(output, c, partial, density[c], pair))
        return np.array(values)

    def atomic_energies(self, species, edges):
        config, weights = self.config, self.weights
        elements, channels = len(config.elements), config.channels
        features = np.array([weights["embedding.weight"][z] for z in species])
        features = [features[:, None] / math.sqrt(elements)]
        total = np.zeros(len(species))
        for layer in range(config.layers):
            if config.nonlinear:
                density = self.gated_density(layer, species, features, edges)
            else:
                density = self.density(layer, species, features, edges)
                density = [block / config.mean_neighbors for block in density]
            highest = config.message_degree if layer < config.layers - 1 else 0
            new = [np.zeros((len(species), 2 * d + 1, channels)) for d in range(highest + 1)]
            for atom, z in enumerate(species):
                used = 0
                for degree in range(highest + 1):
                    products = self.products([d[atom] for d in density], degree)
                    row = 0 if config.shared_product else z
                    table = weights[f"layers.{layer}.product.weight"][row, used:][: len(products)]
                    used += len(products)
                    message = np.sum(table[:, None] * products, axis=0)
                    out = self.matrix(f"layers.{layer}.out.weight", degree)
                    new[degree][atom] = message @ out.T / math.sqrt(channels)
                    if degree < len(features) and config.nonlinear:
                        skip = self.matrix(f"layers.{layer}.skip.weight", degree)
                        new[degree][atom] += features[degree][atom] @ skip.T / math.sqrt(channels)
                    elif degree < len(features) and (layer > 0 or config.first_residual):
                        skip = self.matrix(f"layers.{layer}.skip.weight", degree, axis=1)[z]
                        old = features[degree][atom] @ skip.T
                        new[degree][atom] += old / math.sqrt(channels * elements)
            features = new
            for atom in range(len(species)):
                total[atom] += self.readout(layer, features[0][atom, 0])
        total = config.scale * total + config.shift
        if config.repulsion_radii:
            for i, j, vector in edges:
                kinds = species[i], species[j]
                charges = [config.elements[z] for z in kinds]
                reach = sum(config.repulsion_radii[z] for z in kinds)
                distance = np.linalg.norm(vector)
                value = repulsion(*charges, distance, reach, config.cutoff_power)
                total[i] += 0.5 * config.repulsion_scale * value
        return total

    def readout(self, layer, features):
        weight = self.weights[f"readouts.{layer}.0.weight"]
        value = weight @ features / math.sqrt(weight.shape[1])
        if layer == self.config.layers - 1:
            for index in range(1, {"linear": 1, "mlp": 2, "deep": 3}[self.config.readout]):
                weight = self.weights[f"readouts.{layer}.{index}.weight"]
                value = weight @ silu(value) / math.sqrt(weight.shape[1])
                if self.config.readout == "deep":
                    value = value + self.weights[f"readouts.{layer}.{index}.bias"]
        return value[0]

    def structure_energies(self, numbers, positions, cell=None, pbc=(True, True, True)):
        species = [self.config.elements.index(int(z)) for z in numbers]
        return self.atomic_energies(
            species, directed_edges(positions, cell, pbc, self.config.cutoff)
        )
