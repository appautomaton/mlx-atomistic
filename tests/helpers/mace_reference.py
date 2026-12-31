"""Separate NumPy FP64 implementation of MACE with plain loops.

It shares no table and no function with `mlx_atomistic.mace`. Harmonics are written out by hand,
and couplings come from a numerical integral over the sphere. Every directed edge is evaluated on
its own, and each layer follows the equations without any reordering.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

SILU_SCALE = 1.6765324703310907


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


def agnesi(distance, radius):
    """Published transform of the distance for half the sum of two covalent radii."""
    a, p, q = 1.0805, 4.5791, 0.9183
    s = distance / radius
    return 1 / (1 + a * s**q / (1 + s ** (q - p)))


def silu(x):
    return SILU_SCALE * x / (1 + np.exp(-x))


def radial_basis(distance, cutoff, count, power, transformed=None):
    """Bessel functions of the distance or its transform, times the expanded cutoff polynomial."""
    if distance >= cutoff:
        return np.zeros(count)
    x, p = distance / cutoff, power
    envelope = (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )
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
        degrees = range(config.l_max + 1)
        self.triples = {
            degrees_: triple_coupling(*degrees_)
            for degrees_ in itertools.combinations_with_replacement(degrees, 3)
            if sum(degrees_) % 2 == 0 and degrees_[2] <= degrees_[0] + degrees_[1]
        }

    def basis(self, first, second, distance):
        """Return the Bessel functions of one edge between two elements."""
        config, transformed = self.config, None
        if config.agnesi_radii:
            radii = config.agnesi_radii
            transformed = agnesi(distance, (radii[first] + radii[second]) / 2)
        return radial_basis(
            distance, config.cutoff, config.bessel_functions, config.cutoff_power, transformed
        )

    def radial(self, layer, value):
        """Return the radial functions of one edge, ``(degrees, channels)``."""
        config = self.config
        count = len(config.radial_widths)
        for index in range(count + 1):
            weight = self.weights[f"layers.{layer}.radial.{index}.weight"]
            value = weight @ value / math.sqrt(weight.shape[1])
            if index < count:
                value = silu(value)
        return value.reshape(config.l_max + 1, config.channels)

    def density(self, layer, species, features, edges):
        """Return one array ``(atoms, orders, channels)`` for each degree."""
        config = self.config
        channels, atoms = config.channels, len(features)
        up = self.weights[f"layers.{layer}.up.weight"]
        mix = self.weights[f"layers.{layer}.mix.weight"]
        raw = [np.zeros((atoms, 2 * d + 1, channels)) for d in range(config.l_max + 1)]
        for i, j, vector in edges:
            sent = up @ features[j] / math.sqrt(channels)
            distance = np.linalg.norm(vector)
            radial = self.radial(layer, self.basis(species[i], species[j], distance))
            for degree, values in enumerate(harmonics(vector, config.l_max)):
                for m, value in enumerate(values):
                    raw[degree][i, m] += radial[degree] * sent * value
        mixed = [np.zeros_like(block) for block in raw]
        for degree, block in enumerate(raw):
            for i, m in np.ndindex(block.shape[:2]):
                if layer == 0 and not config.first_residual:
                    matrix = mix[species[i], degree] / math.sqrt(len(config.elements))
                else:
                    matrix = mix[degree]
                mixed[degree][i, m] = matrix @ block[i, m] / math.sqrt(channels)
        return mixed

    def products(self, density):
        """Return the invariants of one atom, ``(products, channels)``."""
        config = self.config
        values = [density[0][0]]
        if config.correlation > 1:
            for degree in range(config.l_max + 1):
                values.append(np.sum(density[degree] ** 2, axis=0) / math.sqrt(2 * degree + 1))
        if config.correlation > 2:
            for (a, b, c), tensor in self.triples.items():
                total = np.zeros(config.channels)
                for m1, m2, m3 in np.ndindex(tensor.shape):
                    total += tensor[m1, m2, m3] * density[a][m1] * density[b][m2] * density[c][m3]
                values.append(total)
        return np.array(values)

    def atomic_energies(self, species, edges):
        config, weights = self.config, self.weights
        elements, channels = len(config.elements), config.channels
        features = np.array([weights["embedding.weight"][z] for z in species])
        features = features / math.sqrt(elements)
        total = np.zeros(len(species))
        for layer in range(config.layers):
            density = self.density(layer, species, features, edges)
            density = [block / config.mean_neighbors for block in density]
            new = np.zeros_like(features)
            for atom, z in enumerate(species):
                products = self.products([d[atom] for d in density])
                message = np.sum(weights[f"layers.{layer}.product.weight"][z] * products, axis=0)
                new[atom] = weights[f"layers.{layer}.out.weight"] @ message / math.sqrt(channels)
                if layer > 0 or config.first_residual:
                    skip = weights[f"layers.{layer}.skip.weight"][z]
                    new[atom] += skip @ features[atom] / math.sqrt(channels * elements)
            features = new
            for atom in range(len(species)):
                total[atom] += self.readout(layer, features[atom])
        return config.scale * total + config.shift

    def readout(self, layer, features):
        weight = self.weights[f"readouts.{layer}.0.weight"]
        value = weight @ features / math.sqrt(weight.shape[1])
        if layer == self.config.layers - 1:
            weight = self.weights[f"readouts.{layer}.1.weight"]
            value = weight @ silu(value) / math.sqrt(weight.shape[1])
        return value[0]

    def structure_energies(self, numbers, positions, cell=None, pbc=(True, True, True)):
        species = [self.config.elements.index(int(z)) for z in numbers]
        return self.atomic_energies(
            species, directed_edges(positions, cell, pbc, self.config.cutoff)
        )
