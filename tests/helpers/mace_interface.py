"""The MACE network of this package in NumPy, written from its documented interface alone.

The importer of upstream models has to give parameters for the network that the class docstring of
`MACEModel` describes. This version follows that description literally and shares no code with the
network, so it also checks the description. Couplings are integrals by quadrature. Positions can be
complex, as in `mace_source_form`.
"""

import itertools
import math
from functools import cache

import numpy as np

SILU_SCALE = 1.6765324703310907
# Products of two and three densities for each output degree. A product (a, b, j, c) couples the
# first two densities to degree j and the result with the third one.
PAIRS = {
    0: [(0, 0), (1, 1), (2, 2), (3, 3)],
    1: [(0, 1), (1, 2), (2, 3)],
    2: [(0, 2), (1, 1), (1, 3), (2, 2), (3, 3)],
}
TRIPLES = {
    0: ["0000", "1100", "2200", "3300", "1211", "2311", "2222", "3322"],
    1: [
        "0110",
        "1210",
        "2310",
        "1101",
        "1123",
        "2201",
        "2221",
        "3301",
        "3321",
        "2312",
        "2223",
        "3323",
    ],
    2: [
        "0220",
        "1120",
        "1320",
        "2220",
        "3320",
        "1102",
        "1122",
        "2311",
        "1213",
        "1322",
        "2202",
        "3302",
        "2313",
        "3322",
    ],
}


def harmonics(unit, l_max):
    """Return the table of the interface for a unit vector from the atom to its neighbor."""
    x, y, z = unit
    r15, r21, r35 = math.sqrt(15), math.sqrt(21 / 8), math.sqrt(35 / 8)
    values = [
        1.0,
        *(math.sqrt(3) * np.array([y, z, -x])),
        -r15 * x * y,
        r15 * y * z,
        math.sqrt(5) / 2 * (3 * z * z - 1),
        -r15 * x * z,
        r15 / 2 * (x * x - y * y),
        r35 * (3 * x * x * y - y**3),
        -math.sqrt(105) * x * y * z,
        r21 * y * (5 * z * z - 1),
        math.sqrt(7) / 2 * (5 * z**3 - 3 * z),
        -r21 * x * (5 * z * z - 1),
        math.sqrt(105) / 2 * (x * x - y * y) * z,
        -r35 * (x**3 - 3 * x * y * y),
    ]
    return np.array(values[: (l_max + 1) ** 2])


def block(degree):
    return slice(degree**2, (degree + 1) ** 2)


@cache
def projection(degree, first, second):
    """Integrate three harmonics, with a unit sum of squares for each component of the result."""
    heights, weights = np.polynomial.legendre.leggauss(8)
    angles = 2 * np.pi * np.arange(16) / 16
    total = 0
    for z, weight in zip(heights, weights, strict=True):
        for angle in angles:
            radius = math.sqrt(1 - z * z)
            values = harmonics((radius * math.cos(angle), radius * math.sin(angle), z), 3)
            parts = (values[block(d)] for d in (degree, first, second))
            total = total + weight * np.einsum("i,j,k->ijk", *parts)
    return total * math.sqrt((2 * degree + 1) / np.sum(total**2))


def paths(l_max, highest):
    """List the degrees of density, feature and harmonic in the order of ``mix``."""
    degrees = range(l_max + 1)
    return [
        (degree, f, h)
        for degree, f, h in itertools.product(degrees, range(highest + 1), degrees)
        if (degree + f + h) % 2 == 0 and abs(f - h) <= degree <= f + h
    ]


class Products:
    """Stand-in for ``mace._Products`` with the same call and attributes."""

    def __init__(self, l_max, correlation, highest):
        self._listed = []
        for degree in range(highest + 1):
            self._listed.append((degree, (degree,)))
            if correlation > 1:
                self._listed += [(degree, p) for p in PAIRS[degree] if max(p) <= l_max]
            if correlation > 2:
                triples = [tuple(map(int, t)) for t in TRIPLES[degree]]
                self._listed += [(degree, t) for t in triples if max(t[0], t[1], t[3]) <= l_max]
        self.degrees = np.array([degree for degree, _ in self._listed])
        self.orders = np.array([min(len(entry), 3) for _, entry in self._listed])

    def __call__(self, density):
        density = np.asarray(density)
        results = []
        for degree, (a, *others) in self._listed:
            value = density[:, block(a)]
            if others:
                b, middle, c = (*others, None, None)[:3]
                inner = degree if middle is None else middle
                tensor = projection(inner, a, b)
                value = np.einsum("mij,nic,njc->nmc", tensor, value, density[:, block(b)])
                if c is not None:
                    tensor = projection(degree, c, middle)
                    value = np.einsum("mkq,nkc,nqc->nmc", tensor, density[:, block(c)], value)
            results.append(value)
        return np.concatenate(results, axis=1)


def _silu(x):
    return SILU_SCALE * x / (1 + np.exp(-x))


def _by_degree(weight, degrees):
    """Add the axis for the degree that is absent for scalar features."""
    return weight if degrees > 1 else weight[..., None, :, :]


def atom_energies(settings, parameters, numbers, positions, edges, cell):
    """Return the complete energy of each atom.

    Args:
        settings: Settings by the names of `MACEConfig`.
        parameters: Parameters by the names of `MACEModel`.
        numbers: Atomic numbers.
        positions: Positions, real or complex.
        edges: Atoms, neighbors and the cell shifts of the neighbors.
        cell: Lattice vectors in rows.
    """
    s = {"message_degree": 0, "agnesi_radii": (), **settings}
    l_max, channels, layers = s["l_max"], s["channels"], s["layers"]
    species = [s["elements"].index(number) for number in numbers]
    count, elements = len(species), len(s["elements"])
    atoms, neighbors, shifts = edges
    vectors = positions[neighbors] + shifts @ cell - positions[atoms]
    distance = np.sqrt(np.sum(vectors**2, axis=1))
    angular = np.array([harmonics(v / d, l_max) for v, d in zip(vectors, distance, strict=True)])
    x, p = distance / s["cutoff"], s["cutoff_power"]
    envelope = (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )
    if s["agnesi_radii"]:
        radii = np.array(s["agnesi_radii"])[species]
        ratio = distance / (0.5 * (radii[atoms] + radii[neighbors]))
        distance = 1 / (1 + 1.0805 * ratio**0.9183 / (1 + ratio ** (0.9183 - 4.5791)))
    waves = np.sin(
        np.outer(distance, np.arange(1, s["bessel_functions"] + 1) * np.pi / s["cutoff"])
    )
    basis = math.sqrt(2 / s["cutoff"]) * waves / distance[:, None] * envelope[:, None]

    features = parameters["embedding.weight"][species][:, None] / math.sqrt(elements)
    total = np.zeros(count, complex)
    for t in range(layers):
        weights = {k: parameters[f"layers.{t}.{k}.weight"] for k in ("up", "mix", "product", "out")}
        before = s["message_degree"] if t else 0
        after = s["message_degree"] if t < layers - 1 else 0
        up = _by_degree(weights["up"], before + 1)
        sent = np.concatenate(
            [features[:, block(d)] @ up[d].T for d in range(before + 1)], axis=1
        ) / math.sqrt(channels)
        radial = basis
        for i in range(len(s["radial_widths"]) + 1):
            matrix = parameters[f"layers.{t}.radial.{i}.weight"]
            radial = (_silu(radial) if i else radial) @ matrix.T / math.sqrt(matrix.shape[1])
        listed = paths(l_max, before)
        density = np.zeros((count, (l_max + 1) ** 2, channels), complex)
        for index, (degree, f, h) in enumerate(listed):
            value = radial[:, index * channels : (index + 1) * channels]
            raw = np.einsum(
                "miy,ec,eic,ey->emc",
                projection(degree, f, h),
                value,
                sent[neighbors][:, block(f)],
                angular[:, block(h)],
            )
            summed = np.zeros((count, 2 * degree + 1, channels), complex)
            np.add.at(summed, atoms, raw)
            mix, inputs = weights["mix"], channels * sum(p[0] == degree for p in listed)
            if mix.ndim == 4:
                mix, inputs = mix[species][:, index], channels * elements
            else:
                mix = np.broadcast_to(mix[index], (count, channels, channels))
            mixed = np.einsum("noc,nmc->nmo", mix, summed) / math.sqrt(inputs)
            density[:, block(degree)] += mixed / s["mean_neighbors"]
        products = Products(l_max, s["correlation"], after)
        rows, new = products(density), np.zeros((count, (after + 1) ** 2, channels), complex)
        out, start = _by_degree(weights["out"], after + 1), 0
        for k, degree in enumerate(products.degrees):
            part = rows[:, start : start + 2 * degree + 1]
            start += 2 * degree + 1
            part = part * weights["product"][species][:, None, k]
            new[:, block(degree)] += part @ out[degree].T / math.sqrt(channels)
        if t or s["first_residual"]:
            both = min(before, after)
            skip = _by_degree(parameters[f"layers.{t}.skip.weight"], both + 1)[species]
            for degree in range(both + 1):
                old = np.einsum("noc,nmc->nmo", skip[:, degree], features[:, block(degree)])
                new[:, block(degree)] += old / math.sqrt(elements * channels)
        features = new
        value = features[:, 0] @ parameters[f"readouts.{t}.0.weight"].T / math.sqrt(channels)
        if t == layers - 1:
            matrix = parameters[f"readouts.{t}.1.weight"]
            value = _silu(value) @ matrix.T / math.sqrt(matrix.shape[1])
        total = total + value[:, 0]
    references = np.array(s["reference_energies"])[species]
    return s["scale"] * total + s["shift"] + references
