"""The MACE network of this package in NumPy, written from its documented interface alone.

The importer of upstream models has to give parameters for the network that the class docstring of
`MACEModel` describes. This version follows that description literally, with the nonlinear
interaction, separate edge channels, the ZBL repulsion and all readouts. It shares no code with the
network, so it also checks the description. Couplings are integrals by quadrature. Positions can be
complex, as in `mace_source_form`.
"""

import itertools
import math
from functools import cache

import numpy as np

SILU_SCALE = 1.6765324703310907
GATE_SCALE = 1.8462285453386054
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


def _sigmoid(x):
    """Return the logistic function without an overflow, also for complex numbers."""
    small = np.exp(np.where(x.real >= 0, -x, x))
    return np.where(x.real >= 0, 1, small) / (1 + small)


def _silu(x):
    return SILU_SCALE * x * _sigmoid(x)


def _cutoff(distance, limit, p):
    x = distance / limit
    value = (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )
    return value * (x.real < 1)


def _small_network(parameters, name, count, values):
    """Evaluate a network with biases and layer norms. Its matrices have no divisor."""
    for k in range(count):
        values = values @ parameters[f"{name}.{k}.weight"].T + parameters[f"{name}.{k}.bias"]
        if k < count - 1:
            shifted = values - values.mean(axis=1, keepdims=True)
            shifted = shifted / np.sqrt((shifted**2).mean(axis=1, keepdims=True) + 1e-5)
            scaled = parameters[f"{name}.{k}.norm.weight"] * shifted
            values = scaled + parameters[f"{name}.{k}.norm.bias"]
            values = values * _sigmoid(values)
    return values


def _sum_over(atoms, values, count):
    total = np.zeros((count, *values.shape[1:]), complex)
    np.add.at(total, atoms, values)
    return total


def _repulsion(numbers, radii, power, distance, atoms, neighbors):
    """Return half of the ZBL energy of each directed pair."""
    first, second = numbers[atoms], numbers[neighbors]
    length = 0.4543 * 0.529 / (first**0.3 + second**0.3)
    factors = zip((0.1818, 0.5099, 0.2802, 0.02817), (3.2, 0.9423, 0.4028, 0.2016), strict=True)
    screen = sum(c * np.exp(-e * distance / length) for c, e in factors)
    value = 14.3996 * first * second / distance * screen
    return value * _cutoff(distance, radii[atoms] + radii[neighbors], power) / 2


def _readout(parameters, name, form, values):
    """Evaluate the last readout from scalar features."""
    values = values @ parameters[f"{name}.0.weight"].T / math.sqrt(values.shape[1])
    for k in range(1, {"linear": 1, "mlp": 2, "deep": 3}[form]):
        values = _silu(values) @ parameters[f"{name}.{k}.weight"].T / math.sqrt(values.shape[1])
        if form == "deep":
            values = values + parameters[f"{name}.{k}.bias"]
    return values


def _plain_density(layer, s, species, raw, listed, channels):
    """Mix the raw densities of a plain interaction."""
    mix, elements = layer["mix"], len(s["elements"])
    result = []
    for degree in range(s["l_max"] + 1):
        chosen = [p for p, path in enumerate(listed) if path[0] == degree]
        total = 0
        for p in chosen:
            if mix.ndim == 4:
                matrix, inputs = mix[species][:, p], elements * channels
            else:
                matrix, inputs = mix[p][None], len(chosen) * channels
            total = total + raw[p] @ matrix.swapaxes(1, 2) / math.sqrt(inputs)
        result.append(total / s["mean_neighbors"])
    return result


def _nonlinear_density(layer, s, raw, listed, own, amount):
    """Mix the raw densities of a nonlinear interaction and apply the gate."""
    l_max, channels = s["l_max"], raw[0].shape[-1]
    divisor = (layer["divisor"][0] + layer["divisor"][1] * amount)[:, None, None]
    by_degree = [[p for p, path in enumerate(listed) if path[0] == d] for d in range(l_max + 1)]
    owns = _by_degree(layer["own"], len(own))
    values = []
    for degree, chosen in enumerate(by_degree):
        total = sum(raw[p] @ layer["mix"][p].T for p in chosen)
        total = total / math.sqrt(len(chosen) * channels) / divisor
        if degree < len(own):
            total = total + own[degree] @ owns[degree].T / math.sqrt(channels)
        values.append(total)
    width = values[0].shape[-1]
    result = [SILU_SCALE * values[0] * _sigmoid(values[0])]
    for degree in range(1, l_max + 1):
        gate = sum(raw[p] @ layer["gate"][degree - 1, i].T for i, p in enumerate(by_degree[0]))
        gate = gate / math.sqrt(len(by_degree[0]) * channels) / divisor
        gate = gate + own[0] @ layer["own_gate"][degree - 1].T / math.sqrt(channels)
        result.append(GATE_SCALE * _sigmoid(gate) * values[degree])
    return [v @ layer["remix"][d].T / math.sqrt(width) for d, v in enumerate(result)]


def _by_degree(weight, degrees):
    """Add the axis for the degree that is absent for scalar features."""
    return weight if degrees > 1 else weight[..., None, :, :]


DEFAULTS = {
    "message_degree": 0,
    "agnesi_radii": (),
    "nonlinear": False,
    "edge_channels": (),
    "shared_product": False,
    "readout": "mlp",
    "repulsion_radii": (),
    "repulsion_scale": 1.0,
}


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
    s = {**DEFAULTS, **settings}
    l_max, channels, layers = s["l_max"], s["channels"], s["layers"]
    numbers = np.asarray(numbers)
    species = np.array([s["elements"].index(number) for number in numbers])
    count, elements = len(species), len(s["elements"])
    atoms, neighbors, shifts = edges
    vectors = positions[neighbors] + shifts @ cell - positions[atoms]
    distance = np.sqrt(np.sum(vectors**2, axis=1))
    angular = np.array([harmonics(v / d, l_max) for v, d in zip(vectors, distance, strict=True)])
    envelope = _cutoff(distance, s["cutoff"], s["cutoff_power"])[:, None]
    plain = distance
    if s["agnesi_radii"]:
        radii = np.array(s["agnesi_radii"])[species]
        ratio = distance / (0.5 * (radii[atoms] + radii[neighbors]))
        distance = 1 / (1 + 1.0805 * ratio**0.9183 / (1 + ratio ** (0.9183 - 4.5791)))
    waves = np.sin(
        np.outer(distance, np.arange(1, s["bessel_functions"] + 1) * np.pi / s["cutoff"])
    )
    bare = math.sqrt(2 / s["cutoff"]) * waves / distance[:, None]
    ends = np.eye(elements)[species[neighbors]], np.eye(elements)[species[atoms]]

    features = [parameters["embedding.weight"][species][:, None] / math.sqrt(elements)]
    total = np.zeros(count, complex)
    for t in range(layers):
        prefix = f"layers.{t}."
        names = {name.removeprefix(prefix): value for name, value in parameters.items()}
        layer = {name.removesuffix(".weight"): value for name, value in names.items()}
        before = s["message_degree"] if t else 0
        after = s["message_degree"] if t < layers - 1 else 0
        edge = s["edge_channels"][t] if s["edge_channels"] else channels
        up = _by_degree(layer["up"], before + 1)
        sent = [h @ up[d].T / math.sqrt(channels) for d, h in enumerate(features)]
        depth = len(s["radial_widths"]) + 1
        if s["nonlinear"]:
            inputs = np.concatenate([bare, *ends], axis=1)
            radial = _small_network(names, "radial", depth, inputs) * envelope
            amount = np.tanh(_small_network(names, "density", 2, inputs) ** 2) * envelope
            amount = _sum_over(atoms, amount, count)[:, 0]
        else:
            radial = bare * envelope
            for i in range(depth):
                matrix = names[f"radial.{i}.weight"]
                radial = (_silu(radial) if i else radial) @ matrix.T / math.sqrt(matrix.shape[1])
        listed, raw = paths(l_max, before), []
        assert radial.shape[1] == len(listed) * edge
        for p, (degree, f, h) in enumerate(listed):
            value = np.einsum(
                "miy,ec,eic,ey->emc",
                projection(degree, f, h),
                radial[:, p * edge : (p + 1) * edge],
                sent[f][neighbors],
                angular[:, block(h)],
            )
            raw.append(_sum_over(atoms, value, count))
        if s["nonlinear"]:
            density = _nonlinear_density(layer, s, raw, listed, sent, amount)
        else:
            density = _plain_density(layer, s, species, raw, listed, edge)
        products = Products(l_max, s["correlation"], after)
        rows = products(np.concatenate(density, axis=1))
        assert layer["product"].shape[0] == (1 if s["shared_product"] else elements)
        weights = layer["product"][np.zeros_like(species) if s["shared_product"] else species]
        new, start = [0] * (after + 1), 0
        for k, degree in enumerate(products.degrees):
            part = rows[:, start : start + 2 * degree + 1]
            start += 2 * degree + 1
            new[degree] = new[degree] + part * weights[:, None, k]
        out = _by_degree(layer["out"], after + 1)
        new = [value @ out[degree].T / math.sqrt(channels) for degree, value in enumerate(new)]
        both = min(before, after)
        if s["nonlinear"]:
            skip = _by_degree(layer["skip"], both + 1)
            for degree in range(both + 1):
                new[degree] = new[degree] + features[degree] @ skip[degree].T / math.sqrt(channels)
        elif t or s["first_residual"]:
            skip = _by_degree(layer["skip"], both + 1)[species].swapaxes(2, 3)
            for degree in range(both + 1):
                old = features[degree] @ skip[:, degree]
                new[degree] = new[degree] + old / math.sqrt(elements * channels)
        features = new
        form = s["readout"] if t == layers - 1 else "linear"
        total = total + _readout(parameters, f"readouts.{t}", form, features[0][:, 0])[:, 0]
    total = s["scale"] * total + s["shift"] + np.array(s["reference_energies"])[species]
    if s["repulsion_radii"]:
        radii = np.array(s["repulsion_radii"])[species]
        pairs = _repulsion(numbers, radii, s["cutoff_power"], plain, atoms, neighbors)
        total = total + s["repulsion_scale"] * _sum_over(atoms, pairs, count)
    return total
