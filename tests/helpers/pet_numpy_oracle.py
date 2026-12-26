"""Reference implementation of the PET energy in NumPy FP64.

The equations were written from the upstream BSD-3-Clause source, ``metatensor/metatrain``
tag ``v2026.5``, folder ``src/metatrain/pet/modules``. The oracle shares no code with the
MLX model or with Graph v2. It has its own neighbor search and its own constants. Every size
and cutoff comes from `PETConfig`, and the parameter shapes must agree with it.

Derivatives use the complex step. The energy is evaluated at ``x + i h v`` with
``h = 1e-20``. The imaginary part divided by ``h`` is the derivative along ``v`` without a
truncation or cancellation error. All branches look at real parts only.
"""

from __future__ import annotations

import itertools
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlx_atomistic.pet_weights import PETWeights

STEP = 1e-20
WORKERS = 6
# Fixed numbers of the upstream code. None of them is a model setting.
BISECTION_STEPS = 16
SMALLEST_CUTOFF_FRACTION = 1.0 / 16.0
SMALLEST_SLOPE = 1e-6
TAPER_MARGIN = 1e-6
DISTANCE_EPSILON = 1e-15
ATTENTION_EPSILON = 1e-15
LAYER_NORM_EPSILON = 1e-5


@dataclass(frozen=True)
class Edges:
    """Directed edges with ``vector = x[target] - x[source] + shift @ cell``."""

    source: np.ndarray
    target: np.ndarray
    vector: np.ndarray
    reverse: np.ndarray


def find_edges(positions, cell, pbc, cutoff) -> Edges:
    """Test every pair in every image that can be within the cutoff."""
    axes = np.flatnonzero(pbc)
    ranges = [range(1)] * 3
    if len(axes):
        spacing = 1.0 / np.sqrt(np.diag(np.linalg.inv(cell[axes] @ cell[axes].T)))
        spread = np.linalg.norm(np.ptp(positions, axis=0))
        for axis, count in zip(axes, ((cutoff + spread) / spacing).astype(int) + 1, strict=True):
            ranges[axis] = range(-count, count + 1)
    edges = {}
    for shift in itertools.product(*ranges):
        offset = np.array(shift) @ cell if len(axes) else np.zeros(3)
        vectors = positions[None] - positions[:, None] + offset
        near = np.linalg.norm(vectors, axis=-1) <= cutoff
        if not any(shift):
            np.fill_diagonal(near, False)
        for i, j in np.argwhere(near):
            edges[(int(i), int(j), shift)] = vectors[i, j]
    names = sorted(edges)
    index = {name: row for row, name in enumerate(names)}
    reverse = [index[(j, i, tuple(-step for step in shift))] for i, j, shift in names]
    return Edges(
        source=np.array([name[0] for name in names], dtype=int),
        target=np.array([name[1] for name in names], dtype=int),
        vector=np.array([edges[name] for name in names]).reshape(-1, 3),
        reverse=np.array(reverse, dtype=int),
    )


def _clip(x, low, high):
    return np.where(x.real < low, low, np.where(x.real > high, high, x))


def _sigmoid(x):
    # Each branch uses only a decaying exponential, so nothing overflows.
    positive = x.real >= 0
    decay = np.exp(np.where(positive, -x, x))
    return np.where(positive, 1.0, decay) / (1.0 + decay)


def _silu(x):
    return x * _sigmoid(x)


def _taper(distance, radius, width):
    s = _clip((distance - radius + width) / width, TAPER_MARGIN, 1.0 - TAPER_MARGIN)
    return _sigmoid(2.0 / np.tan(np.pi * s))


def _taper_slope(distance, radius, width):
    """Return the derivative of the taper with respect to the radius, for real input."""
    s = np.clip((distance - radius + width) / width, TAPER_MARGIN, 1.0 - TAPER_MARGIN)
    value = _taper(distance, radius, width)
    return 2.0 * np.pi / width * value * (1.0 - value) / np.sin(np.pi * s) ** 2


class PETOracle:
    """Energy, forces, and strain derivative of one PET model.

    ``mode="upstream"`` follows the upstream cutoff search exactly. ``mode="polished"``
    adds one Newton step without gradient, so the forces are the derivative of the energy.
    """

    def __init__(self, weights: PETWeights, mode: str) -> None:
        if mode not in {"upstream", "polished"}:
            raise ValueError(f"unknown mode {mode!r}")
        self.config = weights.config
        self.mode = mode
        self.scale = weights.energy_scale
        self.composition = weights.composition_energies
        self.arrays = {name: value.astype(np.float64) for name, value in weights.arrays.items()}
        config = self.config
        block = "gnn_layers.0.trans.layers.0"
        widths = {
            "node_embedders.0.weight": (len(config.atomic_types), config.d_node),
            "edge_embedder.weight": (len(config.atomic_types), config.d_pet),
            f"{block}.mlp.w_in.weight": (2 * config.d_feedforward, config.d_pet),
            f"{block}.center_mlp.w_in.weight": (4 * config.d_node, config.d_node),
            "node_heads.energy.0.0.weight": (config.d_head, config.d_node),
            "edge_heads.energy.0.0.weight": (config.d_head, config.d_pet),
        }
        for name, shape in widths.items():
            if self.arrays[name].shape != shape:
                raise ValueError(f"{name} does not match the configuration")

    def _linear(self, name, x):
        weight, bias = self.arrays[f"{name}.weight"], self.arrays[f"{name}.bias"]
        # Two real products are faster than one complex product.
        return (x.real @ weight.T + bias) + 1j * (x.imag @ weight.T)

    def _rms_norm(self, name, x):
        # Upstream leaves this epsilon at the resolution of the working precision.
        mean_square = np.mean(x * x, axis=-1, keepdims=True)
        return self.arrays[f"{name}.weight"] * x / np.sqrt(mean_square + np.finfo(float).eps)

    def _layer_norm(self, name, x):
        centered = x - np.mean(x, axis=-1, keepdims=True)
        variance = np.mean(centered * centered, axis=-1, keepdims=True)
        scaled = centered / np.sqrt(variance + LAYER_NORM_EPSILON)
        return self.arrays[f"{name}.weight"] * scaled + self.arrays[f"{name}.bias"]

    def _gated(self, name, x):
        value, gate = np.split(self._linear(f"{name}.w_in", x), 2, axis=-1)
        return self._linear(f"{name}.w_out", value * _sigmoid(gate))

    def atom_cutoffs(self, distance, source, count):
        """Find the radius of each atom that holds the target number of neighbors."""
        config = self.config
        largest, target = config.cutoff, float(config.num_neighbors_adaptive)
        width = config.cutoff_width_adaptive

        def excess(radius, d):
            tapers = _taper(d, radius[source], width)
            total = np.zeros(count, dtype=tapers.dtype)
            np.add.at(total, source, tapers)
            return total + target * (radius / largest) ** 3 - target

        def slope(radius):
            slopes = _taper_slope(distance.real, radius[source], width)
            total = np.bincount(source, slopes, minlength=count)
            return np.maximum(total + 3.0 * target * radius**2 / largest**3, SMALLEST_SLOPE)

        low, high = np.zeros(count), np.full(count, largest)
        radius = 0.5 * high
        for _ in range(BISECTION_STEPS):
            below = excess(radius, distance.real) <= 0
            low, high = np.where(below, radius, low), np.where(below, high, radius)
            radius = 0.5 * (low + high)
        smallest = largest * SMALLEST_CUTOFF_FRACTION
        if self.mode == "polished":
            step = excess(radius, distance.real) / slope(radius)
            radius = np.clip(radius - step, smallest, largest)
        # Only the count in this last step carries the derivative.
        return _clip(radius - excess(radius, distance) / slope(radius), smallest, largest)

    def _attention(self, name, tokens, factors):
        config = self.config
        atoms, length, _ = tokens.shape
        heads, width = config.num_heads, config.d_pet // config.num_heads
        mixed = self._linear(f"{name}.input_linear", tokens)
        mixed = mixed.reshape(atoms, length, 3, heads, width).transpose(2, 0, 3, 1, 4)
        query, key, value = mixed
        score = query @ key.swapaxes(-1, -2) / (np.sqrt(width) * config.attention_temperature)
        floor = np.where(factors.real < ATTENTION_EPSILON, ATTENTION_EPSILON, factors)
        bias = np.log(floor)[:, None, None, :]
        allowed = (factors.real > 0)[:, None, None, :]
        if config.smooth_attention_cutoff:
            # Compute the competing mass by direct exclusion, independently
            # of the two prefix sums in the production implementation.
            eye = np.eye(length, dtype=bool)
            preference = np.exp(5 * np.tanh(score[:, :, 0] / 5))
            f = factors[:, None, :]
            interior = f.real >= 1
            active = np.where(f.real > ATTENTION_EPSILON, f, f.real)
            other = (preference * active**8) @ (~eye).astype(float)
            denominator = np.where(interior, 1, other + (1 - f) * preference)
            central = preference * np.where(interior, 1, active * other / denominator)
            bias = np.where(eye & allowed, 0, bias)
        score = score + bias
        highest = np.where(allowed, score.real, -np.inf).max(axis=-1, keepdims=True)
        weight = np.where(allowed, np.exp(np.where(allowed, score - highest, 0.0)), 0.0)
        weight = weight / weight.sum(axis=-1, keepdims=True)
        if config.smooth_attention_cutoff:
            weight[:, :, 0] = central / central.sum(axis=-1, keepdims=True)
        joined = (weight @ value).swapaxes(1, 2).reshape(atoms, length, config.d_pet)
        return self._linear(f"{name}.output_linear", joined)

    def atom_energies(self, numbers, edges: Edges, vectors) -> np.ndarray:
        """Return the energy of each atom in eV for complex edge vectors."""
        config, arrays = self.config, self.arrays
        count = len(numbers)
        species = np.searchsorted(config.atomic_types, numbers)
        if not np.array_equal(np.take(config.atomic_types, species, mode="clip"), numbers):
            raise ValueError("unsupported element")
        vectors = np.asarray(vectors, dtype=complex)

        # Rejected edges still count in the search for the atom cutoffs.
        distance = np.sqrt(np.sum(vectors * vectors, axis=-1)) + DISTANCE_EPSILON
        radius = self.atom_cutoffs(distance, edges.source, count)
        pair_radius = 0.5 * (radius[edges.source] + radius[edges.target])
        kept = np.flatnonzero(distance.real <= pair_radius.real)

        # Place the kept edges of each atom in one row.
        source, target = edges.source[kept], edges.target[kept]
        filled = np.bincount(source, minlength=count)
        width = int(filled.max(initial=0))
        column = np.concatenate([np.arange(length) for length in filled]).astype(int)
        slot = np.full(len(edges.source), -1)
        slot[kept] = source * width + column
        real = np.zeros((count, width), dtype=bool)
        real[source, column] = True

        def rows(values, empty=0.0):
            out = np.full((count, width, *values.shape[1:]), empty, dtype=values.dtype)
            out[source, column] = values
            return out

        kept_vectors = vectors[kept]
        length = np.sqrt(np.sum(kept_vectors * kept_vectors, axis=-1) + DISTANCE_EPSILON)
        geometry = rows(np.concatenate([kept_vectors, length[:, None]], axis=-1))
        factors = rows(_taper(distance[kept], pair_radius[kept], config.cutoff_width))
        neighbor = rows(species[target], empty=0)
        reverse = rows(slot[edges.reverse[kept]], empty=0)
        token_factors = np.concatenate([np.ones((count, 1)), factors], axis=1)

        node = arrays["node_embedders.0.weight"][species].astype(complex)
        message = arrays["edge_embedder.weight"][neighbor].astype(complex)
        for layer in range(config.num_gnn_layers):
            name = f"gnn_layers.{layer}"
            parts = [self._linear(f"{name}.edge_embedder", geometry)]
            if layer > 0:
                parts.append(arrays[f"{name}.neighbor_embedder.weight"][neighbor])
            parts.append(message)
            edge = self._linear(f"{name}.compress.0", np.concatenate(parts, axis=-1))
            edge = self._linear(f"{name}.compress.2", _silu(edge))
            for block in range(config.num_attention_layers):
                part = f"{name}.trans.layers.{block}"
                center = self._linear(f"{part}.center_contraction", node)
                tokens = np.concatenate([center[:, None], edge], axis=1)
                tokens = self._rms_norm(f"{part}.norm_attention", tokens)
                update = self._attention(f"{part}.attention", tokens, token_factors)
                node = node + self._linear(f"{part}.center_expansion", update[:, 0])
                node = node + self._gated(
                    f"{part}.center_mlp", self._rms_norm(f"{part}.norm_center_features", node)
                )
                edge = edge + update[:, 1:]
                edge = edge + self._gated(f"{part}.mlp", self._rms_norm(f"{part}.norm_mlp", edge))
            opposite = edge.reshape(count * width, config.d_pet)[reverse]
            both = np.concatenate([edge, opposite], axis=-1)
            both = self._linear(
                f"combination_mlps.{layer}.0",
                self._layer_norm(f"combination_norms.{layer}", both),
            )
            message = message + edge + self._linear(f"combination_mlps.{layer}.2", _silu(both))

        def readout(side, features):
            hidden = _silu(self._linear(f"{side}_heads.energy.0.0", features))
            hidden = _silu(self._linear(f"{side}_heads.energy.0.2", hidden))
            return self._linear(f"{side}_last_layers.energy.0.energy___0", hidden)[..., 0]

        edge_sum = np.sum(np.where(real, factors * readout("edge", message), 0.0), axis=1)
        return self.scale * (readout("node", node) + edge_sum) + self.composition[species]

    def edges(self, positions, cell, pbc) -> Edges:
        """List all edges within the largest cutoff."""
        return find_edges(positions, cell, pbc, self.config.cutoff)

    def derivative(self, numbers, edges: Edges, direction) -> float:
        """Return the energy derivative along a change of all edge vectors."""
        energies = self.atom_energies(numbers, edges, edges.vector + 1j * STEP * direction)
        return float(np.sum(energies.imag) / STEP)

    def forces(self, numbers, edges: Edges, check=lambda: None) -> np.ndarray:
        """Return the forces in eV/Angstrom. ``check`` runs before each evaluation."""

        def component(index):
            check()
            atom, axis = index
            direction = np.zeros_like(edges.vector)
            direction[:, axis] += edges.target == atom
            direction[:, axis] -= edges.source == atom
            return -self.derivative(numbers, edges, direction)

        with ThreadPoolExecutor(WORKERS) as pool:
            values = list(pool.map(component, np.ndindex(len(numbers), 3)))
        return np.array(values).reshape(-1, 3)

    def strain_derivative(self, numbers, edges: Edges, check=lambda: None) -> np.ndarray:
        """Return ``dE/dstrain`` in eV for ``vector -> vector @ (1 + strain)``."""
        result = np.zeros((3, 3))
        for row, column in np.ndindex(3, 3):
            check()
            direction = np.zeros_like(edges.vector)
            direction[:, column] = edges.vector[:, row]
            result[row, column] = self.derivative(numbers, edges, direction)
        return result


_ELEMENT_TEXT = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
    "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu "
    "Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np "
    "Pu Am Cm Bk Cf Es Fm Md No"
)
ELEMENTS = _ELEMENT_TEXT.split()


@dataclass(frozen=True)
class Structure:
    """One structure of an extended XYZ file."""

    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]


def read_structures(path: Path) -> list[Structure]:
    """Read elements, positions, cell, and periodicity. Other columns are not supported."""
    lines = Path(path).read_text().splitlines()
    structures, start = [], 0
    while start < len(lines):
        count, header = int(lines[start]), lines[start + 1]
        if "Properties=species:S:1:pos:R:3 " not in f"{header} ":
            raise ValueError("expected only species and pos columns")
        rows = [line.split() for line in lines[start + 2 : start + 2 + count]]
        lattice = re.search(r'Lattice="([^"]+)"', header)
        cell = np.array(lattice[1].split(), dtype=float).reshape(3, 3) if lattice else np.eye(3)
        flags = re.search(r'pbc="([TF]) ([TF]) ([TF])"', header)
        pbc = tuple(flag == "T" for flag in flags.groups()) if flags else (lattice is not None,) * 3
        structures.append(
            Structure(
                numbers=np.array([ELEMENTS.index(row[0]) + 1 for row in rows]),
                positions=np.array([row[1:4] for row in rows], dtype=float),
                cell=cell,
                pbc=pbc,
            )
        )
        start += count + 2
    return structures
