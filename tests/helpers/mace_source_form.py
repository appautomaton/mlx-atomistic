"""MACE in the form in which its authors store it: random models and their evaluation in NumPy.

`random_record` builds the tree of modules that the upstream classes would have for some settings.
`evaluate` computes energies, forces and the virial from such a tree alone. Both follow the source
text of upstream and of e3nn 0.4.4. No upstream code or weights are used, and nothing here comes
from `mlx_atomistic.mace`, so an error in the reading of one side cannot pass on both.

Features are flat vectors in the layout of e3nn: all copies of the first representation, then of the
next, and the components of one copy are neighbors. Conventions that decide a number:

- Edge vectors point from the sender to the receiver (``mace/modules/utils.py:467``).
- Harmonics have the polar axis y and the order ``x, y, z`` for degree 1.
- A coupling symbol has unit norm, and its middle element or else its first element is positive.
- Weights are stored input by output, and each map divides by the root of its number of inputs.

Positions can be complex. A step along the imaginary axis gives derivatives without a difference of
close numbers.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from mlx_atomistic._module_record import ModuleRecord, Named
from tests.helpers.module_archive_writer import GRAPH_MODULE, skipped

STEP = 1e-30
SILU = Named("torch.nn.functional.silu")
SIGMOID = Named("torch.nn.functional.sigmoid")
# Covalent radii in Angstrom of the elements in the tests. Upstream stores a table for all elements.
RADII = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 14: 1.11}


# Representations


def parse(irreps):
    """Return ``(copies, degree, parity)`` for each term of a string such as ``"4x0e+4x1o"``."""
    terms = []
    for term in irreps.replace(" ", "").split("+"):
        copies, _, name = term.rpartition("x")
        terms.append((int(copies or 1), int(name[:-1]), {"e": 1, "o": -1}[name[-1]]))
    return terms


def render(terms):
    return "+".join(f"{copies}x{degree}{'e' if p == 1 else 'o'}" for copies, degree, p in terms)


def simplify(terms):
    """Join neighbors of the same kind."""
    joined = []
    for copies, *kind in terms:
        if joined and joined[-1][1:] == (*kind,):
            joined[-1] = (joined[-1][0] + copies, *kind)
        else:
            joined.append((copies, *kind))
    return joined


def size(terms):
    return sum(copies * (2 * degree + 1) for copies, degree, _ in terms)


def scalars(terms):
    return sum(copies for copies, degree, parity in terms if (degree, parity) == (0, 1))


def split(values, terms):
    """Cut flat features into one array ``(..., copies, components)`` for each term."""
    parts, start = [], 0
    for copies, degree, _ in terms:
        stop = start + copies * (2 * degree + 1)
        parts.append(values[..., start:stop].reshape(*values.shape[:-1], copies, 2 * degree + 1))
        start = stop
    assert start == values.shape[-1], (values.shape, terms)
    return parts


def empty(count, terms, dtype):
    return [np.zeros((count, copies, 2 * degree + 1), dtype) for copies, degree, _ in terms]


def join(parts):
    return np.concatenate([part.reshape(*part.shape[:-2], -1) for part in parts], axis=-1)


def harmonics(vectors, degree):
    """Return the real harmonics of unit vectors with the sum of squares ``2 degree + 1``.

    The polar axis is y and the azimuth goes from z to x. Orders run from ``-degree`` to ``degree``
    and all signs are positive. Recursions keep the function analytic for complex vectors.
    """
    x, y, z = np.moveaxis(vectors, -1, 0)
    values = [None] * (2 * degree + 1)
    cosine, sine, start = np.ones_like(x), np.zeros_like(x), 1.0
    for order in range(degree + 1):
        previous, current = np.zeros_like(x), start * np.ones_like(x)
        for step in range(order + 1, degree + 1):
            higher = ((2 * step - 1) * y * current - (step + order - 1) * previous) / (step - order)
            previous, current = current, higher
        factor = (2 * degree + 1) * (2 if order else 1)
        factor *= math.factorial(degree - order) / math.factorial(degree + order)
        values[degree + order] = math.sqrt(factor) * current * cosine
        if order:
            values[degree - order] = math.sqrt(factor) * current * sine
        cosine, sine = z * cosine - x * sine, z * sine + x * cosine
        start *= 2 * order + 1
    return np.stack(values, axis=-1)


def random_turns(count, seed):
    """Return random proper rotations."""
    turns = [np.linalg.qr(m)[0] for m in np.random.default_rng(seed).normal(size=(count, 3, 3))]
    return [turn * np.sign(np.linalg.det(turn)) for turn in turns]


def turn_harmonics(turn, degree):
    """Return the matrix that acts on harmonics when the vectors are turned."""
    points = np.random.default_rng(0).normal(size=(12 * degree + 12, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    before, after = harmonics(points, degree), harmonics(points @ turn.T, degree)
    return np.linalg.lstsq(before, after)[0].T


@cache
def _turned(degree):
    return [turn_harmonics(turn, degree) for turn in random_turns(5, 1)]


@cache
def _sorted_symbol(first, second, third):
    count = (2 * first + 1) * (2 * second + 1) * (2 * third + 1)
    total = np.zeros((count, count))
    for matrices in zip(_turned(first), _turned(second), _turned(third), strict=True):
        change = np.kron(np.kron(matrices[0], matrices[1]), matrices[2]) - np.eye(count)
        total += change.T @ change
    values, vectors = np.linalg.eigh(total)
    assert values[0] < 1e-10 and (count == 1 or values[1] > 1e-3)
    symbol = vectors[:, 0]
    if (first + second + third) % 2 == 0:
        pivot = symbol.reshape(2 * first + 1, 2 * second + 1, -1)[first, second, third]
    else:
        pivot = symbol[np.argmax(np.abs(symbol) > 1e-8)]
    return (symbol * np.sign(pivot)).reshape(2 * first + 1, 2 * second + 1, 2 * third + 1)


@cache
def wigner_3j(first, second, third):
    """Return the invariant tensor of three degrees with unit norm and the sign of e3nn.

    Only sorted degrees are stored upstream. Other orders are transposed, and an exchange of two
    degrees brings the sign ``(-1)^(sum of the degrees)``.
    """
    degrees = (first, second, third)
    order = sorted(range(3), key=lambda axis: degrees[axis])
    symbol = _sorted_symbol(*(degrees[axis] for axis in order)).transpose(np.argsort(order))
    exchanges = sum(a > b for a, b in itertools.combinations(order, 2))
    return symbol * (-1) ** (exchanges * sum(degrees))


# Coupling tables


def _shaped(paths, degree):
    table = np.stack(paths, axis=-1)
    return table[0] if degree == 0 else table


@cache
def ordered_table(l_max, degree, order):
    """Couple densities from left to right through all intermediate degrees.

    Returns:
        ``([2 degree + 1,] components, ..., components, paths)``. The first axis is absent for
        degree 0.
    """
    width = (l_max + 1) ** 2
    paths = [(d, (-1) ** d, np.eye(width)[d**2 : (d + 1) ** 2]) for d in range(l_max + 1)]
    for step in range(1, order):
        longer = []
        for (left, parity, tensor), right in itertools.product(paths, range(l_max + 1)):
            for to in range(abs(left - right), left + right + 1):
                kind = (to, parity * (-1) ** right)
                if step == order - 1 and kind != (degree, (-1) ** degree):
                    continue
                joined = np.zeros((2 * to + 1, *tensor.shape[1:], width))
                joined[..., right**2 : (right + 1) ** 2] = math.sqrt(2 * to + 1) * np.einsum(
                    "ijl,j...->i...l", wigner_3j(to, left, right), tensor
                )
                longer.append((*kind, joined))
        paths = sorted(longer, key=lambda path: path[:2])
    chosen = [tensor for *kind, tensor in paths if kind == [degree, (-1) ** degree]]
    return _shaped(chosen or [np.zeros((2 * degree + 1, *[width] * order))], degree)


@cache
def reduced_table(l_max, degree, order):
    """Return independent symmetric products with unit norm in a random mixture.

    Upstream takes these tables from another library. Only their span is known here, which is enough
    because a model carries its table as data.
    """
    table = ordered_table(l_max, degree, order)
    table = table if degree else table[None]
    axes = itertools.permutations(range(1, order + 1))
    symmetric = sum(table.transpose(0, *axis, order + 1) for axis in axes)
    left, values, _ = np.linalg.svd(symmetric.reshape(-1, table.shape[-1]), full_matrices=False)
    basis = left[:, values > 1e-10 * values[0]]
    count = basis.shape[1]
    mixture, _ = np.linalg.qr(np.random.default_rng(order).normal(size=(count, count)))
    paths = (basis @ mixture).T.reshape(count, *table.shape[:-1])
    return _shaped(list(paths), degree)


# Random numbers


class RandomNumbers:
    """Independent weights of order one."""

    def __init__(self, seed):
        self._generator = np.random.default_rng(seed)

    def normal(self, *shape):
        return self._generator.normal(size=shape)

    def skip(self, *shape):
        """Do nothing, because these numbers do not depend on the order of the calls."""


class SeededNumbers:
    """The normal numbers that upstream draws in double precision after it sets a seed.

    A Mersenne twister gives 53 bits from two words, high word first. Sixteen or more numbers come
    in blocks of eight pairs. Fewer numbers come in single pairs, and the second one of a pair
    waits for the next call. With this order a model that upstream builds from a seed and never
    trains can be built again, and the energies that upstream records for it are a check of all
    conventions at once.
    """

    def __init__(self, seed):
        key = [seed & 0xFFFFFFFF]
        for index in range(1, 624):
            key.append((1812433253 * (key[-1] ^ (key[-1] >> 30)) + index) & 0xFFFFFFFF)
        self._bits = np.random.MT19937()
        state = {"key": np.array(key, dtype=np.uint32), "pos": 624}
        self._bits.state = {"bit_generator": "MT19937", "state": state}
        self._waiting = None

    def _uniform(self, count):
        high, low = self._bits.random_raw(2 * count).reshape(count, 2).T
        return (((high << np.uint64(32)) | low) & np.uint64(2**53 - 1)) * 2.0**-53

    def _single(self):
        if self._waiting is not None:
            value, self._waiting = self._waiting, None
            return value
        angle, radius = self._uniform(2)
        radius, angle = math.sqrt(-2 * math.log1p(-radius)), 2 * math.pi * angle
        self._waiting = radius * math.sin(angle)
        return radius * math.cos(angle)

    @staticmethod
    def _pairs(uniform):
        radius, angle = np.sqrt(-2 * np.log(1 - uniform[:, :8])), 2 * np.pi * uniform[:, 8:]
        return np.concatenate([radius * np.cos(angle), radius * np.sin(angle)], axis=1)

    def normal(self, *shape):
        count = math.prod(shape)
        if count < 16:
            return np.array([self._single() for _ in range(count)]).reshape(shape)
        values = self._uniform(count)
        whole = count - count % 16
        values[:whole] = self._pairs(values[:whole].reshape(-1, 16)).ravel()
        if count % 16:
            values[-16:] = self._pairs(self._uniform(16).reshape(1, 16)).ravel()
        return values.reshape(shape)

    def skip(self, *shape):
        """Draw numbers that upstream uses for the planning of a contraction only."""
        self.normal(*shape)


@cache
def sampled_scale(name):
    """Return the factor that gives an activation a second moment of one in a million samples."""
    samples = SeededNumbers(0).normal(1_000_000)
    return float(np.mean(FUNCTIONS[name](samples) ** 2) ** -0.5)


# Construction


@dataclass(frozen=True)
class Settings:
    """Arguments of the upstream constructor under similar names, with small defaults."""

    kind: str = "ScaleShiftMACE"
    atomic_numbers: tuple = (1, 6, 8)
    hidden: str = "4x0e+4x1o"
    edge: str | None = None
    edge_first: bool = False
    l_max: int = 2
    correlation: int = 2
    layers: int = 2
    first: str = "RealAgnosticInteractionBlock"
    later: str = "RealAgnosticResidualInteractionBlock"
    radial: tuple = (8, 8)
    bessel: int = 5
    cutoff: float = 3.5
    cutoff_power: int = 5
    apply_cutoff: bool | None = None
    agnesi: bool = False
    repulsion: bool = False
    reduced: bool = False
    one_product: bool = False
    heads: tuple = ("Default",)
    readout: str = "NonLinearReadoutBlock"
    readout_width: int = 6
    neighbors: float = 7.5
    references: tuple | None = None
    scale: tuple | None = None
    shift: tuple | None = None
    # The layout of mace-torch 0.3.14 instead of 0.3.18. The equations are the same, apart from the
    # readout with a bias for several heads.
    old_gate: bool = False


def _array(value, dtype=np.float64):
    array = np.array(value, dtype=dtype)
    array.setflags(write=False)
    return array


def _module(kind, attributes=None, tensors=None, **children):
    return ModuleRecord(kind, attributes or {}, tensors or {}, children)


def _list(records, kind="ModuleList"):
    children = {str(index): record for index, record in enumerate(records)}
    return ModuleRecord(f"torch.nn.modules.container.{kind}", {}, {}, children)


def _compiled(*names):
    return {"__codegen__": {name: skipped("TorchScript", 40) for name in names}}


def _graphs(count):
    """Return a list of traced contractions. They repeat the settings and are not evaluated."""
    graphs = {str(index): skipped(GRAPH_MODULE, 90) for index in range(count)}
    return ModuleRecord("torch.nn.modules.container.ModuleList", graphs, {}, {})


def _mask(terms, used):
    parts = [np.full(size([term]), float(used(term))) for term in terms]
    return _array(np.concatenate(parts))


def _linear(before, after, numbers, biases=False):
    before, after = parse(before), parse(after)
    pairs = [(i, o) for i, o in itertools.product(range(len(before)), range(len(after)))]
    pairs = [(i, o) for i, o in pairs if before[i][1:] == after[o][1:]]
    inputs = {o: sum(before[i][0] for i, to in pairs if to == o) for _, o in pairs}
    instructions = [(i, o, (before[i][0], after[o][0]), inputs[o] ** -0.5) for i, o in pairs]
    count = sum(math.prod(shape) for _, _, shape, _ in instructions)
    bias = _array([])
    if biases:
        terms = [(o, copies) for o, (copies, *kind) in enumerate(after) if kind == [0, 1]]
        instructions += [(-1, o, (copies,), 1.0) for o, copies in terms]
        bias = _array(numbers.normal(sum(copies for _, copies in terms)))
    kinds = {term[1:] for term in before}
    return _module(
        "e3nn.o3._linear.Linear",
        {
            "internal_weights": True,
            "shared_weights": True,
            "irreps_in": render(before),
            "irreps_out": render(after),
            "instructions": tuple(instructions),
            "weight_numel": count,
            "bias_numel": bias.size,
            "_optimize_einsums": True,
            **_compiled("_compiled_main"),
        },
        {
            "weight": _array(numbers.normal(count)),
            "bias": bias,
            "output_mask": _mask(after, lambda term: biases or term[1:] in kinds),
        },
    )


def convolution_paths(features, attributes, target):
    """Return the products of features and harmonics that reach the target, sorted by result."""
    found = []
    kinds = {term[1:] for term in target}
    for (i, (copies, l1, p1)), (j, (_, l2, p2)) in itertools.product(
        enumerate(features), enumerate(attributes)
    ):
        for degree in range(abs(l1 - l2), l1 + l2 + 1):
            if (degree, p1 * p2) in kinds:
                found.append((i, j, (copies, degree, p1 * p2)))
    return sorted(found, key=lambda path: path[2][1:])


def _tensor_product(kind, first, second, after, instructions, weight):
    return _module(
        f"e3nn.o3._tensor_product.{kind}",
        {
            "irreps_in1": render(first),
            "irreps_in2": render(second),
            "irreps_out": render(after),
            "instructions": tuple(instructions),
            "_in1_dim": size(first),
            "_in2_dim": size(second),
            "internal_weights": weight.size > 0,
            "shared_weights": weight.size > 0,
            "weight_numel": sum(math.prod(entry[-1]) for entry in instructions),
            "_specialized_code": True,
            "_optimize_einsums": True,
            "_profiling_str": kind.rpartition(".")[2],
            **_compiled("_compiled_main_left_right", "_compiled_main_right"),
        },
        {
            "weight": weight,
            "output_mask": _mask(
                after, lambda term: any(after[entry[2]][1:] == term[1:] for entry in instructions)
            ),
        },
    )


def _convolution(features, attributes, target):
    found = convolution_paths(features, attributes, target)
    middle = [term for _, _, term in found]
    instructions = [
        (i, j, k, "uvu", True, math.sqrt(2 * term[1] + 1), (term[0], attributes[j][0]))
        for k, (i, j, term) in enumerate(found)
    ]
    name = "_tensor_product.TensorProduct"
    return _tensor_product(name, features, attributes, middle, instructions, _array([])), middle


def _element_product(before, elements, after, numbers):
    before, after = parse(before), parse(after)
    instructions = []
    for (i, (copies, *kind)), (o, (width, *to)) in itertools.product(
        enumerate(before), enumerate(after)
    ):
        if kind == to:
            weight = math.sqrt((2 * kind[0] + 1) / (copies * elements))
            instructions.append((i, 0, o, "uvw", True, weight, (copies, elements, width)))
    weight = _array(numbers.normal(sum(math.prod(entry[-1]) for entry in instructions)))
    name = "_sub.FullyConnectedTensorProduct"
    return _tensor_product(name, before, [(elements, 0, 1)], after, instructions, weight)


def _normalized(function):
    return _module(
        "e3nn.math._normalize_activation.normalize2mom",
        {"f": function, "cst": sampled_scale(function.name), "_is_id": False},
    )


def _activation(terms, function):
    return _module(
        "e3nn.nn._activation.Activation",
        {"irreps_in": render(terms), "irreps_out": render(terms)},
        acts=_list([_normalized(function) for _ in terms]),
    )


def _plain_network(widths, numbers):
    layers = {}
    for index, (before, after) in enumerate(itertools.pairwise(widths)):
        last = index == len(widths) - 2
        attributes = {"h_in": before, "h_out": after, "var_in": 1, "var_out": 1}
        attributes["_profiling_str"] = f"Layer({before}->{after})"
        layers[f"layer{index}"] = _module(
            "e3nn.nn._fc._Layer",
            {**attributes, "act": None} if last else attributes,
            {"weight": _array(numbers.normal(before, after))},
            **({} if last else {"act": _normalized(SILU)}),
        )
    return _module("e3nn.nn._fc.FullyConnectedNet", {"hs": tuple(widths)}, **layers)


def _normalized_network(widths, numbers):
    layers = []
    for index, (before, after) in enumerate(itertools.pairwise(widths)):
        weight, bias = numbers.normal(after, before) / math.sqrt(before), numbers.normal(after)
        layers.append(
            _module(
                "torch.nn.modules.linear.Linear",
                {"in_features": before, "out_features": after},
                {"weight": _array(weight), "bias": _array(bias)},
            )
        )
        if index < len(widths) - 2:
            layers.append(
                _module(
                    "torch.nn.modules.normalization.LayerNorm",
                    {"normalized_shape": (after,), "eps": 1e-5, "elementwise_affine": True},
                    {
                        "weight": _array(1 + 0.3 * numbers.normal(after)),
                        "bias": _array(0.3 * numbers.normal(after)),
                    },
                )
            )
            layers.append(_module("torch.nn.modules.activation.SiLU", {"inplace": False}))
    return _module(
        "mace.modules.radial.RadialMLP", {"hs": tuple(widths)}, net=_list(layers, "Sequential")
    )


def _gate(after, old):
    after = parse(after)
    first = [term for term in after if term[1] == 0]
    gated = [term for term in after if term[1] > 0]
    gates = [(copies, 0, 1) for copies, _, _ in gated]
    before = render(simplify(sorted(first + gates + gated, key=lambda term: term[1:])))
    attributes = {
        "irreps_scalars": render(first),
        "irreps_gates": render(gates),
        "irreps_gated": render(gated),
        "_irreps_in": before,
        "_irreps_out": render(first + gated),
    }
    if old:
        groups = [simplify(terms) for terms in (first, gates, gated)]
        outs = tuple(render(terms) for terms in groups)
        stops = np.cumsum([len(terms) for terms in groups]).tolist()
        cut = _module(
            "e3nn.nn._extract.Extract",
            {
                "irreps_in": "+".join(outs),
                "irreps_outs": outs,
                "instructions": tuple(
                    tuple(range(stop - len(terms), stop))
                    for stop, terms in zip(stops, groups, strict=True)
                ),
                **_compiled("_compiled_forward"),
            },
        )
        return before, _module(
            "e3nn.nn._gate.Gate",
            {**attributes, "irreps_gates": outs[1]},
            sc=_module(
                "e3nn.nn._gate._Sortcut", {"irreps_outs": outs, "irreps_in": before}, cut=cut
            ),
            act_scalars=_activation(first, SILU),
            act_gates=_activation(gates, SIGMOID),
            mul=_tensor_product(
                "_sub.ElementwiseTensorProduct",
                gated,
                gates,
                gated,
                [
                    (i, i, i, "uuu", False, math.sqrt(2 * degree + 1), (copies,))
                    for i, (copies, degree, _) in enumerate(gated)
                ],
                _array([]),
            ),
        )
    count, opening = scalars(first), scalars(gates)
    slices, start, offset = [], count + opening, 0
    for copies, degree, _ in gated:
        length = copies * (2 * degree + 1)
        slices.append((start, length, 2 * degree + 1, copies, offset))
        start, offset = start + length, offset + copies
    return before, _module(
        "mace.modules.gate.GatedEquivariantBlock",
        {
            "_layout_is_ir_mul": False,
            **attributes,
            "_s_start": 0,
            "_s_len": count,
            "_g_start": count,
            "_g_len": opening,
            "_gated_info": tuple(slices),
            "_act_scalar": SILU,
            "_scalar_cst": sampled_scale(SILU.name),
            "_act_gate": SIGMOID,
            "_gate_cst": sampled_scale(SIGMOID.name),
            "_has_act_scalar": True,
            "_has_act_gate": True,
        },
    )


def _reshape(terms):
    return _module(
        "mace.modules.irreps_tools.reshape_irreps",
        {
            "irreps": render(terms),
            "cueq_config": None,
            "dims": tuple(2 * degree + 1 for _, degree, _ in terms),
            "muls": tuple(copies for copies, _, _ in terms),
        },
    )


def _interaction(settings, name, before, hidden, edge, numbers):
    """Follow ``_setup`` of the three interaction blocks, also in the order of the weights."""
    elements, attributes = len(settings.atomic_numbers), harmonic_terms(settings.l_max)
    edge = edge or before
    target = [(scalars(parse(settings.hidden)), degree, p) for _, degree, p in attributes]
    target_name, nodes = render(target), f"{elements}x0e"
    children = {}
    nonlinear = name == "RealAgnosticResidualNonLinearInteractionBlock"
    inputs = settings.bessel
    if nonlinear:
        embedded = f"{scalars(parse(before))}x0e"
        children["source_embedding"] = _linear(nodes, embedded, numbers)
        children["target_embedding"] = _linear(nodes, embedded, numbers)
        inputs += 2 * scalars(parse(before))
    children["linear_up"] = _linear(before, edge, numbers)
    children["conv_tp"], middle = _convolution(parse(edge), attributes, target)
    widths = [inputs, *settings.radial, sum(copies for copies, _, _ in middle)]
    network = _normalized_network if nonlinear else _plain_network
    children["conv_tp_weights"] = network(widths, numbers)
    tensors = {"avg_num_neighbors": _array(settings.neighbors)}
    extra = {"transpose_mul_ir": None, "transpose_ir_mul": None} if nonlinear else {}
    if settings.old_gate:
        extra["avg_num_neighbors"] = float(tensors.pop("avg_num_neighbors"))
    else:
        extra = {}
    if nonlinear:
        children["skip_tp"] = _linear(before, hidden, numbers)
        children["reshape"] = _reshape(target)
        gate_input, gate = _gate(target_name, settings.old_gate)
        children["equivariant_nonlin"] = gate
        children["linear_res"] = _linear(edge, gate_input, numbers)
        children["linear_1"] = _linear(render(middle), gate_input, numbers)
        children["linear_2"] = _linear(target_name, target_name, numbers)
        children["density_fn"] = _normalized_network([inputs, 64, 1], numbers)
        # Upstream starts from 20 and 0. Other values let both terms of the divisor matter.
        tensors |= {"alpha": _array(3.7), "beta": _array(0.9)}
        extra["irreps_nonlin"] = gate_input
    else:
        children["linear"] = _linear(render(middle), target_name, numbers)
        residual = name == "RealAgnosticResidualInteractionBlock"
        ends = (before, hidden) if residual else (target_name, target_name)
        children["skip_tp"] = _element_product(ends[0], elements, ends[1], numbers)
        children["reshape"] = _reshape(target)
    return _module(
        f"mace.modules.blocks.{name}",
        {
            "node_attrs_irreps": nodes,
            "node_feats_irreps": before,
            "edge_attrs_irreps": render(attributes),
            "edge_feats_irreps": f"{settings.bessel}x0e",
            "target_irreps": target_name,
            "hidden_irreps": hidden,
            "radial_MLP": settings.radial,
            "edge_irreps": edge,
            "cueq_config": None,
            "oeq_config": None,
            "irreps_out": target_name,
            **extra,
        },
        tensors,
        **children,
    )


def _contraction(settings, degree, elements, numbers):
    channels, components = scalars(parse(settings.hidden)), (settings.l_max + 1) ** 2
    make = reduced_table if settings.reduced else ordered_table
    orders = range(1, settings.correlation + 1)
    tables = {order: make(settings.l_max, degree, order) for order in orders}
    weights, highest = [], None
    leading = [2 * degree + 1] if degree else []
    for order in reversed(orders):
        paths = tables[order].shape[-1]
        shape = (elements, paths, channels)
        numbers.skip(*leading, *[components] * order, paths)
        numbers.skip(*shape)
        if order == settings.correlation:
            numbers.skip(10, channels, components)
            numbers.skip(10, elements)
            highest = numbers.normal(*shape) / paths
        else:
            numbers.skip(10, elements)
            numbers.skip(10, channels, *leading, *[components] * order)
            numbers.skip(10, channels, components)
            weights.append(numbers.normal(*shape) / paths)
    flags = {f"weights_{index}_zeroed": _array(False, bool) for index in range(len(weights))}
    return _module(
        "mace.modules.symmetric_contraction.Contraction",
        {
            "num_features": channels,
            "coupling_irreps": render(harmonic_terms(settings.l_max)),
            "correlation": settings.correlation,
            "graph_opt_main": skipped(GRAPH_MODULE, 90),
        },
        {
            **{f"U_matrix_{order}": _array(table) for order, table in tables.items()},
            "weights_max": _array(highest),
            **flags,
            "weights_max_zeroed": _array(False, bool),
        },
        contractions_weighting=_graphs(len(weights)),
        contractions_features=_graphs(len(weights)),
        weights=ModuleRecord(
            "torch.nn.modules.container.ParameterList",
            {"_size": len(weights)},
            {str(index): _array(weight) for index, weight in enumerate(weights)},
            {},
        ),
    )


def _product(settings, hidden, residual, numbers):
    elements = 1 if settings.one_product else len(settings.atomic_numbers)
    terms, channels = parse(hidden), scalars(parse(settings.hidden))
    inside = render([(channels, degree, p) for _, degree, p in harmonic_terms(settings.l_max)])
    contractions = [_contraction(settings, degree, elements, numbers) for _, degree, _ in terms]
    return _module(
        "mace.modules.blocks.EquivariantProductBasisBlock",
        {
            "use_sc": residual,
            "use_agnostic_product": settings.one_product,
            "cueq_config": None,
        },
        symmetric_contractions=_module(
            "mace.modules.symmetric_contraction.SymmetricContraction",
            {
                "irreps_in": inside,
                "irreps_out": hidden,
                "internal_weights": True,
                "shared_weights": None,
            },
            contractions=_list(contractions),
        ),
        linear=_linear(hidden, hidden, numbers),
    )


def _readout(settings, before, last, numbers):
    heads = len(settings.heads)
    if not last:
        block = _linear(before, f"{heads}x0e", numbers)
        return _module("mace.modules.blocks.LinearReadoutBlock", linear=block)
    inside = f"{heads * settings.readout_width}x0e"
    children = {
        "linear_1": _linear(before, inside, numbers),
        "non_linearity": _activation(parse(inside), SILU),
    }
    biases = settings.readout == "NonLinearBiasReadoutBlock"
    if biases:
        children["linear_mid"] = _linear(inside, inside, numbers, biases=True)
    children["linear_2"] = _linear(inside, f"{heads}x0e", numbers, biases=biases)
    attributes = {"hidden_irreps": inside, "num_heads": heads}
    return _module(f"mace.modules.blocks.{settings.readout}", attributes, **children)


def harmonic_terms(l_max):
    return [(1, degree, (-1) ** degree) for degree in range(l_max + 1)]


def _radial_embedding(settings, late_cutoff):
    cutoff, table = settings.cutoff, np.full(119, 0.2)
    table[list(RADII)] = list(RADII.values())
    count = np.arange(1, settings.bessel + 1)
    children = {
        "bessel_fn": _module(
            "mace.modules.radial.BesselBasis",
            tensors={
                "bessel_weights": _array(np.pi / cutoff * count),
                "r_max": _array(cutoff),
                "prefactor": _array(math.sqrt(2 / cutoff)),
            },
        )
    }
    if settings.agnesi:
        children["distance_transform"] = _module(
            "mace.modules.radial.AgnesiTransform",
            tensors={
                "q": _array(0.9183),
                "p": _array(4.5791),
                "a": _array(1.0805),
                "covalent_radii": _array(table),
            },
        )
    children["cutoff_fn"] = _module(
        "mace.modules.radial.PolynomialCutoff",
        tensors={"p": _array(settings.cutoff_power, np.int32), "r_max": _array(cutoff)},
    )
    repulsion = _module(
        "mace.modules.radial.ZBLBasis",
        tensors={
            "c": _array([0.1818, 0.5099, 0.2802, 0.02817]),
            "p": _array(settings.cutoff_power, np.int32),
            "covalent_radii": _array(table),
            "a_exp": _array(0.300),
            "a_prefactor": _array(0.4543),
        },
    )
    attributes = {"out_dim": settings.bessel, "apply_cutoff": not late_cutoff}
    block = _module("mace.modules.blocks.RadialEmbeddingBlock", attributes, **children)
    return block, repulsion


def random_record(settings, numbers=None):
    """Return the module tree of an upstream model with random weights.

    Args:
        settings: Settings of the model.
        numbers: Source of the weights. The calls have the order of the upstream constructor.
    """
    numbers = numbers or RandomNumbers(0)
    heads, elements = len(settings.heads), len(settings.atomic_numbers)
    hidden = render(parse(settings.hidden))
    first_features = f"{scalars(parse(hidden))}x0e"
    names = [settings.first] + [settings.later] * (settings.layers - 1)
    late = "RealAgnosticResidualNonLinearInteractionBlock" in names
    late = late if settings.apply_cutoff is None else not settings.apply_cutoff
    attributes = {
        "heads": settings.heads,
        "lammps_mliap": False,
        "apply_cutoff": not late,
        "edge_irreps": settings.edge,
        "use_reduced_cg": settings.reduced,
        "use_agnostic_product": settings.one_product,
        "use_so3": False,
        "use_last_readout_only": False,
    }
    if not settings.old_gate:
        attributes |= {
            "use_edge_irreps_first": settings.edge_first,
            "keep_last_layer_irreps": False,
        }
    children = {
        "node_embedding": _module(
            "mace.modules.blocks.LinearNodeEmbeddingBlock",
            linear=_linear(f"{elements}x0e", first_features, numbers),
        )
    }
    children["radial_embedding"], repulsion = _radial_embedding(settings, late)
    if settings.repulsion:
        attributes["pair_repulsion"] = True
        children["pair_repulsion_fn"] = repulsion
    children["spherical_harmonics"] = _module(
        "e3nn.o3._spherical_harmonics.SphericalHarmonics",
        {
            "normalize": True,
            "normalization": "component",
            "irreps_in": "1x1o",
            "irreps_out": render(harmonic_terms(settings.l_max)),
            "_ls_list": tuple(range(settings.l_max + 1)),
            "_lmax": settings.l_max,
            "_is_range_lmax": True,
            "_prof_str": f"spherical_harmonics({list(range(settings.l_max + 1))})",
        },
    )
    references = settings.references
    if references is None:
        references = -1.5 * np.arange(1, heads * elements + 1).reshape(heads, elements)
    children["atomic_energies_fn"] = _module(
        "mace.modules.blocks.AtomicEnergiesBlock",
        tensors={"atomic_energies": _array(references)},
    )
    interactions, products, readouts = [], [], []
    for index, name in enumerate(names):
        last = index == settings.layers - 1
        before = hidden if index else first_features
        after = first_features if last else hidden
        edge = render(parse(settings.edge)) if settings.edge else None
        if index == 0 and edge:
            edge = f"{scalars(parse(edge))}x0e" if settings.edge_first else None
        interactions.append(_interaction(settings, name, before, after, edge, numbers))
        residual = index > 0 or "Residual" in name
        products.append(_product(settings, after, residual, numbers))
        # With a single layer upstream uses the linear readout.
        readouts.append(_readout(settings, after, last and index > 0, numbers))
    children["interactions"] = _list(interactions)
    children["products"] = _list(products)
    children["readouts"] = _list(readouts)
    if settings.kind == "ScaleShiftMACE":
        scale = settings.scale or tuple(0.7 + 0.4 * index for index in range(heads))
        shift = settings.shift or tuple(0.2 - 0.3 * index for index in range(heads))
        children["scale_shift"] = _module(
            "mace.modules.blocks.ScaleShiftBlock",
            tensors={"scale": _array(scale), "shift": _array(shift)},
        )
    tensors = {
        "atomic_numbers": _array(settings.atomic_numbers, np.int64),
        "r_max": _array(settings.cutoff),
        "num_interactions": _array(settings.layers, np.int64),
    }
    return ModuleRecord(f"mace.modules.models.{settings.kind}", attributes, tensors, children)


def find(record, path):
    """Return the module at a path with dots."""
    for name in path.split(".") if path else ():
        record = record.children[name]
    return record


def with_type(record, dtype):
    """Return the tree with all real tensors in another type."""
    return ModuleRecord(
        record.kind,
        dict(record.attributes),
        {
            name: _array(array, dtype if array.dtype.kind == "f" else array.dtype)
            for name, array in record.tensors.items()
        },
        {name: with_type(child, dtype) for name, child in record.children.items()},
    )


def parameter_count(record):
    """Count the weights that upstream trains, without its constant buffers."""
    names = ("weight", "bias", "weights_max", "alpha", "beta")
    return sum(
        array.size
        for _, module in record.walk()
        for name, array in module.tensors.items()
        if name in names or _kind(module) == "ParameterList"
    )


# Evaluation


def _sigmoid(x):
    """Return the logistic function without an overflow, also for complex numbers."""
    positive = x.real >= 0
    small = np.exp(np.where(positive, -x, x))
    return np.where(positive, 1, small) / (1 + small)


FUNCTIONS = {SILU.name: lambda x: x * _sigmoid(x), SIGMOID.name: _sigmoid, "torch.tanh": np.tanh}


def _kind(record):
    return record.kind.rpartition(".")[2]


def _tensor(record, name):
    array = record.tensors[name]
    return array.astype(np.float64) if array.dtype.kind == "f" else array


def _apply_linear(record, values):
    before, after = parse(record.attributes["irreps_in"]), parse(record.attributes["irreps_out"])
    parts, weights, start = split(values, before), _tensor(record, "weight"), 0
    results = empty(len(values), after, values.dtype)
    inputs = [sum(copies for copies, *kind in before if kind == list(term[1:])) for term in after]
    for (part, (copies, *kind)), (o, (width, *to)) in itertools.product(
        zip(parts, before, strict=True), enumerate(after)
    ):
        if kind == to:
            weight = weights[start : start + copies * width].reshape(copies, width)
            start += copies * width
            results[o] += np.einsum("uw,zui->zwi", weight, part) / math.sqrt(inputs[o])
    assert start == weights.size
    bias, start = _tensor(record, "bias"), 0
    for result, (width, *to) in zip(results, after, strict=True):
        if bias.size and to == [0, 1]:
            result += bias[start : start + width, None]
            start += width
    assert start == bias.size
    return join(results)


def _apply_convolution(record, features, attributes, weights):
    first, second = parse(record.attributes["irreps_in1"]), parse(record.attributes["irreps_in2"])
    found = convolution_paths(first, second, parse(record.attributes["irreps_out"]))
    features, attributes = split(features, first), split(attributes, second)
    results, start = [], 0
    for i, j, (copies, degree, _) in found:
        symbol = math.sqrt(2 * degree + 1) * wigner_3j(first[i][1], second[j][1], degree)
        weight = weights[:, start : start + copies]
        start += copies
        results.append(
            np.einsum("zu,ijk,zui,zj->zuk", weight, symbol, features[i], attributes[j][:, 0])
        )
    assert start == weights.shape[1]
    return join(results)


def _apply_element_product(record, features, attributes):
    before, after = parse(record.attributes["irreps_in1"]), parse(record.attributes["irreps_out"])
    elements, weights, start = attributes.shape[1], _tensor(record, "weight"), 0
    results = empty(len(features), after, features.dtype)
    for (part, (copies, *kind)), (o, (width, *to)) in itertools.product(
        zip(split(features, before), before, strict=True), enumerate(after)
    ):
        if kind == to:
            count = copies * elements * width
            weight = weights[start : start + count].reshape(copies, elements, width)
            start += count
            value = np.einsum("uvw,zui,zv->zwi", weight, part, attributes)
            results[o] += value / math.sqrt(copies * elements)
    assert start == weights.size
    return join(results)


def _apply_normalized(record, values):
    values = FUNCTIONS[record.attributes["f"].name](values)
    return values if record.attributes["_is_id"] else values * record.attributes["cst"]


def _apply_activation(record, values):
    acts = record.children["acts"].children.values()
    parts, start = [], 0
    for (copies, *_), act in zip(parse(record.attributes["irreps_in"]), acts, strict=True):
        parts.append(_apply_normalized(act, values[:, start : start + copies]))
        start += copies
    return np.concatenate(parts, axis=1)


def _apply_network(record, values):
    if _kind(record) == "FullyConnectedNet":
        for layer in record.children.values():
            inputs, before, after = (layer.attributes[n] for n in ("h_in", "var_in", "var_out"))
            weight = _tensor(layer, "weight")
            if "act" in layer.children:
                values = values @ (weight / math.sqrt(inputs * before))
                values = _apply_normalized(layer.children["act"], values) * math.sqrt(after)
            else:
                values = values @ (weight / math.sqrt(inputs * before / after))
        return values
    for layer in record.children["net"].children.values():
        kind = _kind(layer)
        if kind == "Linear":
            values = values @ _tensor(layer, "weight").T + _tensor(layer, "bias")
        elif kind == "LayerNorm":
            shifted = values - np.mean(values, axis=-1, keepdims=True)
            variance = np.mean(shifted**2, axis=-1, keepdims=True)
            values = shifted / np.sqrt(variance + layer.attributes["eps"])
            values = values * _tensor(layer, "weight") + _tensor(layer, "bias")
        else:
            assert kind == "SiLU"
            values = FUNCTIONS[SILU.name](values)
    return values


def _apply_gate(record, values):
    names = ("irreps_scalars", "irreps_gates", "irreps_gated")
    first, gates, gated = (parse(record.attributes[name]) for name in names)
    count, opening = scalars(first), scalars(gates)
    direct, gate = values[:, :count], values[:, count : count + opening]
    if _kind(record) == "Gate":
        direct = _apply_activation(record.children["act_scalars"], direct)
        gate = _apply_activation(record.children["act_gates"], gate)
    else:
        a = record.attributes
        direct = FUNCTIONS[a["_act_scalar"].name](direct) * a["_scalar_cst"]
        gate = FUNCTIONS[a["_act_gate"].name](gate) * a["_gate_cst"]
    results, start = [direct[..., None]], 0
    for part, (copies, *_) in zip(split(values[:, count + opening :], gated), gated, strict=True):
        results.append(part * gate[:, start : start + copies, None])
        start += copies
    return join(results)


def _envelope(distance, cutoff, p):
    x = distance / cutoff
    value = (
        1
        - (p + 1) * (p + 2) / 2 * x**p
        + p * (p + 2) * x ** (p + 1)
        - p * (p + 1) / 2 * x ** (p + 2)
    )
    return value * (distance.real < cutoff)


def _radial_features(record, distance, first, second):
    """Return the basis and the cutoff that still has to be applied, or None."""
    parts = record.children
    p = int(parts["cutoff_fn"].tensors["p"])
    cutoff = _envelope(distance, _tensor(parts["cutoff_fn"], "r_max"), p)
    if "distance_transform" in parts:
        transform = parts["distance_transform"]
        assert _kind(transform) == "AgnesiTransform"
        radii = _tensor(transform, "covalent_radii")
        a, p, q = (_tensor(transform, name) for name in "apq")
        ratio = distance / (0.5 * (radii[first] + radii[second]))
        distance = 1 / (1 + a * ratio**q / (1 + ratio ** (q - p)))
    basis = parts["bessel_fn"]
    assert _kind(basis) == "BesselBasis"
    waves = np.sin(_tensor(basis, "bessel_weights") * distance[:, None])
    values = _tensor(basis, "prefactor") * waves / distance[:, None]
    if not record.attributes.get("apply_cutoff", True):
        return values, cutoff
    return values * cutoff[:, None], None


def _repulsion(record, distance, first, second):
    """Return half of the repulsion of each edge."""
    radii, power = _tensor(record, "covalent_radii"), _tensor(record, "a_exp")
    length = _tensor(record, "a_prefactor") * 0.529 / (first**power + second**power)
    x = distance / length
    c = _tensor(record, "c")
    screen = sum(k * np.exp(-s * x) for k, s in zip(c, (3.2, 0.9423, 0.4028, 0.2016), strict=True))
    value = 14.3996 * first * second / distance * screen
    p = int(record.tensors["p"])
    return 0.5 * value * _envelope(distance, radii[first] + radii[second], p)


def _sum_edges(values, receiver, count):
    total = np.zeros((count, *values.shape[1:]), values.dtype)
    np.add.at(total, receiver, values)
    return total


def _interact(block, attributes, features, angular, radial, cutoff, sender, receiver):
    """Return the density of each atom and the residual that skips the products."""
    kind, part = _kind(block), block.children
    count, residual = len(features), None
    given = features
    features = _apply_linear(part["linear_up"], features)
    nonlinear = kind == "RealAgnosticResidualNonLinearInteractionBlock"
    if nonlinear:
        source = _apply_linear(part["source_embedding"], attributes)[sender]
        target = _apply_linear(part["target_embedding"], attributes)[receiver]
        radial = np.concatenate([radial, source, target], axis=1)
    weights = _apply_network(part["conv_tp_weights"], radial)
    if cutoff is not None:
        weights = weights * cutoff[:, None]
    message = _apply_convolution(part["conv_tp"], features[sender], angular, weights)
    message = _sum_edges(message, receiver, count)
    if nonlinear:
        density = np.tanh(_apply_network(part["density_fn"], radial) ** 2)
        if cutoff is not None:
            density = density * cutoff[:, None]
        density = _sum_edges(density, receiver, count)
        divisor = density * _tensor(block, "beta") + _tensor(block, "alpha")
        message = _apply_linear(part["linear_1"], message) / divisor
        message = _apply_gate(
            part["equivariant_nonlin"], message + _apply_linear(part["linear_res"], features)
        )
        message = _apply_linear(part["linear_2"], message)
        residual = _apply_linear(part["skip_tp"], given)
    else:
        message = _apply_linear(part["linear"], message) / _tensor(block, "avg_num_neighbors")
        if kind == "RealAgnosticResidualInteractionBlock":
            residual = _apply_element_product(part["skip_tp"], given, attributes)
        else:
            assert kind == "RealAgnosticInteractionBlock"
            message = _apply_element_product(part["skip_tp"], message, attributes)
    pieces = split(message, parse(part["reshape"].attributes["irreps"]))
    return np.concatenate(pieces, axis=-1), residual


def _contract(record, density, attributes):
    """Apply all products of one output degree, highest order first as in a Horner scheme."""
    order = record.attributes["correlation"]
    later = record.children["weights"].tensors
    weights = [_tensor(record, "weights_max")]
    weights += [later[str(index)].astype(np.float64) for index in range(order - 1)]
    results = []
    for values, selector in zip(density, attributes, strict=True):
        total = 0
        for step, weight in enumerate(weights):
            table = _tensor(record, f"U_matrix_{order - step}")
            mixed = np.tensordot(table, np.einsum("e,ekc->kc", selector, weight), axes=1)
            total = np.einsum("...ic,ci->...c", mixed + total, values)
        # The channel comes before the component of the result.
        results.append(np.moveaxis(total, -1, 0).ravel())
    return np.array(results)


def _multiply(block, density, residual, attributes):
    if block.attributes.get("use_agnostic_product", False):
        attributes = np.ones((len(density), 1))
    parts = block.children["symmetric_contractions"].children["contractions"].children.values()
    values = np.concatenate([_contract(part, density, attributes) for part in parts], axis=1)
    values = _apply_linear(block.children["linear"], values)
    return values + residual if block.attributes["use_sc"] and residual is not None else values


def head_mask(count, width, heads, head):
    """Keep the block of neighboring channels that belongs to one head."""
    mask = np.zeros((count, width // heads, heads))
    mask[:, :, head] = 1
    return mask.transpose(0, 2, 1).reshape(count, width)


def _read(block, values, head, old_mask):
    kind, part = _kind(block), block.children
    if kind == "LinearReadoutBlock":
        return _apply_linear(part["linear"], values)[:, head]
    assert kind in ("NonLinearReadoutBlock", "NonLinearBiasReadoutBlock")
    heads = block.attributes.get("num_heads", 1)
    layers = ("linear_1", "linear_mid") if "linear_mid" in part else ("linear_1",)
    for name in layers:
        values = _apply_activation(part["non_linearity"], _apply_linear(part[name], values))
        if heads > 1 and (name == layers[-1] or not old_mask):
            values = values * head_mask(*values.shape, heads, head)
    return _apply_linear(part["linear_2"], values)[:, head]


def edge_vectors(positions, cell, sender, receiver, shifts):
    """Return the vectors from the sender to the image of the receiver."""
    return positions[receiver] - positions[sender] + shifts @ cell


def _edges(positions, cell, cutoff):
    """List all ordered pairs and images within the cutoff."""
    count, reach = len(positions), (0, 0, 0)
    if np.any(cell):
        heights = 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
        spread = np.ptp(positions @ np.linalg.inv(cell), axis=0)
        reach = np.ceil(cutoff / heights + spread).astype(int)
    images = np.array(list(itertools.product(*(range(-n, n + 1) for n in reach))))
    grids = np.indices((count, count, len(images)))
    sender, receiver, image = (grid.ravel() for grid in grids)
    shifts = images[image].astype(float)
    vectors = edge_vectors(positions, cell, sender, receiver, shifts)
    distance = np.linalg.norm(vectors, axis=1)
    keep = (distance < cutoff) & ((sender != receiver) | np.any(shifts != 0, axis=1))
    return sender[keep], receiver[keep], shifts[keep]


def head_index(record, head):
    """Return the position of a head and refuse a choice that is missing or unknown."""
    names = tuple(record.attributes.get("heads", ("Default",)))
    if head is None and len(names) == 1:
        return 0
    if head not in names:
        raise ValueError(f"Choose one of the heads {', '.join(names)}, not {head}")
    return names.index(head)


def _atom_energies(record, numbers, positions, cell, edges, head, old_mask=False):
    """Return the parts of the energy of each atom."""
    part = record.children
    species = [record.tensors["atomic_numbers"].tolist().index(number) for number in numbers]
    attributes = np.eye(len(record.tensors["atomic_numbers"]))[species]
    sender, receiver, shifts = edges
    vectors = edge_vectors(positions, cell, sender, receiver, shifts)
    distance = np.sqrt(np.sum(vectors * vectors, axis=1))
    lmax = part["spherical_harmonics"].attributes["_lmax"]
    units = vectors / distance[:, None]
    angular = np.concatenate([harmonics(units, degree) for degree in range(lmax + 1)], axis=1)
    ends = numbers[sender], numbers[receiver]
    radial, cutoff = _radial_features(part["radial_embedding"], distance, *ends)
    references = np.atleast_2d(_tensor(part["atomic_energies_fn"], "atomic_energies"))
    result = {"reference": attributes @ references[head]}
    result["repulsion"] = np.zeros(len(numbers), complex)
    if "pair_repulsion_fn" in part:
        values = _repulsion(part["pair_repulsion_fn"], distance, *ends)
        result["repulsion"] = _sum_edges(values, receiver, len(numbers))
    features = _apply_linear(part["node_embedding"].children["linear"], attributes + 0j)
    kept = []
    layers = (part[name].children.values() for name in ("interactions", "products"))
    for interaction, product in zip(*layers, strict=True):
        density, residual = _interact(
            interaction, attributes, features, angular, radial, cutoff, sender, receiver
        )
        features = _multiply(product, density, residual, attributes)
        kept.append(features)
    readouts = list(part["readouts"].children.values())
    if len(readouts) == 1:
        kept = kept[-1:]
    result["network"] = sum(
        _read(block, values, head, old_mask) for block, values in zip(readouts, kept, strict=True)
    )
    inside = result["network"] + result["repulsion"]
    if _kind(record) == "ScaleShiftMACE":
        block = part["scale_shift"]
        scale, shift = (np.atleast_1d(_tensor(block, name))[head] for name in ("scale", "shift"))
        inside = scale * inside + shift
    else:
        assert _kind(record) == "MACE"
    result["total"] = result["reference"] + inside
    return result


@dataclass(frozen=True)
class Evaluation:
    """Results in eV and Angstrom.

    Attributes:
        atoms: Complete energy of each atom with reference energy, repulsion, scale and shift.
        parts: Reference energy, repulsion and network output of each atom before the scale.
        forces: Negative derivatives by the positions.
        virial: Negative derivative by a symmetric strain, the sign of upstream.
    """

    atoms: np.ndarray
    parts: dict
    forces: np.ndarray
    virial: np.ndarray

    @property
    def energy(self):
        return float(np.sum(self.atoms))


def energies(record, numbers, positions, cell=None, head=None):
    """Return the complete energy of each atom without derivatives."""
    numbers, positions = np.asarray(numbers), np.asarray(positions, dtype=float)
    cell = np.zeros((3, 3)) if cell is None else np.asarray(cell, dtype=float)
    edges = _edges(positions, cell, float(record.tensors["r_max"]))
    index = head_index(record, head)
    return _atom_energies(record, numbers, positions + 0j, cell, edges, index)["total"].real


def derivatives(function, positions, cell):
    """Return forces and virial of a sum of energies from steps along the imaginary axis."""

    def slope(moved, strain):
        energies = function(moved + moved @ strain, cell + cell @ strain)
        return np.sum(energies).imag / STEP

    forces, virial = np.zeros_like(positions), np.zeros((3, 3))
    for place in np.ndindex(positions.shape):
        moved = positions + 0j
        moved[place] += 1j * STEP
        forces[place] = -slope(moved, np.zeros((3, 3)))
    for a, b in itertools.combinations_with_replacement(range(3), 2):
        strain = np.zeros((3, 3), complex)
        strain[a, b] += 0.5j * STEP
        strain[b, a] += 0.5j * STEP
        virial[a, b] = virial[b, a] = -slope(positions + 0j, strain)
    return forces, virial


def evaluate(record, numbers, positions, cell=None, head=None, old_mask=False):
    """Evaluate a stored model for one structure.

    Args:
        record: Module tree of a ``MACE`` or ``ScaleShiftMACE``.
        numbers: Atomic numbers.
        positions: Positions in Angstrom.
        cell: Lattice vectors in rows, or None for a molecule.
        head: Name of the head. A model with one head needs no name.
        old_mask: Mask the hidden channels of other heads as in mace-torch 0.3.14, which does so
            only after the last hidden layer. Later versions mask every hidden layer.
    """
    numbers, positions = np.asarray(numbers), np.asarray(positions, dtype=float)
    cell = np.zeros((3, 3)) if cell is None else np.asarray(cell, dtype=float)
    edges = _edges(positions, cell, float(record.tensors["r_max"]))
    index = head_index(record, head)

    def parts(moved, strained):
        return _atom_energies(record, numbers, moved, strained, edges, index, old_mask)

    still = {name: value.real for name, value in parts(positions + 0j, cell).items()}
    forces, virial = derivatives(lambda *moved: parts(*moved)["total"], positions, cell)
    return Evaluation(still.pop("total"), still, forces, virial)


# Recorded numbers of upstream


# Energies, forces and stresses that upstream records for a model that it builds from the seed
# 20260810 and never trains: `mace/tests/golden/references/tiny_mace_e3nn_cpu_fp64.json` and
# `mace/tests/golden/fixtures/*.xyz` at commit 79e484ac, MIT License, ACEsuit. The weights are not
# stored there. They follow from the seed.
TINY = Settings(
    kind="MACE",
    hidden="16x0e+16x1o",
    l_max=2,
    correlation=3,
    radial=(64, 64, 64),
    bessel=8,
    cutoff=3.5,
    cutoff_power=5,
    repulsion=True,
    readout_width=8,
    neighbors=8.0,
    references=(-1.5, -5.25, -8.75),
)
RECORDED = {
    "short dimer": {
        "numbers": [6, 8],
        "positions": [[0, 0, 0], [0, 0, 0.62]],
        "energies": [0.19583362365333734, -3.3259539115582983],
        "forces": [[0, 0, -81.4623127079839], [0, 0, 81.4623127079839]],
    },
    "slab": {
        "numbers": [6, 8, 6, 1],
        "positions": [
            [0.30973393, 0.37079747, 0.19706319],
            [2.27804517, 0.54135334, 0.34158802],
            [0.52615052, 2.33688945, 1.54426787],
            [2.50675500, 2.21299481, 1.66164688],
        ],
        "cell": [[4, 0, 0], [0, 4, 0], [0, 0, 12]],
        "energies": [-5.245416445777622, -8.7601623608898, -5.252902072732683, -1.4898387027610482],
        "forces": [
            [0.00161650879330804, 0.00905663910393515, 0.02331626973011662],
            [-0.002573472015574188, -0.028746304299915957, -0.01345620167652025],
            [-0.005179499346067454, 5.981375545001345e-05, -0.02065806240880169],
            [0.006136462568333603, 0.019629851440530796, 0.010797994355205325],
        ],
        "stress": [
            [0.0001487945962325653, -1.305825735241757e-05, -8.52909701686082e-06],
            [-1.305825735241757e-05, 0.00022951823789919203, -0.00012851868169854908],
            [-8.52909701686082e-06, -0.00012851868169854908, 7.271264166285796e-05],
        ],
    },
    "triclinic crystal": {
        "numbers": [8, 6, 1, 8, 6, 1],
        "positions": [
            [0.38660089, 0.43419621, 0.35159478],
            [2.78956776, 0.91253001, 2.25688203],
            [1.34772579, 2.80883417, 2.34990180],
            [3.34863251, 2.60399222, 0.16497031],
            [1.93038522, 1.75522364, 1.32543608],
            [4.90039750, 4.21908802, 3.49690121],
        ],
        "cell": [[4.3, 0, 0], [1.05, 4.1, 0], [0.65, 0.85, 4.45]],
        "energies": [
            -8.75491701477195,
            -5.223745497604806,
            -1.486221368854727,
            -8.75824134292011,
            -5.211838637545303,
            -1.482279193297557,
        ],
        "forces": [
            [0.010587713783931101, -0.0036882355295639485, 0.009582631787307817],
            [0.014122166133935571, -0.03002900303357072, 0.016336396338137125],
            [-0.008317307110546259, 0.01675948011796054, -0.0048902626272549436],
            [0.0047646990214510986, 0.009895122894551914, -0.011664163819428542],
            [-0.02520301118068075, 0.04465180462363881, -0.06127872386668802],
            [0.004045739351909236, -0.037589169073016584, 0.05191412218792656],
        ],
        "stress": [
            [-0.0001900552285456206, 0.0010272642273425248, -0.0012356384224181136],
            [0.0010272642273425248, -0.00016022260473718924, 0.00027054180635431585],
            [-0.0012356384224181136, 0.00027054180635431585, -0.000443606390342778],
        ],
    },
    "water": {
        "numbers": [8, 1, 1] * 3,
        "positions": [
            [0.00973393, -0.02920253, 0.11606319],
            [-0.02195483, 0.75435334, -0.48541198],
            [-0.02384948, -0.77611055, -0.48273213],
            [2.90675500, 0.36299481, 0.28064688],
            [2.84459014, 1.15648243, -0.28337594],
            [2.82626500, -0.39294132, -0.25973253],
            [1.32201099, 2.59823609, -0.31689857],
            [1.30212991, 3.38121799, -0.94890892],
            [1.32324612, 1.84669261, -0.92112220],
        ],
        "energies": [
            -8.730757993844211,
            -1.4747269193897161,
            -1.4785435983473079,
            -8.72960221312568,
            -1.473634920724663,
            -1.4768069378702549,
            -8.734530231123898,
            -1.4821855926844332,
            -1.4688146919520693,
        ],
        "forces": [
            [0.01700792632595901, 0.0289256350742563, 0.14384772743250895],
            [-0.052960329025109075, 0.05133297278271308, -0.04707841577698456],
            [0.004994530691705181, -0.10842342605484656, -0.08323757753460234],
            [0.01842156112657619, 0.11139653576428996, 0.20256718116001943],
            [0.07151380330108635, 0.07476031746381097, -0.03932323900728657],
            [-0.031059524416909876, -0.22489425162908466, -0.14223453241404665],
            [-0.015354204642143243, 0.03500428187380024, 0.1374206435630527],
            [-0.0031736690461882577, 0.0839433207559469, -0.05986204974495078],
            [-0.009390094314976281, -0.05204538603088621, -0.1120997376777102],
        ],
    },
}


# One training step of the same model that upstream records in
# `mace/tests/golden/references/tiny_mace_train_step_grad_fp64.json`. The structures and labels are
# the first four of `mace/tests/golden/fixtures/tiny_train.xyz` that are no isolated atoms, in a
# periodic cube of 5 Angstrom. Same commit and license as above. `mace/tests/golden/train_step.py`
# defines the digest of each gradient: its sum, the sum of its absolute values, the sum of its
# squares, and its product with ``cos(k + 1)`` over the flat index ``k``, which shows a wrong order.
TRAINING_STEP = {
    "loss": 24.723692968766137,
    "norm": 1.3171696106763509,
    "numbers": [8, 6, 1, 1],
    "cell": [[5, 0, 0], [0, 5, 0], [0, 0, 5]],
    "frames": [
        {
            "energy": 2.7844970632318775,
            "positions": [
                [-0.16104531, -0.00364571, -0.12549214],
                [1.30563514, -0.00748041, -0.03637436],
                [-0.36305952, 0.99016715, -0.03484463],
                [2.02389695, 0.96227140, 0.98636480],
            ],
            "forces": [
                [-0.17450723, 0.13739164, -0.52640288],
                [-0.51892605, -0.14326555, 0.13757039],
                [0.41336364, 0.09051342, 0.01125941],
                [1.03920612, -0.34376125, -1.12580754],
            ],
        },
        {
            "energy": -1.187302237909282,
            "positions": [
                [-0.09598886, 0.31508212, 0.13550947],
                [1.08644764, 0.10407140, 0.00770221],
                [-0.63721159, 0.85777994, -0.16758926],
                [1.80016221, 0.73127490, 0.82536530],
            ],
            "forces": [
                [0.01459713, -0.79591687, -0.30110426],
                [-1.05047276, 0.26560070, 0.24684055],
                [-0.23105508, -0.29616146, -0.67354646],
                [-0.14907188, -0.80185377, -0.24950572],
            ],
        },
        {
            "energy": 1.352742767520377,
            "positions": [
                [0.03570964, 0.01884868, 0.11062125],
                [1.45818744, 0.20429633, 0.03663793],
                [-0.51222324, 0.94266018, -0.11140206],
                [1.82577618, 0.85221885, 0.49662110],
            ],
            "forces": [
                [-0.20490510, -0.44246631, -0.67646659],
                [-1.58116734, 0.41728671, -0.78490599],
                [0.52305237, 0.40424691, -0.24996810],
                [-0.10867356, 0.09985527, -0.09406357],
            ],
        },
        {
            "energy": -1.1714300638080137,
            "positions": [
                [-0.00883703, -0.16716949, 0.23053292],
                [1.28760441, -0.03943653, -0.01607828],
                [-0.30694604, 0.88265449, 0.11229836],
                [1.98398793, 0.91050765, 0.67215602],
            ],
            "forces": [
                [0.14225820, 0.80092023, 0.49840438],
                [-0.50621103, 0.74048924, 0.33241230],
                [-0.33538418, -0.47738009, -0.19101495],
                [0.14041632, -0.17757632, 0.78881660],
            ],
        },
    ],
    "gradients": {
        "interactions.0.conv_tp_weights.layer0.weight": (
            (8, 64),
            (-0.18997803941908892, 6.319428825870839, 0.20160784769931583, 0.44472347670545276),
        ),
        "interactions.0.conv_tp_weights.layer1.weight": (
            (64, 64),
            (2.512040442898427, 13.833957785627442, 0.1292873228115174, 0.021013464349724648),
        ),
        "interactions.0.conv_tp_weights.layer2.weight": (
            (64, 64),
            (1.7525880505121019, 10.157282996131347, 0.08394589600139193, 0.10776017442424035),
        ),
        "interactions.0.conv_tp_weights.layer3.weight": (
            (64, 48),
            (-0.07605038224898902, 5.497110282875777, 0.050669036317179506, -0.07121129329884561),
        ),
        "interactions.0.linear.weight": (
            (768,),
            (-0.3043713430198708, 4.907302867731019, 0.18796159338890506, -0.21626451246534098),
        ),
        "interactions.0.linear_up.weight": (
            (256,),
            (-0.34459169512989396, 3.2620582614336477, 0.09730369092301402, -0.18003883485439082),
        ),
        "interactions.0.skip_tp.weight": (
            (2304,),
            (0.3169792834920432, 8.874599965953632, 0.25616877004654365, -0.7118469692231979),
        ),
        "interactions.1.conv_tp_weights.layer0.weight": (
            (8, 64),
            (
                0.020099579887882055,
                0.46377874195377106,
                0.0009163680219055518,
                0.003557809025407012,
            ),
        ),
        "interactions.1.conv_tp_weights.layer1.weight": (
            (64, 64),
            (
                -0.007150619968668111,
                0.9714821469554223,
                0.0005609712645350037,
                0.005955541736772447,
            ),
        ),
        "interactions.1.conv_tp_weights.layer2.weight": (
            (64, 64),
            (-0.027349008990623213, 1.073136013070855, 0.0006950949630121787, 0.0210534156385648),
        ),
        "interactions.1.conv_tp_weights.layer3.weight": (
            (64, 112),
            (0.00956977136207154, 0.7585535320220602, 0.000704192792885085, 0.009889453687680794),
        ),
        "interactions.1.linear.weight": (
            (1792,),
            (0.007330266115359961, 0.300326251207717, 0.0008011041614917982, 0.00306931965217726),
        ),
        "interactions.1.linear_up.weight": (
            (512,),
            (
                0.014333561599688592,
                0.47616440471634836,
                0.0012675716552094146,
                -0.031005120862511823,
            ),
        ),
        "interactions.1.skip_tp.weight": (
            (768,),
            (-0.3107262296678711, 2.983048916321393, 0.04049900569783452, -0.21607064443313423),
        ),
        "node_embedding.linear.weight": (
            (48,),
            (-1.0883982688367986, 1.669073753003537, 0.08479060579726687, 0.032511598123534075),
        ),
        "products.0.linear.weight": (
            (512,),
            (-0.056620360334816336, 4.4628793872715, 0.21483313844759494, 0.1725189885863865),
        ),
        "products.0.symmetric_contractions.contractions.0.weights.0": (
            (3, 3, 16),
            (-0.19013639660002252, 0.6917236566587929, 0.025399295103056614, -0.005301030020950739),
        ),
        "products.0.symmetric_contractions.contractions.0.weights.1": (
            (3, 1, 16),
            (-0.26998435856101666, 1.8614180891078345, 0.19693101421564338, -0.15638708038688787),
        ),
        "products.0.symmetric_contractions.contractions.0.weights_max": (
            (3, 11, 16),
            (
                -0.008617032353705728,
                0.12653759580996612,
                0.0004878789754982739,
                -0.02120415589826926,
            ),
        ),
        "products.0.symmetric_contractions.contractions.1.weights.0": (
            (3, 4, 16),
            (
                0.0003934245883528576,
                0.02150047235281103,
                7.351161286516038e-06,
                0.0006103927935743618,
            ),
        ),
        "products.0.symmetric_contractions.contractions.1.weights.1": (
            (3, 1, 16),
            (0.031593024098252466, 0.12320246291840056, 0.0006088692928685974, 0.01963835748867517),
        ),
        "products.0.symmetric_contractions.contractions.1.weights_max": (
            (3, 21, 16),
            (
                -0.00015768166123611318,
                0.006131065085020816,
                3.2460454429558395e-07,
                9.9207621932206e-05,
            ),
        ),
        "products.1.linear.weight": (
            (256,),
            (
                0.060234684364244666,
                0.31568822992905743,
                0.0009416201170864774,
                -0.008981678461337062,
            ),
        ),
        "products.1.symmetric_contractions.contractions.0.weights.0": (
            (3, 3, 16),
            (
                0.001254752533560361,
                0.0026322075762417307,
                2.5251591592984465e-07,
                -0.0007224068100614193,
            ),
        ),
        "products.1.symmetric_contractions.contractions.0.weights.1": (
            (3, 1, 16),
            (0.028055832296053244, 0.11424604146022257, 0.0008960105252983465, 0.00497721852257129),
        ),
        "products.1.symmetric_contractions.contractions.0.weights_max": (
            (3, 11, 16),
            (
                6.7691527446194284e-06,
                3.633692182454232e-05,
                2.115569564904448e-11,
                -1.7930559284438015e-06,
            ),
        ),
        "readouts.0.linear.weight": (
            (16,),
            (-0.33148713129442764, 0.9206585058890172, 0.09931956738573507, -0.15866415043112714),
        ),
        "readouts.1.linear_1.weight": (
            (128,),
            (-0.3155355247337176, 1.0806096022246607, 0.029664320118432994, -0.0062879628363154555),
        ),
        "readouts.1.linear_2.weight": (
            (8,),
            (0.018021989171437644, 0.4017072273273972, 0.028667069263164556, 0.18155156955885096),
        ),
    },
}


def tiny_record():
    """Return the model that belongs to the recorded numbers.

    ``tiny_scaleshift``, the other small model of upstream, was trained. Its weights do not follow
    from its seed, so its recorded energies cannot be used here.
    """
    return random_record(TINY, SeededNumbers(20260810))
