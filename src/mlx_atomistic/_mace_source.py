"""Settings and parameters of a MACE model that its authors have stored.

`read_mace` turns the module tree of an upstream model into a `MACEConfig` and the parameters of
`MACEModel`. It knows the upstream classes and no file format. It first reads and checks every
setting and every tensor, and it refuses what our network cannot represent before it calculates
anything. Nothing is ignored in silence: a part of the tree that this module does not know is an
error, and the result lists the use of each tensor.

The upstream network differs from ours in its conventions, not in its equations:

- Edge vectors point from the neighbor to the atom, and the polar axis of the harmonics is y.
  `basis_change` turns our density of each degree into theirs. Both networks couple features and
  harmonics with positive multiples of the integral of three harmonics, so no other sign appears.
- Products of densities come from tables in the model. The tables span the same space as our
  products, and the weights are projected on ours.
- The constant of an activation is an estimate from samples. The difference to our exact constant
  moves into the next matrix.
- Matrices are stored input by output.
- The nonlinear block embeds the elements of sender and receiver before its radial network. Our
  network has the product of each embedding and the first matrix.

Versions of upstream read one kind of file in different ways. The file does not show which one is
right, so the caller has to say it, see `_heads_can_mix`.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission, mace
from mlx_atomistic._harmonics import coupling, degree_slice, harmonic_tables
from mlx_atomistic._module_record import ModuleRecord, Named

# Largest relative deviation of a stored constant or coupling table from the exact one. Models are
# trained in FP32 and sometimes stored in FP64, so the type of a tensor does not tell its error.
TOLERANCE = 1e-6

# Names the upstream conventions that this module undoes. They give the numbers in a file their
# meaning. A change of the conversion that gives the same file another energy needs a new version.
SOURCE_CONVENTION = "mace-torch.e3nn-0.4.4.v1"

_LINEAR = "e3nn.o3._linear.Linear"
_CONVOLUTION = "e3nn.o3._tensor_product._tensor_product.TensorProduct"
_ELEMENT_PRODUCT = "e3nn.o3._tensor_product._sub.FullyConnectedTensorProduct"
_LIST = "torch.nn.modules.container.ModuleList"
_FIRST_BLOCK = "mace.modules.blocks.RealAgnosticInteractionBlock"
_RESIDUAL_BLOCK = "mace.modules.blocks.RealAgnosticResidualInteractionBlock"
_NONLINEAR_BLOCK = "mace.modules.blocks.RealAgnosticResidualNonLinearInteractionBlock"
_NORMALIZED = "e3nn.math._normalize_activation.normalize2mom"
_ACTIVATION = "e3nn.nn._activation.Activation"
_SILU = Named("torch.nn.functional.silu")
_SIGMOID = Named("torch.nn.functional.sigmoid")
_MISSING = object()

_AMBIGUOUS = (
    "this file has two possible energies for head {head}, and nothing in it shows the right one. "
    "Hidden channels of other heads have weights into the channels of this head. mace-torch 0.3.14 "
    "uses these weights, and 0.3.15 and later mask them. Choose the rule of the version that "
    "trained the model: readout_heads='mixed' for 0.3.14, or readout_heads='separate' for 0.3.15 "
    "and later"
)
# Our network has the screening length as one number, in Angstrom and with a Bohr radius of 0.529.
_ZBL = {
    "c": [coefficient for coefficient, _ in mace._ZBL_SCREENING],
    "a_exp": mace._ZBL_POWER,
    "a_prefactor": mace._ZBL_LENGTH / 0.529,
}

# Attributes that repeat other settings, name a profiler entry or hold compiled code.
_DESCRIPTIVE = {
    _LINEAR: {"internal_weights", "shared_weights", "weight_numel", "bias_numel"},
    _CONVOLUTION: {"internal_weights", "shared_weights", "weight_numel", "_in1_dim", "_in2_dim"},
    "e3nn.o3._spherical_harmonics.SphericalHarmonics": {"_is_range_lmax", "_prof_str"},
    "mace.modules.symmetric_contraction.SymmetricContraction": {
        "internal_weights",
        "shared_weights",
    },
    "torch.nn.modules.container.ParameterList": {"_size"},
    "torch.nn.modules.activation.SiLU": {"inplace"},
}
_ELEMENTWISE = "e3nn.o3._tensor_product._sub.ElementwiseTensorProduct"
_DESCRIPTIVE[_ELEMENT_PRODUCT] = _DESCRIPTIVE[_ELEMENTWISE] = _DESCRIPTIVE[_CONVOLUTION]
_DESCRIPTIVE_EVERYWHERE = {
    "__codegen__",
    "_optimize_einsums",
    "_profiling_str",
    "_specialized_code",
}


@dataclass(frozen=True)
class TensorUse:
    """What happened to one stored tensor.

    Attributes:
        path: Path in the module tree.
        dtype: Type in the file.
        shape: Shape in the file.
        use: ``"used"``, ``"constant"`` for a value that was compared with a known one, or
            ``"unused"``.
        note: The part of the tensor that enters the model, if it is not all of it, or the reason
            why it is not used.
        deviation: Relative deviation of a constant from the exact value that replaces it.
    """

    path: str
    dtype: str
    shape: tuple[int, ...]
    use: str
    note: str = ""
    deviation: float = 0.0


@dataclass(frozen=True)
class MACESource:
    """A stored model in our form.

    Attributes:
        config: Settings for `MACEModel`.
        parameters: Parameters for `MACEModel` in FP64.
        head: Name of the selected head.
        readout_heads: Rule for the hidden channels of several heads if the energy depends on it,
            else ``None``.
        tensors: Use of every stored tensor.
        table_error: Largest relative deviation of the stored coupling tables from the space of our
            products. It is the rounding of the tables, because their exact space is ours.
        notes: Each place where a number changes its precision, settings that the file does not
            store, and what the file says about the signs of its couplings.
    """

    config: mace.MACEConfig
    parameters: dict[str, np.ndarray]
    head: str
    readout_heads: str | None
    tensors: tuple[TensorUse, ...]
    table_error: float
    notes: tuple[str, ...]


class _Module:
    """One stored module that remembers which of its parts have been read."""

    def __init__(self, record: ModuleRecord, path: str, opened: list[_Module]) -> None:
        self.kind, self.path = record.kind, path
        self.uses: list[TensorUse] = []
        self._attributes = dict(record.attributes)
        self._tensors = dict(record.tensors)
        self._children = dict(record.children)
        self._opened = opened
        opened.append(self)

    def fail(self, problem: str) -> None:
        raise ValueError(f"{self.path or 'model'}: {problem}")

    def _at(self, name: str) -> str:
        return f"{self.path}.{name}" if self.path else name

    def has(self, name: str) -> bool:
        return name in self._attributes or name in self._tensors or name in self._children

    def attribute(self, name: str, default: Any = _MISSING) -> Any:
        """Read a setting. A default stands for older models that do not store it."""

        value = self._attributes.pop(name, default)
        if value is _MISSING:
            self.fail(f"the setting {name} is missing")
        return value

    def expect(self, name: str, *allowed: Any, optional: bool = False) -> None:
        """Read a setting that must have one of the given values."""

        value = self.attribute(name, allowed[0] if optional else _MISSING)
        if not any(type(value) is type(other) and value == other for other in allowed):
            self.fail(f"{name} = {value!r} is not supported, expected {allowed[0]!r}")

    def irreps(self, name: str, expected: str, *, joined: bool = False) -> None:
        """Read representations that must be the expected ones.

        Args:
            name: Name of the setting.
            expected: Expected representations.
            joined: Treat neighbors of the same kind as one term.
        """

        value = self.attribute(name)
        form = _joined if joined else _parse
        if not isinstance(value, str) or form(value) != form(expected):
            self.fail(f"{name} = {value} is not supported here, expected {expected}")

    def child(self, name: str, *kinds: str) -> _Module:
        """Open a module inside this one that must be of one of the given classes."""

        record = self._children.pop(name, None)
        if record is None:
            self.fail(f"the module {name} is missing")
        if kinds and record.kind not in kinds:
            names = " or ".join(kind.rpartition(".")[2] for kind in kinds)
            found = record.kind.rpartition(".")[2]
            self.fail(f"{name} is a {found}, and this version supports only {names}")
        return _Module(record, self._at(name), self._opened)

    def items(self, name: str, kind: str = _LIST) -> list[_Module]:
        """Open a list of modules, which must be numbered in its order."""

        parent = self.child(name, kind)
        names = list(parent._children)
        if names != [str(index) for index in range(len(names))]:
            parent.fail(f"the modules {', '.join(names)} are not numbered in their order")
        return [parent.child(name) for name in names]

    def peek(self, name: str, setting: str) -> Any:
        """Return a setting of a module inside this one without reading it."""

        record = self._children.get(name)
        return None if record is None else record.attributes.get(setting)

    def compiled(self, name: str) -> None:
        """Skip compiled code. It repeats the other settings and holds no numbers."""

        self._attributes.pop(name, None)
        record = self._children.pop(name, None)
        if record is not None and record.all_tensors():
            self.fail(f"{name} holds the unexpected tensors {', '.join(record.all_tensors())}")

    def _take(self, name: str, shape: tuple[int, ...] | None, use: str, note: str) -> np.ndarray:
        array = self._tensors.pop(name, None)
        if array is None:
            self.fail(f"the tensor {name} is missing")
        if shape is not None and array.shape != shape:
            self.fail(f"{name} has the shape {array.shape}, expected {shape}")
        self.uses.append(TensorUse(self._at(name), array.dtype.name, array.shape, use, note))
        if array.dtype.kind != "f":
            return array
        if not np.all(np.isfinite(array)):
            self.fail(f"{name} has values that are not finite")
        return array.astype(np.float64)

    def tensor(self, name: str, shape: tuple[int, ...] | None = None, note: str = "") -> np.ndarray:
        """Read a tensor that enters our model, in FP64."""

        return self._take(name, shape, "used", note)

    def constant(self, name: str, expected: Any, tolerance: float = TOLERANCE) -> None:
        """Compare a tensor with a known constant."""

        expected = np.asarray(expected, dtype=float)
        value = self._take(name, expected.shape, "constant", "").astype(float)
        error = 0.0
        if value.size:
            error = np.abs(value - expected).max() / max(np.abs(expected).max(), 1e-300)
        if error > tolerance:
            self.fail(
                f"{name} differs from the constant of our network by {error:.1e} of its value"
            )
        self.uses[-1] = replace(self.uses[-1], deviation=float(error))

    def unused(self, name: str, reason: str) -> None:
        """Leave out a tensor that upstream does not use either."""

        self._take(name, None, "unused", reason)

    def output_mask(self, expected: np.ndarray) -> None:
        """Check the mask that says which outputs of a map can differ from zero.

        e3nn creates it with the module and never reads it in an evaluation. Its shape must fit. Its
        contents can differ: two masks of MACE-MH-1 also mark outputs without a connection, which
        are always zero. The connections and the shape of the weights, which are checked, say what
        the map does.
        """

        name = "output_mask"
        value = self._take(name, expected.shape, "constant", "")
        if not np.isin(value, (0.0, 1.0)).all():
            self.fail(f"{name} has values other than 0 and 1")
        if not np.array_equal(value, expected):
            note = "does not fit the connections, and no evaluation of upstream reads it"
            self.uses[-1] = replace(self.uses[-1], use="unused", note=note)

    def leftovers(self) -> list[str]:
        """Return everything that has not been read."""

        known = _DESCRIPTIVE.get(self.kind, set()) | _DESCRIPTIVE_EVERYWHERE
        names = [name for name in self._attributes if name not in known]
        return [self._at(name) for name in (*names, *self._tensors, *self._children)]


# Representations. All features have natural parity, so a list of copies describes them.


def _parse(irreps: str) -> list[tuple[int, int, str]]:
    terms = []
    for term in irreps.replace(" ", "").split("+"):
        copies, _, name = term.rpartition("x")
        terms.append((int(copies or 1), int(name[:-1]), name[-1]))
    return terms


def _joined(irreps: str) -> list[tuple[int, int, str]]:
    """Parse representations and join neighbors of the same kind."""

    terms: list[tuple[int, int, str]] = []
    for copies, *kind in _parse(irreps):
        if terms and terms[-1][1:] == tuple(kind):
            copies += terms.pop()[0]
        terms.append((copies, *kind))
    return terms


def _natural(copies: Sequence[int]) -> str:
    """Name features with the given number of copies of degree 0, 1 and so on."""

    return "+".join(f"{count}x{degree}{'eo'[degree % 2]}" for degree, count in enumerate(copies))


def _paths(highest: int, l_max: int) -> list[tuple[int, int, int]]:
    """List the degrees of density, feature and harmonic for each coupling of neighbors."""

    return [
        (degree, feature, harmonic)
        for degree in range(l_max + 1)
        for feature in range(highest + 1)
        for harmonic in range(l_max + 1)
        if (degree + feature + harmonic) % 2 == 0
        and abs(feature - harmonic) <= degree <= feature + harmonic
    ]


# Reading


def _instructions(module: _Module, expected: list[tuple[Any, ...]]) -> None:
    """Check the stored connections and their factors, which fix the order of the weights."""

    stored = module.attribute("instructions")
    same = len(stored) == len(expected) and all(
        isinstance(entry, tuple)
        and len(entry) == len(other)
        and all(
            math.isclose(a, b, rel_tol=1e-9) if isinstance(b, float) else a == b
            for a, b in zip(entry, other, strict=True)
        )
        for entry, other in zip(stored, expected, strict=True)
    )
    if not same:
        module.fail("the order or the factors of the weights are not those of e3nn 0.4.4")


def _linear(
    module: _Module, before: str, after: str, note: str = "", biases: int = 0
) -> list[np.ndarray]:
    """Read an equivariant linear map.

    Args:
        module: Stored map.
        before: Representations of the input.
        after: Representations of the output.
        note: Part of the weights that enters the model.
        biases: Number of biases of a map between scalars.

    Returns:
        One matrix for each connection, input by output, in the order of the inputs. The biases are
        the last entry, if there are any.
    """

    module.irreps("irreps_in", before)
    module.irreps("irreps_out", after)
    inputs, outputs = _parse(before), _parse(after)
    pairs = [
        (i, o)
        for i, o in itertools.product(range(len(inputs)), range(len(outputs)))
        if inputs[i][1:] == outputs[o][1:]
    ]
    totals = {o: sum(inputs[i][0] for i, other in pairs if other == o) for _, o in pairs}
    shapes = [(inputs[i][0], outputs[o][0]) for i, o in pairs]
    listed = [(i, o, s, totals[o] ** -0.5) for (i, o), s in zip(pairs, shapes, strict=True)]
    _instructions(module, listed + ([(-1, 0, (biases,), 1.0)] if biases else []))
    matrices = _cut(module.tensor("weight", (sum(map(math.prod, shapes)),), note), shapes)
    if biases:
        matrices.append(module.tensor("bias", (biases,), note))
    else:
        module.constant("bias", np.zeros(0))
    module.output_mask(_mask(outputs, {o for _, o in pairs}))
    return matrices


def _mask(terms: list[tuple[int, int, str]], reached: set[int]) -> np.ndarray:
    return np.concatenate(
        [np.full(c * (2 * d + 1), float(o in reached)) for o, (c, d, _) in enumerate(terms)]
    )


def _cut(weight: np.ndarray, shapes: Sequence[tuple[int, ...]]) -> list[np.ndarray]:
    stops = np.cumsum([math.prod(shape) for shape in shapes])
    return [p.reshape(s) for p, s in zip(np.split(weight, stops[:-1]), shapes, strict=True)]


def _element_product(module: _Module, before: str, elements: int, after: str) -> list[np.ndarray]:
    """Read the maps that depend on the element, each input by element by output."""

    module.irreps("irreps_in1", before)
    module.irreps("irreps_in2", f"{elements}x0e")
    module.irreps("irreps_out", after)
    inputs, outputs = _parse(before), _parse(after)
    pairs = [
        (i, o)
        for i, o in itertools.product(range(len(inputs)), range(len(outputs)))
        if inputs[i][1:] == outputs[o][1:]
    ]
    shapes = [(inputs[i][0], elements, outputs[o][0]) for i, o in pairs]
    factors = [math.sqrt((2 * inputs[i][1] + 1) / (inputs[i][0] * elements)) for i, _ in pairs]
    _instructions(
        module,
        [
            (i, 0, o, "uvw", True, factor, shape)
            for (i, o), factor, shape in zip(pairs, factors, shapes, strict=True)
        ],
    )
    weight = module.tensor("weight", (sum(map(math.prod, shapes)),))
    module.output_mask(_mask(outputs, {o for _, o in pairs}))
    return _cut(weight, shapes)


def _factor(module: _Module, name: str, exact: float) -> float:
    """Read the factor of an activation. It is an estimate of ours from samples."""

    factor = module.attribute(name)
    if not isinstance(factor, float) or not abs(factor / exact - 1) < 0.01:
        module.fail(f"{name} = {factor!r} is no normalization of this activation, near {exact}")
    return factor


def _activation(module: _Module, function: Named = _SILU, exact: float = mace._SILU_SCALE) -> float:
    """Read a scaled activation and return its factor."""

    module.expect("f", function)
    module.expect("_is_id", False)
    return _factor(module, "cst", exact)


def _activations(module: _Module, irreps: str, *settings: Any) -> float:
    """Read the same activation for all scalars and return its factor."""

    module.irreps("irreps_in", irreps, joined=True)
    module.irreps("irreps_out", irreps, joined=True)
    factors = {_activation(act, *settings) for act in module.items("acts")}
    if len(factors) != 1:
        module.fail("expected one activation for all scalars")
    return factors.pop()


@dataclass
class _Network:
    """A network with biases and layer norms. Matrices are output by input here, also upstream."""

    weights: list[np.ndarray]
    biases: list[np.ndarray]
    norms: list[tuple[np.ndarray, np.ndarray]]


@dataclass
class _Nonlinear:
    """What a nonlinear block has in addition, in the layout of upstream."""

    sender: np.ndarray
    receiver: np.ndarray
    radial: _Network
    density: _Network
    divisor: np.ndarray
    own: list[np.ndarray]
    remix: list[np.ndarray]
    factors: tuple[float, float]


@dataclass
class _Layer:
    """Weights of one layer in the layout of upstream."""

    edge: int
    up: list[np.ndarray]
    mix: list[np.ndarray]
    skip: list[np.ndarray]
    radial: list[np.ndarray]
    factors: list[float]
    nonlinear: _Nonlinear | None
    tables: list[list[np.ndarray]]
    weights: list[list[np.ndarray]]
    out: list[np.ndarray]


@dataclass
class _Readout:
    """Last readout for one head. Biases are absent apart from the deep form.

    ``rule`` is the choice of the caller if it has changed the result, see `_heads_can_mix`.
    """

    weights: list[np.ndarray]
    biases: list[np.ndarray]
    factor: float
    rule: str | None = None


@dataclass
class _Stored:
    """Everything that enters our model, in the layout of upstream."""

    settings: dict[str, Any]
    embedding: np.ndarray
    layers: list[_Layer]
    readouts: list[np.ndarray]
    last: _Readout
    notes: list[str]


def _read_heads(model: _Module, head: str | None) -> tuple[tuple[str, ...], int]:
    names = model.attribute("heads", ("Default",))
    if not isinstance(names, tuple) or not names or not all(isinstance(n, str) for n in names):
        model.fail(f"heads = {names!r} is not a list of names")
    if head is None and len(names) == 1:
        return names, 0
    if head not in names:
        problem = "choose one" if head is None else f"it has no head {head!r}"
        raise ValueError(f"the model has the heads {', '.join(names)}, {problem}")
    return names, names.index(head)


def _read_hidden(model: ModuleRecord, layers: int) -> tuple[int, int]:
    """Return the number of channels and the largest degree of the features between layers."""

    try:
        irreps = model.children["products"].children["0"].children["linear"].attributes
        terms = _parse(irreps["irreps_out"])
    except KeyError as error:
        raise ValueError(f"products.0.linear: {error} is missing") from None
    copies = [count for count, _, _ in terms]
    if _parse(_natural(copies)) != terms or len(set(copies)) > 1 or len(terms) > 3:
        raise ValueError(
            f"products.0: the hidden features {irreps['irreps_out']} are not supported. This "
            "version needs the same number of 0e, 1o and 2e, in this order and up to 2e"
        )
    if layers == 1 and len(terms) > 1:
        raise ValueError("products.0: the last layer must give scalars only")
    return copies[0], len(copies) - 1


def _radii(block: _Module, elements: np.ndarray) -> tuple[float, ...]:
    radii = block.tensor("covalent_radii", note="only the elements of the model")
    if radii.ndim != 1 or len(radii) <= elements[-1]:
        block.fail("covalent_radii has no value for some elements of the model")
    return tuple(radii[elements].tolist())


def _read_radial(model: _Module, settings: dict[str, Any], elements: np.ndarray) -> bool:
    """Read the radial basis and return whether it contains the cutoff."""

    block = model.child("radial_embedding", "mace.modules.blocks.RadialEmbeddingBlock")
    # Upstream applies the cutoff to the basis if the block does not say anything else.
    early = block.attribute("apply_cutoff", True)
    model.expect("apply_cutoff", early, optional=True)
    cutoff, count = settings["cutoff"], block.attribute("out_dim")
    basis = block.child("bessel_fn", "mace.modules.radial.BesselBasis")
    basis.constant("bessel_weights", np.arange(1, count + 1) * math.pi / cutoff)
    basis.constant("r_max", cutoff)
    basis.constant("prefactor", math.sqrt(2 / cutoff))
    envelope = block.child("cutoff_fn", "mace.modules.radial.PolynomialCutoff")
    envelope.constant("r_max", cutoff)
    settings["bessel_functions"] = count
    settings["cutoff_power"] = int(envelope.tensor("p", ()))
    if block.has("distance_transform"):
        transform = block.child("distance_transform", "mace.modules.radial.AgnesiTransform")
        transform.constant("a", mace._AGNESI_A)
        transform.constant("p", mace._AGNESI_P)
        transform.constant("q", mace._AGNESI_Q)
        settings["agnesi_radii"] = _radii(transform, elements)
    return early


def _read_repulsion(model: _Module, settings: dict[str, Any], elements: np.ndarray) -> None:
    """Read the ZBL repulsion, which has fixed constants in our network."""

    # Upstream asks for the setting and then uses the module.
    present = model.has("pair_repulsion_fn")
    model.expect("pair_repulsion", present, optional=not present)
    if not present:
        return
    block = model.child("pair_repulsion_fn", "mace.modules.radial.ZBLBasis")
    for name, value in _ZBL.items():
        block.constant(name, value)
    if int(block.tensor("p", ())) != settings["cutoff_power"]:
        block.fail("the repulsion has another power of the cutoff than the radial basis")
    settings["repulsion_radii"] = _radii(block, elements)
    # `mace/tools/checkpoint.py` lists these leftovers of older versions.
    reason = "left over from older versions, the range is the sum of two covalent radii"
    if block.has("r_max"):
        block.unused("r_max", reason)
    if block.has("cutoff"):
        cutoff = block.child("cutoff", "mace.modules.radial.PolynomialCutoff")
        cutoff.unused("p", reason)
        cutoff.unused("r_max", reason)


def _read_edge(block: _Module, before: str) -> int:
    """Return the number of channels that travel along edges."""

    edge = block.attribute("edge_irreps", None)
    if edge is None:
        # Older models do not store it, but the convolution shows it.
        edge = block.peek("conv_tp", "irreps_in1") or before
    copies = [count for count, _, _ in _parse(edge)]
    degrees = len(_parse(before))
    if _parse(edge) != _parse(_natural(copies)) or len(set(copies)) > 1 or len(copies) != degrees:
        block.fail(
            f"the edge channels {edge} are not supported. This version needs the same number for "
            f"each degree of the features {before}"
        )
    return copies[0]


def _read_plain_network(block: _Module) -> tuple[tuple[int, ...], list[np.ndarray], list[float]]:
    """Read a network without biases and return its widths, matrices and activation factors."""

    network = block.child("conv_tp_weights", "e3nn.nn._fc.FullyConnectedNet")
    widths, matrices, factors = network.attribute("hs"), [], []
    for index, (inputs, outputs) in enumerate(itertools.pairwise(widths)):
        layer = network.child(f"layer{index}", "e3nn.nn._fc._Layer")
        for name, value in (("h_in", inputs), ("h_out", outputs), ("var_in", 1), ("var_out", 1)):
            layer.expect(name, value, float(value))
        matrices.append(layer.tensor("weight", (inputs, outputs)))
        if index < len(widths) - 2:
            factors.append(_activation(layer.child("act", _NORMALIZED)))
        else:
            layer.expect("act", None, optional=True)
    return widths, matrices, factors


def _read_network(block: _Module, name: str) -> tuple[tuple[int, ...], _Network]:
    """Read a network with biases and layer norms and return its widths and weights."""

    outer = block.child(name, "mace.modules.radial.RadialMLP")
    steps = outer.items("net", "torch.nn.modules.container.Sequential")
    result, widths = _Network([], [], []), []
    kinds = itertools.cycle(("linear.Linear", "normalization.LayerNorm", "activation.SiLU"))
    for step, kind in zip(steps, kinds, strict=False):
        if step.kind != f"torch.nn.modules.{kind}":
            step.fail(f"expected a {kind.rpartition('.')[2]} here, not {step.kind}")
        if kind == "linear.Linear":
            inputs, outputs = step.attribute("in_features"), step.attribute("out_features")
            widths = widths or [inputs]
            if widths[-1] != inputs:
                step.fail(f"{inputs} inputs do not fit {widths[-1]} values")
            widths.append(outputs)
            result.weights.append(step.tensor("weight", (outputs, inputs)))
            result.biases.append(step.tensor("bias", (outputs,)))
        elif kind == "normalization.LayerNorm":
            step.expect("normalized_shape", (widths[-1],))
            step.expect("eps", mace._NORM_EPSILON)
            step.expect("elementwise_affine", True)
            shape = (widths[-1],)
            result.norms.append((step.tensor("weight", shape), step.tensor("bias", shape)))
    if len(steps) % 3 != 1 or len(widths) < 3:
        outer.fail("expected hidden layers with a norm and an activation, then one matrix")
    outer.expect("hs", tuple(widths), optional=True)
    return tuple(widths), result


def _read_gate(block: _Module, settings: dict[str, Any]) -> tuple[str, tuple[float, float]]:
    """Read either class of the gate, which compute the same.

    Returns:
        Representations of its input, and the factors of its two activations.
    """

    channels, l_max = settings["channels"], settings["l_max"]
    first, gates = f"{channels}x0e", f"{channels * l_max}x0e"
    gated = "+".join(_natural([channels] * (l_max + 1)).split("+")[1:])
    before = f"{channels * (l_max + 1)}x0e+{gated}"
    kinds = ("mace.modules.gate.GatedEquivariantBlock", "e3nn.nn._gate.Gate")
    gate = block.child("equivariant_nonlin", *kinds)
    for name, expected in (
        ("irreps_scalars", first),
        ("irreps_gates", gates),
        ("irreps_gated", gated),
        ("_irreps_in", before),
        ("_irreps_out", f"{first}+{gated}"),
    ):
        gate.irreps(name, expected, joined=True)
    if gate.kind == kinds[0]:
        gate.expect("_layout_is_ir_mul", False)
        slices, start = [], channels * (l_max + 1)
        for degree in range(1, l_max + 1):
            size = 2 * degree + 1
            slices.append((start, channels * size, size, channels, channels * (degree - 1)))
            start += channels * size
        places = {"_s_start": 0, "_s_len": channels, "_g_start": channels}
        places |= {"_g_len": channels * l_max, "_gated_info": tuple(slices)}
        for name, value in places.items():
            gate.expect(name, value)
        gate.expect("_has_act_scalar", True, optional=True)
        gate.expect("_has_act_gate", True, optional=True)
        gate.expect("_act_scalar", _SILU)
        gate.expect("_act_gate", _SIGMOID)
        factors = (
            _factor(gate, "_scalar_cst", mace._SILU_SCALE),
            _factor(gate, "_gate_cst", mace._GATE_SCALE),
        )
        return before, factors
    groups = (first, gates, gated)
    split = gate.child("sc", "e3nn.nn._gate._Sortcut")
    split.expect("irreps_outs", groups)
    split.irreps("irreps_in", before)
    cut = split.child("cut", "e3nn.nn._extract.Extract")
    cut.irreps("irreps_in", "+".join(groups))
    cut.expect("irreps_outs", groups)
    cut.expect("instructions", ((0,), (1,), tuple(range(2, l_max + 2))))
    product = gate.child("mul", _ELEMENTWISE)
    product.irreps("irreps_in1", gated)
    product.irreps("irreps_in2", gates, joined=True)
    product.irreps("irreps_out", gated)
    _instructions(
        product,
        [(i, i, i, "uuu", False, math.sqrt(2 * i + 3), (channels,)) for i in range(l_max)],
    )
    product.constant("weight", np.zeros(0))
    product.output_mask(_mask(_parse(gated), set(range(l_max))))
    return before, (
        _activations(gate.child("act_scalars", _ACTIVATION), first),
        _activations(gate.child("act_gates", _ACTIVATION), gates, _SIGMOID, mace._GATE_SCALE),
    )


def _read_nonlinear(
    block: _Module, settings: dict[str, Any], edge: str, inputs: int
) -> tuple[_Nonlinear, tuple[int, ...], str]:
    """Read the parts that only a nonlinear block has.

    Returns:
        These parts, the widths of the radial network, and the representations before the gate.
    """

    channels, elements = settings["channels"], len(settings["elements"])
    target, scalars = _natural([channels] * (settings["l_max"] + 1)), f"{channels}x0e"
    for name in ("transpose_mul_ir", "transpose_ir_mul"):
        block.expect(name, None, optional=True)
    sender, receiver = (
        _linear(block.child(name, _LINEAR), f"{elements}x0e", scalars)[0]
        for name in ("source_embedding", "target_embedding")
    )
    widths, radial = _read_network(block, "conv_tp_weights")
    small, density = _read_network(block, "density_fn")
    total = inputs + 2 * channels
    if widths[0] != total or small != (total, mace._NEIGHBOR_DENSITY_WIDTH, 1):
        block.fail(f"the networks have the widths {widths} and {small}, expected {total} inputs")
    before, factors = _read_gate(block, settings)
    block.irreps("irreps_nonlin", before)
    parts = _Nonlinear(
        sender=sender,
        receiver=receiver,
        radial=radial,
        density=density,
        divisor=np.array([float(block.tensor(name, ())) for name in ("alpha", "beta")]),
        own=_linear(block.child("linear_res", _LINEAR), edge, before),
        remix=_linear(block.child("linear_2", _LINEAR), target, target),
        factors=factors,
    )
    return parts, widths, before


def _read_interaction(
    block: _Module, settings: dict[str, Any], before: str, after: str
) -> tuple[dict[str, Any], float]:
    """Read one interaction block without the products."""

    elements, l_max = len(settings["elements"]), settings["l_max"]
    channels = settings["channels"]
    target, harmonics = _natural([channels] * (l_max + 1)), _natural([1] * (l_max + 1))
    block.irreps("node_attrs_irreps", f"{elements}x0e")
    block.irreps("node_feats_irreps", before)
    block.irreps("edge_attrs_irreps", harmonics)
    block.irreps("edge_feats_irreps", f"{settings['bessel_functions']}x0e")
    block.irreps("target_irreps", target)
    block.irreps("irreps_out", target)
    block.irreps("hidden_irreps", after)
    channels_sent, degrees = _read_edge(block, before), len(_parse(before))
    edge = _natural([channels_sent] * degrees)
    for name in ("cueq_config", "oeq_config"):
        block.expect(name, None, optional=True)

    paths = _paths(degrees - 1, l_max)
    middle = "+".join(f"{channels_sent}x{degree}{'eo'[degree % 2]}" for degree, _, _ in paths)
    convolution = block.child("conv_tp", _CONVOLUTION)
    convolution.irreps("irreps_in1", edge)
    convolution.irreps("irreps_in2", harmonics)
    convolution.irreps("irreps_out", middle)
    _instructions(
        convolution,
        [
            (feature, harmonic, p, "uvu", True, math.sqrt(2 * degree + 1), (channels_sent, 1))
            for p, (degree, feature, harmonic) in enumerate(paths)
        ],
    )
    convolution.constant("weight", np.zeros(0))
    convolution.output_mask(_mask(_parse(middle), set(range(len(paths)))))

    reshape = block.child("reshape", "mace.modules.irreps_tools.reshape_irreps")
    reshape.irreps("irreps", target)
    reshape.expect("cueq_config", None, optional=True)
    reshape.expect("dims", tuple(2 * degree + 1 for degree in range(l_max + 1)))
    reshape.expect("muls", (channels,) * (l_max + 1))

    basis = settings["bessel_functions"]
    parts: dict[str, Any] = {"edge": channels_sent, "radial": [], "factors": [], "nonlinear": None}
    parts["up"] = _linear(block.child("linear_up", _LINEAR), before, edge)
    note = ""
    if block.kind == _NONLINEAR_BLOCK:
        parts["nonlinear"], widths, inside = _read_nonlinear(block, settings, edge, basis)
        parts["mix"] = _linear(block.child("linear_1", _LINEAR), middle, inside)
        parts["skip"] = _linear(block.child("skip_tp", _LINEAR), before, after)
        note = "not part of the energy of a nonlinear block"
    else:
        widths, parts["radial"], parts["factors"] = _read_plain_network(block)
        if widths[0] != basis:
            block.fail(f"the radial network has {widths[0]} inputs for {basis} functions")
        parts["mix"] = _linear(block.child("linear", _LINEAR), middle, target)
        ends = (before, after) if block.kind == _RESIDUAL_BLOCK else (target, target)
        product = block.child("skip_tp", _ELEMENT_PRODUCT)
        parts["skip"] = _element_product(product, ends[0], elements, ends[1])
    if widths[-1] != len(paths) * channels_sent:
        block.fail(f"the widths {widths} of the radial network do not fit the edge channels")
    block.expect("radial_MLP", tuple(widths[1:-1]), optional=True)
    if settings.setdefault("radial_widths", tuple(widths[1:-1])) != tuple(widths[1:-1]):
        block.fail("the layers have radial networks with different widths")
    # Older models store a number here and newer ones a tensor.
    mean = block.attribute("avg_num_neighbors", None)
    if mean is None:
        mean = block.tensor("avg_num_neighbors", (), note)
    return parts, float(mean)


def _read_product(
    block: _Module, settings: dict[str, Any], after: str, residual: bool
) -> dict[str, Any]:
    """Read the coupling tables and the weights of the products of one layer."""

    channels, l_max = settings["channels"], settings["l_max"]
    size, coupled = (l_max + 1) ** 2, _natural([1] * (l_max + 1))
    if residual:
        block.expect("use_sc", True)
    else:
        block.attribute("use_sc")  # Without a residual there is nothing to add.
    block.expect("cueq_config", None, optional=True)
    # The shape of the weights shows this too, so a missing setting cannot be wrong in silence.
    single = block.attribute("use_agnostic_product", False)
    if settings.setdefault("shared_product", single) != single:
        block.fail("only some layers have one product weight for all elements")
    kinds = 1 if single else len(settings["elements"])
    outer = block.child(
        "symmetric_contractions", "mace.modules.symmetric_contraction.SymmetricContraction"
    )
    outer.irreps("irreps_in", _natural([channels] * (l_max + 1)))
    outer.irreps("irreps_out", after)
    contractions = outer.items("contractions")
    if len(contractions) != len(_parse(after)):
        outer.fail("the number of contractions does not fit the features")
    tables, weights = [], []
    for degree, part in enumerate(contractions):
        order = part.attribute("correlation")
        if settings.setdefault("correlation", order) != order:
            part.fail("products with different numbers of densities are not supported")
        part.expect("num_features", channels)
        part.irreps("coupling_irreps", coupled)
        for name in ("graph_opt_main", "contractions_weighting", "contractions_features"):
            part.compiled(name)
        later = part.child("weights", "torch.nn.modules.container.ParameterList")
        tables.append([])
        weights.append([])
        for densities in range(1, order + 1):
            table = part.tensor(f"U_matrix_{densities}")
            shape = (2 * degree + 1,) * (degree > 0) + (size,) * densities
            if table.shape[:-1] != shape:
                part.fail(f"U_matrix_{densities} has the shape {table.shape}")
            highest = densities == order
            holder, name = (part, "weights_max") if highest else (later, str(order - 1 - densities))
            weights[-1].append(holder.tensor(name, (kinds, table.shape[-1], channels)))
            tables[-1].append(table)
            flag = f"weights_{'max' if highest else order - 1 - densities}_zeroed"
            if part.has(flag):
                part.constant(flag, not table.any())
    out = _linear(block.child("linear", _LINEAR), after, after)
    return {"tables": tables, "weights": weights, "out": out}


def _heads_can_mix(weights: Sequence[np.ndarray], own: np.ndarray) -> bool:
    """Say whether the biased readout of one head depends on the version of upstream.

    With the activation ``f``, whose value at zero is zero, the output of a head is::

        y = sum_j last[j] f(sum_i middle[i, j] f(sum_k first[k, i] x[k]) + bias[j]) + bias

    The channels ``j`` are those of this head in every version. Version 0.3.14, the first one with
    this readout, sums over the channels ``i`` of all heads. Version 0.3.15 masks the first layer
    too and keeps only the ``i`` of this head. So only a path from a channel ``i`` of another head
    to a channel ``j`` of this head makes a difference, and only if none of its weights is zero.
    Weights that leave the channels of this head end in masked channels in every version.

    Args:
        weights: The three matrices, input by output. The last one has the column of this head.
        own: Whether each hidden channel belongs to this head.
    """

    first, middle, last = weights
    paths = first.any(axis=0)[:, None] & (middle != 0) & (last[:, 0] != 0)
    return bool(paths[~own][:, own].any())


def _read_last_readout(
    block: _Module,
    settings: dict[str, Any],
    names: tuple[str, ...],
    index: int,
    notes: list[str],
    readout_heads: str | None,
) -> _Readout:
    """Read the readout of the last layer for one head."""

    before, heads, name = f"{settings['channels']}x0e", len(names), names[index]
    form = {"LinearReadoutBlock": "linear", "NonLinearBiasReadoutBlock": "deep"}
    form = form.get(block.kind.rpartition(".")[2], "mlp")
    if form == "linear":
        settings["readout"] = form
        note = f"only head {name}" if heads > 1 else ""
        weight = _linear(block.child("linear", _LINEAR), before, f"{heads}x0e", note)[0]
        return _Readout([weight[:, index : index + 1]], [], 1.0)
    hidden = block.attribute("hidden_irreps")
    total = _parse(hidden)[0][0]
    if _parse(hidden) != [(total, 0, "e")]:
        block.fail(f"hidden_irreps = {hidden} is not supported, expected scalars")
    # Without this number upstream applies no mask, and every head reads all hidden channels.
    masked = block.attribute("num_heads", 1)
    if masked not in (1, heads) or total % masked:
        block.fail(f"num_heads = {masked} does not fit the heads {', '.join(names)}")
    width, note = total // masked, f"only head {name}" if heads > 1 else ""
    if masked > 1:
        note += " and the hidden channels that reach it"
    elif heads > 1:
        notes.append("The last readout has no mask, so all hidden channels stay for each head.")
    weights, biases = [_linear(block.child("linear_1", _LINEAR), before, hidden, note)[0]], []
    if form == "deep":
        settings["readout"] = form
        matrix, bias = _linear(block.child("linear_mid", _LINEAR), hidden, hidden, note, total)
        weights.append(matrix)
        biases.append(bias)
    last = block.child("linear_2", _LINEAR)
    matrix, *bias = _linear(last, hidden, f"{heads}x0e", note, heads if form == "deep" else 0)
    weights.append(matrix[:, index : index + 1])
    biases += [values[index : index + 1] for values in bias]
    factor = _activations(block.child("non_linearity", _ACTIVATION), hidden)

    own = np.full(total, True) if masked == 1 else np.arange(total) // width == index
    mix = form == "deep" and _heads_can_mix(weights, own)
    if mix and readout_heads is None:
        block.fail(_AMBIGUOUS.format(head=name))
    first, *middle, end = weights
    if mix and readout_heads == "mixed":
        # The channels of other heads end after the second layer. With zeros on both sides they
        # also have no gradient there, as with the mask of upstream.
        width = total
        middle, end = [matrix * own for matrix in middle], end * own[:, None]
        biases[0] = biases[0] * own
    else:
        # The divisor counts the channels of all heads, also those that the mask removes.
        share = 1 / math.sqrt(masked)
        first, end = first[:, own], share * end[own]
        middle = [share * matrix[own][:, own] for matrix in middle]
        biases[:1] = [bias[own] for bias in biases[:1]]
    settings["readout_width"] = width
    return _Readout([first, *middle, end], biases, factor, readout_heads if mix else None)


def _check_edges(model: _Module, settings: dict[str, Any], edges: list[int]) -> None:
    """Compare the settings of the model with the edge channels of its blocks.

    Files from before ``use_edge_irreps_first`` existed can still have been built with it. As in
    ``mace/tools/scripts_utils.py``, the first block then decides.
    """

    stated = model.attribute("edge_irreps", None)
    first = model.attribute("use_edge_irreps_first", None)
    channels = settings["channels"]
    count = _parse(stated)[0][0] if stated else channels
    allowed = {None: {channels, count}, True: {count}, False: {channels}}[first]
    if edges[0] not in allowed or any(edge != count for edge in edges[1:]):
        model.fail(f"edge_irreps = {stated} does not fit the edge channels {edges} of the blocks")
    if any(edge != channels for edge in edges):
        settings["edge_channels"] = tuple(edges)


def _read_blocks(model: _Module, layers: int) -> tuple[list[tuple[_Module, ...]], bool]:
    """Open the blocks of all layers and return whether they are nonlinear."""

    lists = [model.items(name) for name in ("interactions", "products", "readouts")]
    if any(len(blocks) != layers for blocks in lists):
        model.fail("the numbers of interactions, products and readouts are not the same")
    nonlinear = lists[0][0].kind == _NONLINEAR_BLOCK
    for t, (interaction, _, readout) in enumerate(zip(*lists, strict=True)):
        allowed = (_NONLINEAR_BLOCK,) if nonlinear else (_RESIDUAL_BLOCK, *[_FIRST_BLOCK] * (t < 1))
        if interaction.kind not in allowed:
            name = interaction.kind.rpartition(".")[2]
            interaction.fail(f"{name} is not supported in this place")
        names = ["LinearReadoutBlock"]
        if t == layers - 1:
            names += ["NonLinearReadoutBlock", "NonLinearBiasReadoutBlock"]
        name = readout.kind.rpartition(".")[2]
        if readout.kind not in [f"mace.modules.blocks.{name}" for name in names]:
            readout.fail(f"a {name} is not supported in this place, only {' or '.join(names)}")
    return list(zip(*lists, strict=True)), nonlinear


def _read(
    root: ModuleRecord, head: str | None, readout_heads: str | None = None
) -> tuple[_Stored, str, tuple[TensorUse, ...]]:
    """Read and check the whole tree without a calculation."""

    opened: list[_Module] = []
    model = _Module(root, "", opened)
    kinds = ("mace.modules.models.MACE", "mace.modules.models.ScaleShiftMACE")
    if root.kind not in kinds:
        raise ValueError(f"{root.kind} is not supported, only MACE and ScaleShiftMACE are")
    names, index = _read_heads(model, head)
    for name, problem in {
        "joint_embedding": "extra inputs such as charge or spin are not supported",
        "embedding_readout": "a readout of the embedding is not supported",
    }.items():
        if model.has(name):
            model.fail(problem)
    # Older files lack some settings. The harmonics, blocks and representations below show each of
    # them, so a default here cannot hide another value.
    derived = ("use_so3", "use_last_readout_only", "keep_last_layer_irreps")
    missing = [n for n in (*derived, "use_edge_irreps_first", "apply_cutoff") if not model.has(n)]
    notes = [f"The file does not store {', '.join(missing)}. Its blocks decide."] if missing else []
    for name in derived:
        model.expect(name, False, optional=True)
    # The tables show the first one, and the second one matters for LAMMPS only.
    for name in ("use_reduced_cg", "lammps_mliap"):
        model.attribute(name, None)
    model.expect("cueq_config", None, optional=True)

    elements = model.tensor("atomic_numbers")
    if elements.dtype.kind != "i" or elements.ndim != 1 or np.any(np.diff(elements) <= 0):
        model.fail("atomic_numbers must be increasing integers")
    layers = int(model.tensor("num_interactions", ()))
    channels, highest = _read_hidden(root, layers)
    harmonics = model.child(
        "spherical_harmonics", "e3nn.o3._spherical_harmonics.SphericalHarmonics"
    )
    l_max = harmonics.attribute("_lmax")
    harmonics.expect("normalize", True)
    harmonics.expect("normalization", "component")
    harmonics.irreps("irreps_in", "1x1o")
    harmonics.irreps("irreps_out", _natural([1] * (l_max + 1)))
    harmonics.expect("_ls_list", tuple(range(l_max + 1)))
    settings: dict[str, Any] = {
        "elements": tuple(elements.tolist()),
        "cutoff": float(model.tensor("r_max", ())),
        "channels": channels,
        "l_max": l_max,
        "layers": layers,
        "scale": 1.0,
        "shift": 0.0,
    }
    if highest:
        settings["message_degree"] = highest
    early = _read_radial(model, settings, elements)
    _read_repulsion(model, settings, elements)

    note = f"only head {names[index]}" if len(names) > 1 else ""
    energies = model.child("atomic_energies_fn", "mace.modules.blocks.AtomicEnergiesBlock")
    references = np.atleast_2d(energies.tensor("atomic_energies", note=note))
    if references.shape != (len(names), len(elements)):
        energies.fail(f"atomic_energies has the shape {references.shape}")
    settings["reference_energies"] = tuple(references[index].tolist())
    if root.kind == kinds[1]:
        block = model.child("scale_shift", "mace.modules.blocks.ScaleShiftBlock")
        for name in ("scale", "shift"):
            values = np.atleast_1d(block.tensor(name, note=note))
            if values.shape != (len(names),):
                block.fail(f"{name} needs one value for each head, not {values.shape}")
            settings[name] = float(values[index])
    if "repulsion_radii" in settings:
        # ScaleShiftMACE adds the repulsion before the scale and MACE has no scale.
        settings["repulsion_scale"] = settings["scale"]

    scalars, full = f"{channels}x0e", _natural([channels] * (highest + 1))
    embedding = model.child("node_embedding", "mace.modules.blocks.LinearNodeEmbeddingBlock")
    table = _linear(embedding.child("linear", _LINEAR), f"{len(elements)}x0e", scalars)[0]
    blocks, nonlinear = _read_blocks(model, layers)
    if early == nonlinear:
        model.fail(
            "a nonlinear block with the cutoff in its radial basis is not supported, because its "
            "energy jumps at the cutoff"
            if nonlinear
            else "a cutoff after the radial network is supported for nonlinear blocks only"
        )
    stored, neighbors, readouts = [], [], []
    for t, (interaction, product, readout) in enumerate(blocks):
        last = t == layers - 1
        before, after = full if t else scalars, scalars if last else full
        parts, mean = _read_interaction(interaction, settings, before, after)
        neighbors.append(mean)
        residual = interaction.kind != _FIRST_BLOCK
        stored.append(_Layer(**parts, **_read_product(product, settings, after, residual)))
        if last:
            final = _read_last_readout(readout, settings, names, index, notes, readout_heads)
        else:
            weight = _linear(readout.child("linear", _LINEAR), after, f"{len(names)}x0e", note)
            readouts.append(weight[0][:, index : index + 1])
    if len(set(neighbors)) > 1:
        model.fail("the layers have different mean numbers of neighbors")
    settings["mean_neighbors"] = neighbors[0]
    settings["first_residual"] = blocks[0][0].kind != _FIRST_BLOCK
    _check_edges(model, settings, [layer.edge for layer in stored])
    model.expect("use_agnostic_product", settings["shared_product"], optional=True)
    # Our settings have these entries only where a model differs from the usual form.
    if not settings["shared_product"]:
        del settings["shared_product"]
    if nonlinear:
        settings["nonlinear"] = True
    unknown = [name for module in opened for name in module.leftovers()]
    if unknown:
        raise ValueError(f"the model has parts that this version does not know: {unknown}")
    uses = tuple(use for module in opened for use in module.uses)
    return _Stored(settings, table, stored, readouts, final, notes), names[index], uses


# Conversion


def _values(points: np.ndarray, l_max: int) -> np.ndarray:
    exponents, table, _ = harmonic_tables(l_max)
    return np.prod(points[:, None, :] ** exponents, axis=2) @ table


def basis_change(l_max: int) -> np.ndarray:
    """Return the orthogonal matrix ``T`` with ``upstream density = T @ our density``.

    Upstream has the harmonics of ``(z, x, y)`` with positive signs only, and its vectors have the
    opposite direction.

    Args:
        l_max: Largest degree.

    Returns:
        Matrix over the packed harmonics. It does not mix degrees.
    """

    points = np.random.default_rng(0).normal(size=(4 * (l_max + 1) ** 2, 3))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    orders = np.concatenate([np.arange(-degree, degree + 1) for degree in range(l_max + 1)])
    signs = (-1.0) ** (np.abs(orders) + (orders < 0))
    ours, theirs = _values(-points, l_max), _values(points[:, [2, 0, 1]], l_max) * signs
    change = np.zeros((len(orders), len(orders)))
    for degree in range(l_max + 1):
        block = degree_slice(degree)
        change[block, block] = np.linalg.lstsq(ours[:, block], theirs[:, block])[0].T
    change[np.abs(change) < 1e-12] = 0.0
    return change


def _is_symmetric(table: np.ndarray, densities: int) -> bool:
    lead = table.ndim - densities - 1
    limit = TOLERANCE * np.abs(table).max()
    return all(
        np.abs(table - table.swapaxes(axis, axis + 1)).max() <= limit
        for axis in range(lead, lead + densities - 1)
    )


def _is_ordered(table: np.ndarray, degree: int, l_max: int, change: np.ndarray) -> bool:
    """Compare a table of two densities with the couplings of neighbors.

    Such a table holds the coupling symbols themselves, one pair of degrees after the other. The
    coupling of features and harmonics uses the same symbols, so this also checks their signs in
    the stored model.
    """

    pairs = [(a, b) for d, a, b in _paths(l_max, l_max) if d == degree]
    if table.shape[-1] != len(pairs):
        return False
    table = table.reshape(2 * degree + 1, *change.shape, len(pairs))
    block = degree_slice(degree)
    ours = np.einsum("lm,lijp,ia,jb->mabp", change[block, block], table, change, change)
    expected = np.zeros_like(ours)
    for p, (a, b) in enumerate(pairs):
        tensor = math.sqrt(2 * degree + 1) * coupling(degree, a, b)
        expected[:, degree_slice(a), degree_slice(b), p] = tensor
    return bool(np.abs(ours - expected).max() <= TOLERANCE)


def _contract(table: np.ndarray, densities: int, density: np.ndarray) -> np.ndarray:
    """Apply a table to samples of one density, ``(samples, orders, products)``."""

    if table.ndim == densities + 1:
        table = table[None]
    values = np.einsum("...ik,si->s...k", table, density)
    for _ in range(densities - 1):
        values = np.einsum("s...ik,si->s...k", values, density)
    return values


def _project(
    tables: list[np.ndarray], degree: int, l_max: int, change: np.ndarray, path: str
) -> tuple[list[np.ndarray], float, bool]:
    """Express the stored products of one output degree in ours.

    Returns:
        One matrix for each number of densities with ``stored = M @ ours``, the largest relative
        error of these equations, and whether the table shows the signs of the coupling symbols.
    """

    correlation = len(tables)
    products = mace._Products(l_max, correlation, degree)
    chosen = np.asarray(products.degrees) == degree
    # Products are listed one after the other, each with all its orders.
    row_degrees = np.repeat(np.asarray(products.degrees), 2 * np.asarray(products.degrees) + 1)
    samples = np.random.default_rng(1).normal(size=(60, (l_max + 1) ** 2))
    with mx.stream(mx.cpu):
        ours = np.array(products(mx.array(samples[:, :, None], dtype=mx.float64)))[..., 0]
    ours = ours[:, row_degrees == degree].reshape(len(samples), -1, 2 * degree + 1)
    orders = np.asarray(products.orders)[chosen]
    block = degree_slice(degree)
    ordered = correlation > 1 and _is_ordered(tables[1], degree, l_max, change)
    maps, largest = [], 0.0
    for densities, table in enumerate(tables, start=1):
        name = f"{path}.U_matrix_{densities}"
        if not ordered and not _is_symmetric(table, densities):
            raise ValueError(f"{name} is neither symmetric nor made of ordered couplings")
        theirs = _contract(table, densities, samples @ change.T)
        theirs = np.einsum("lm,slk->smk", change[block, block], theirs)
        basis = (
            ours[:, orders == densities].transpose(0, 2, 1).reshape(-1, sum(orders == densities))
        )
        target = theirs.reshape(-1, table.shape[-1])
        fit, _, rank, _ = np.linalg.lstsq(basis, target)
        error = np.abs(basis @ fit - target).max() / max(np.abs(target).max(), 1e-300)
        if rank < basis.shape[1] or not error <= TOLERANCE:
            raise ValueError(
                f"{name} does not keep rotations and inversion. Its products differ from ours by "
                f"{error:.1e} of their size"
            )
        maps.append(fit.T)
        largest = max(largest, float(error))
    return maps, largest, ordered


def _squeeze(matrices: list[np.ndarray]) -> np.ndarray:
    """Stack one array for each degree. Scalar features have no axis for it."""

    return matrices[0] if len(matrices) == 1 else np.stack(matrices)


def _convert_network(network: _Network, name: str) -> dict[str, np.ndarray]:
    """Name the parts of a network with biases and layer norms."""

    result = {}
    for index, (weight, bias) in enumerate(zip(network.weights, network.biases, strict=True)):
        result[f"{name}.{index}.weight"], result[f"{name}.{index}.bias"] = weight, bias
    for index, (weight, bias) in enumerate(network.norms):
        result[f"{name}.{index}.norm.weight"], result[f"{name}.{index}.norm.bias"] = weight, bias
    return result


def _convert_nonlinear(
    layer: _Layer, parts: _Nonlinear, settings: dict[str, Any]
) -> dict[str, np.ndarray]:
    """Return the parameters of a nonlinear interaction by their names in one layer."""

    channels, l_max = settings["channels"], settings["l_max"]
    basis, elements = settings["bessel_functions"], len(settings["elements"])
    result = {}
    for network, name in ((parts.radial, "radial"), (parts.density, "density")):
        # The network of upstream reads two embeddings, which are maps of the one-hot elements.
        first = network.weights[0]
        ends = zip(
            np.split(first[:, basis:], 2, axis=1), (parts.sender, parts.receiver), strict=True
        )
        columns = [matrix @ table.T / math.sqrt(elements) for matrix, table in ends]
        weights = [np.concatenate([first[:, :basis], *columns], axis=1), *network.weights[1:]]
        result |= _convert_network(replace(network, weights=weights), name)

    def separate(weight: np.ndarray) -> list[np.ndarray]:
        """Split the scalars before the gate in the values themselves and one gate per degree."""
        return np.split(weight.T, l_max + 1, axis=0)

    count = sum(weight.shape[1] > channels for weight in layer.mix)
    mixed = [separate(weight) for weight in layer.mix[:count]]
    result["mix.weight"] = np.stack([m[0] for m in mixed] + [w.T for w in layer.mix[count:]])
    result["gate.weight"] = np.stack([np.stack(m[1:]) for m in mixed], axis=1)
    own = separate(parts.own[0])
    result["own.weight"] = _squeeze([own[0], *(weight.T for weight in parts.own[1:])])
    result["own_gate.weight"] = np.stack(own[1:])
    factors = [parts.factors[0] / mace._SILU_SCALE] + [parts.factors[1] / mace._GATE_SCALE] * l_max
    remix = zip(factors, parts.remix, strict=True)
    result["remix.weight"] = np.stack([factor * weight.T for factor, weight in remix])
    result["divisor.weight"] = parts.divisor
    result["skip.weight"] = _squeeze([weight.T for weight in layer.skip])
    return result


def _convert_interaction(layer: _Layer, residual: bool) -> dict[str, np.ndarray]:
    """Return the parameters of a plain interaction by their names in one layer."""

    result, factors = {}, [1.0] + [factor / mace._SILU_SCALE for factor in layer.factors]
    for index, (factor, weight) in enumerate(zip(factors, layer.radial, strict=True)):
        result[f"radial.{index}.weight"] = factor * weight.T
    mix = np.stack([weight.T for weight in layer.mix])
    if residual:
        skip = [weight.transpose(1, 2, 0) for weight in layer.skip]
        result["skip.weight"] = skip[0] if len(skip) == 1 else np.stack(skip, axis=1)
    else:
        # Upstream applies a common matrix and then one for the element.
        skip = np.stack(layer.skip).transpose(2, 0, 3, 1)
        mix = skip @ mix / math.sqrt(skip.shape[-1])
    result["mix.weight"] = mix
    return result


def _convert(stored: _Stored) -> tuple[dict[str, np.ndarray], float, bool]:
    """Return our parameters, the largest error of the tables and whether they show all signs."""

    settings = stored.settings
    l_max, last = settings["l_max"], settings["layers"] - 1
    change = basis_change(l_max)
    result, largest, shown = {"embedding.weight": stored.embedding}, 0.0, True
    for t, layer in enumerate(stored.layers):
        parts = {"up.weight": _squeeze([weight.T for weight in layer.up])}
        if layer.nonlinear:
            parts |= _convert_nonlinear(layer, layer.nonlinear, settings)
        else:
            parts |= _convert_interaction(layer, t > 0 or settings["first_residual"])
        products = []
        for degree, (tables, weights) in enumerate(zip(layer.tables, layer.weights, strict=True)):
            path = f"products.{t}.symmetric_contractions.contractions.{degree}"
            maps, error, signs = _project(tables, degree, l_max, change, path)
            largest, shown = max(largest, error), shown and signs
            products += [
                np.einsum("qk,zqc->zkc", matrix, weight)
                for matrix, weight in zip(maps, weights, strict=True)
            ]
        parts["product.weight"] = np.concatenate(products, axis=1)
        parts["out.weight"] = _squeeze([weight.T for weight in layer.out])
        result |= {f"layers.{t}.{name}": value for name, value in parts.items()}
    for t, weight in enumerate(stored.readouts):
        result[f"readouts.{t}.0.weight"] = weight.T
    for index, weight in enumerate(stored.last.weights):
        factor = stored.last.factor / mace._SILU_SCALE if index else 1.0
        result[f"readouts.{last}.{index}.weight"] = factor * weight.T
    for index, bias in enumerate(stored.last.biases, start=1):
        result[f"readouts.{last}.{index}.bias"] = bias
    return result, largest, shown


def _notes(uses: Sequence[TensorUse], error: float, signs: bool) -> tuple[str, ...]:
    """Say where numbers change their precision, and where the signs of the couplings come from."""

    counts = Counter(use.dtype for use in uses)
    listed = ", ".join(f"{count} tensors in {dtype}" for dtype, count in sorted(counts.items()))
    tables = " and ".join(sorted({use.dtype for use in uses if ".U_matrix_" in use.path}))
    constant = max(use.deviation for use in uses)
    return (
        f"The file has {listed}. All floating-point tensors are widened to float64 without a loss.",
        f"Exact constants replace stored ones that deviate by up to {constant:.1e} of their value.",
        f"Exact couplings replace the tables in {tables}, which deviate by up to {error:.1e} of "
        "their size.",
        "The parameters are calculated in float64. MACEModel rounds them to its own type.",
        "The tables of the file confirm the signs of the couplings between features and harmonics."
        if signs
        else "The tables of the file do not show the signs of the couplings between features and "
        "harmonics. They follow e3nn 0.4.4.",
    )


def read_mace(
    root: ModuleRecord, *, head: str | None = None, readout_heads: str | None = None
) -> MACESource:
    """Convert a stored MACE model of upstream.

    Supported are ``MACE`` and ``ScaleShiftMACE`` with the agnostic interaction blocks or with
    nonlinear blocks in all layers, features with the same number of ``0e``, ``1o`` and ``2e``,
    another number of channels on the edges, Bessel functions, the ZBL repulsion, and the linear,
    nonlinear and biased readouts.

    Args:
        root: Outermost module.
        head: Name of the head. A model with several heads needs it.
        readout_heads: Rule for the hidden channels of several heads in the biased readout,
            ``"separate"`` or ``"mixed"``. Only a model whose energy depends on it needs it, see
            `MACEModel.load`. It changes nothing in other models.

    Returns:
        Settings, parameters and the use of every tensor.

    Raises:
        ValueError: If the head is missing or unknown, if our network cannot represent the model, if
            the tree has a part that this version does not know, or if ``readout_heads`` is unknown
            or the model needs it.
    """

    if readout_heads is not None and readout_heads not in mace._READOUT_HEADS:
        known = " or ".join(map(repr, mace._READOUT_HEADS))
        raise ValueError(f"readout_heads must be {known}, not {readout_heads!r}")
    # One copy of each number in FP64 and one in our layout.
    count = sum(array.size for array in root.all_tensors().values())
    _admission.admit(additional_bytes=16 * count)
    stored, name, uses = _read(root, head, readout_heads)
    settings: Mapping[str, Any] = stored.settings
    # The checks of the settings come before the calculation.
    config = mace.MACEConfig(**settings)
    parameters, error, signs = _convert(stored)
    notes = (*_notes(uses, error, signs), *stored.notes)
    return MACESource(config, parameters, name, stored.last.rule, uses, error, notes)
