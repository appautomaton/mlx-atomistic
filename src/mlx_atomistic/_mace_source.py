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
_SILU = Named("torch.nn.functional.silu")
_MISSING = object()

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
}
_DESCRIPTIVE[_ELEMENT_PRODUCT] = _DESCRIPTIVE[_CONVOLUTION]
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
        use: ``"used"``, or ``"constant"`` for a value that was compared with a known one.
        note: The part of the tensor that enters the model, if it is not all of it.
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
        tensors: Use of every stored tensor.
        table_error: Largest relative deviation of the stored coupling tables from the space of our
            products. It is the rounding of the tables, because their exact space is ours.
        notes: Each place where a number changes its precision, and what the file says about the
            signs of its couplings.
    """

    config: mace.MACEConfig
    parameters: dict[str, np.ndarray]
    head: str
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

    def irreps(self, name: str, expected: str, *, optional: bool = False) -> None:
        """Read representations that must be the expected ones."""

        value = self.attribute(name, expected if optional else _MISSING)
        if value is None or _parse(value) != _parse(expected):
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

    def items(self, name: str) -> list[_Module]:
        """Open a list of modules."""

        parent = self.child(name, _LIST)
        return [parent.child(key) for key in list(parent._children)]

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


def _linear(module: _Module, before: str, after: str, note: str = "") -> list[np.ndarray]:
    """Read an equivariant linear map without a bias.

    Returns:
        One matrix for each connection, input by output, in the order of the inputs.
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
    _instructions(
        module,
        [(i, o, s, totals[o] ** -0.5) for (i, o), s in zip(pairs, shapes, strict=True)],
    )
    weight = module.tensor("weight", (sum(map(math.prod, shapes)),), note)
    module.constant("bias", np.zeros(0))
    module.constant("output_mask", _mask(outputs, {o for _, o in pairs}))
    return _cut(weight, shapes)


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
    module.constant("output_mask", _mask(outputs, {o for _, o in pairs}))
    return _cut(weight, shapes)


def _activation(module: _Module) -> float:
    """Read a scaled SiLU and return its factor."""

    module.expect("f", _SILU)
    module.expect("_is_id", False)
    factor = module.attribute("cst")
    if not isinstance(factor, float) or not 1.6 < factor < 1.75:
        module.fail(f"cst = {factor!r} is not a normalization of SiLU")
    return factor


@dataclass
class _Layer:
    """Weights of one layer in the layout of upstream."""

    up: list[np.ndarray]
    radial: list[np.ndarray]
    factors: list[float]
    mix: list[np.ndarray]
    skip: list[np.ndarray]
    tables: list[list[np.ndarray]]
    weights: list[list[np.ndarray]]
    out: list[np.ndarray]


@dataclass
class _Stored:
    """Everything that enters our model, in the layout of upstream."""

    settings: dict[str, Any]
    embedding: np.ndarray
    layers: list[_Layer]
    readouts: list[np.ndarray]
    factor: float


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


def _read_radial(model: _Module, settings: dict[str, Any], elements: np.ndarray) -> None:
    block = model.child("radial_embedding", "mace.modules.blocks.RadialEmbeddingBlock")
    if block.attribute("apply_cutoff", True) is not True:
        block.fail("a cutoff after the radial network is not supported")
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
        radii = transform.tensor("covalent_radii", note="other elements are not used")
        if radii.ndim != 1 or len(radii) <= elements[-1]:
            transform.fail("covalent_radii has no value for some elements of the model")
        settings["agnesi_radii"] = tuple(radii[elements].tolist())


def _read_interaction(
    block: _Module, settings: dict[str, Any], before: str, after: str, residual: bool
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
    edge = block.attribute("edge_irreps", None) or before
    if _parse(edge) != _parse(before):
        block.fail(f"edge channels {edge} that differ from the features {before} are not supported")
    for name in ("cueq_config", "oeq_config"):
        block.expect(name, None, optional=True)

    highest = len(_parse(before)) - 1
    paths = _paths(highest, l_max)
    middle = "+".join(f"{channels}x{degree}{'eo'[degree % 2]}" for degree, _, _ in paths)
    convolution = block.child("conv_tp", _CONVOLUTION)
    convolution.irreps("irreps_in1", before)
    convolution.irreps("irreps_in2", harmonics)
    convolution.irreps("irreps_out", middle)
    _instructions(
        convolution,
        [
            (feature, harmonic, p, "uvu", True, math.sqrt(2 * degree + 1), (channels, 1))
            for p, (degree, feature, harmonic) in enumerate(paths)
        ],
    )
    convolution.constant("weight", np.zeros(0))
    convolution.constant("output_mask", _mask(_parse(middle), set(range(len(paths)))))

    network = block.child("conv_tp_weights", "e3nn.nn._fc.FullyConnectedNet")
    widths = network.attribute("hs")
    if widths[0] != settings["bessel_functions"] or widths[-1] != len(paths) * channels:
        network.fail(f"the widths {widths} do not fit the other settings")
    block.expect("radial_MLP", tuple(widths[1:-1]), optional=True)
    if settings.setdefault("radial_widths", tuple(widths[1:-1])) != tuple(widths[1:-1]):
        network.fail("the layers have radial networks with different widths")
    radial, factors = [], []
    for index, (inputs, outputs) in enumerate(itertools.pairwise(widths)):
        layer = network.child(f"layer{index}", "e3nn.nn._fc._Layer")
        for name, value in (("h_in", inputs), ("h_out", outputs), ("var_in", 1), ("var_out", 1)):
            layer.expect(name, value, float(value))
        radial.append(layer.tensor("weight", (inputs, outputs)))
        if index < len(widths) - 2:
            act = layer.child("act", "e3nn.math._normalize_activation.normalize2mom")
            factors.append(_activation(act))
        else:
            layer.expect("act", None, optional=True)

    reshape = block.child("reshape", "mace.modules.irreps_tools.reshape_irreps")
    reshape.irreps("irreps", target)
    reshape.expect("cueq_config", None, optional=True)
    reshape.expect("dims", tuple(2 * degree + 1 for degree in range(l_max + 1)))
    reshape.expect("muls", (channels,) * (l_max + 1))

    ends = (before, after) if residual else (target, target)
    parts = {
        "up": _linear(block.child("linear_up", _LINEAR), before, before),
        "radial": radial,
        "factors": factors,
        "mix": _linear(block.child("linear", _LINEAR), middle, target),
        "skip": _element_product(
            block.child("skip_tp", _ELEMENT_PRODUCT), ends[0], elements, ends[1]
        ),
    }
    # Older models store a number here and newer ones a tensor.
    mean = block.attribute("avg_num_neighbors", None)
    return parts, float(block.tensor("avg_num_neighbors", ()) if mean is None else mean)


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
    elements = len(settings["elements"])
    single = block.attribute("use_agnostic_product", False)
    kinds = 1 if single else elements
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
            note = "one weight for all elements" if single else ""
            weights[-1].append(holder.tensor(name, (kinds, table.shape[-1], channels), note))
            tables[-1].append(table)
            flag = f"weights_{'max' if highest else order - 1 - densities}_zeroed"
            if part.has(flag):
                part.constant(flag, not table.any())
    out = _linear(block.child("linear", _LINEAR), after, after)
    return {"tables": tables, "weights": weights, "out": out}


def _read_last_readout(
    block: _Module, settings: dict[str, Any], names: tuple[str, ...], index: int
) -> tuple[list[np.ndarray], float]:
    """Read the readout of the last layer for one head."""

    before, heads = f"{settings['channels']}x0e", len(names)
    hidden = block.attribute("hidden_irreps")
    total = _parse(hidden)[0][0]
    if _parse(hidden) != [(total, 0, "e")]:
        block.fail(f"hidden_irreps = {hidden} is not supported, expected scalars")
    # Without this number upstream applies no mask, and every head reads all hidden channels.
    masked = block.attribute("num_heads", 1)
    if masked not in (1, heads) or total % masked:
        block.fail(f"num_heads = {masked} does not fit the heads {', '.join(names)}")
    kept = slice(None)
    note = ""
    if masked > 1:
        width = total // masked
        kept = slice(index * width, (index + 1) * width)
        note = f"only head {names[index]}, the mask sets the inputs of other heads to zero"
    settings["readout_width"] = total // masked
    first = _linear(block.child("linear_1", _LINEAR), before, hidden, note)
    second = _linear(
        block.child("linear_2", _LINEAR), hidden, f"{heads}x0e", note or f"head {names[index]}"
    )
    activation = block.child("non_linearity", "e3nn.nn._activation.Activation")
    activation.irreps("irreps_in", hidden)
    activation.irreps("irreps_out", hidden)
    acts = activation.items("acts")
    if len(acts) != 1:
        activation.fail("expected one activation")
    # The divisor counts the channels of all heads, also those that the mask removes.
    last = second[0][kept, index : index + 1] / math.sqrt(masked)
    return [first[0][:, kept], last], _activation(acts[0])


def _read(root: ModuleRecord, head: str | None) -> tuple[_Stored, str, tuple[TensorUse, ...]]:
    """Read and check the whole tree without a calculation."""

    opened: list[_Module] = []
    model = _Module(root, "", opened)
    kinds = ("mace.modules.models.MACE", "mace.modules.models.ScaleShiftMACE")
    if root.kind not in kinds:
        raise ValueError(f"{root.kind} is not supported, only MACE and ScaleShiftMACE are")
    names, index = _read_heads(model, head)
    for name, problem in {
        "pair_repulsion_fn": "a ZBL repulsion is not supported",
        "joint_embedding": "extra inputs such as charge or spin are not supported",
        "embedding_readout": "a readout of the embedding is not supported",
    }.items():
        if model.has(name):
            model.fail(problem)
    for name in ("use_so3", "use_last_readout_only", "keep_last_layer_irreps", "pair_repulsion"):
        model.expect(name, False, optional=True)
    # These repeat what the blocks and tables say, or they matter for LAMMPS only.
    for name in (
        "apply_cutoff",
        "use_reduced_cg",
        "use_agnostic_product",
        "use_edge_irreps_first",
        "edge_irreps",
        "lammps_mliap",
    ):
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
    _read_radial(model, settings, elements)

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

    scalars, full = f"{channels}x0e", _natural([channels] * (highest + 1))
    embedding = model.child("node_embedding", "mace.modules.blocks.LinearNodeEmbeddingBlock")
    table = _linear(embedding.child("linear", _LINEAR), f"{len(elements)}x0e", scalars)[0]
    lists = {name: model.items(name) for name in ("interactions", "products", "readouts")}
    if any(len(blocks) != layers for blocks in lists.values()):
        model.fail("the numbers of interactions, products and readouts are not the same")
    stored, neighbors, readouts, factor = [], [], [], 1.0
    for t, (interaction, product, readout) in enumerate(zip(*lists.values(), strict=True)):
        residual = interaction.kind == _RESIDUAL_BLOCK
        if not residual and (interaction.kind != _FIRST_BLOCK or t > 0):
            name = interaction.kind.rpartition(".")[2]
            interaction.fail(f"{name} is not supported in this place")
        last = t == layers - 1
        before, after = full if t else scalars, scalars if last else full
        parts, mean = _read_interaction(interaction, settings, before, after, residual)
        neighbors.append(mean)
        stored.append(_Layer(**parts, **_read_product(product, settings, after, residual)))
        kind = "NonLinearReadoutBlock" if last else "LinearReadoutBlock"
        if readout.kind != f"mace.modules.blocks.{kind}":
            name = readout.kind.rpartition(".")[2]
            readout.fail(f"a {name} is not supported in this place, only a {kind}")
        if last:
            matrices, factor = _read_last_readout(readout, settings, names, index)
            readouts += matrices
        else:
            weight = _linear(readout.child("linear", _LINEAR), after, f"{len(names)}x0e", note)
            readouts.append(weight[0][:, index : index + 1])
    if len(set(neighbors)) > 1:
        model.fail("the layers have different mean numbers of neighbors")
    settings["mean_neighbors"] = neighbors[0]
    settings["first_residual"] = lists["interactions"][0].kind == _RESIDUAL_BLOCK
    unknown = [name for module in opened for name in module.leftovers()]
    if unknown:
        raise ValueError(f"the model has parts that this version does not know: {unknown}")
    uses = tuple(use for module in opened for use in module.uses)
    return _Stored(settings, table, stored, readouts, factor), names[index], uses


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


def _convert(stored: _Stored) -> tuple[dict[str, np.ndarray], float, bool]:
    """Return our parameters, the largest error of the tables and whether they show all signs."""

    settings = stored.settings
    l_max, layers = settings["l_max"], settings["layers"]
    elements, channels = len(settings["elements"]), settings["channels"]
    change = basis_change(l_max)
    result, largest, shown = {"embedding.weight": stored.embedding}, 0.0, True
    for t, layer in enumerate(stored.layers):
        name = f"layers.{t}."
        result[name + "up.weight"] = _squeeze([weight.T for weight in layer.up])
        factors = [1.0] + [factor / mace._SILU_SCALE for factor in layer.factors]
        for index, (factor, weight) in enumerate(zip(factors, layer.radial, strict=True)):
            result[f"{name}radial.{index}.weight"] = factor * weight.T
        mix = np.stack([weight.T for weight in layer.mix])
        if t == 0 and not settings["first_residual"]:
            # Upstream applies a common matrix and then one for the element.
            skip = np.stack(layer.skip).transpose(2, 0, 3, 1)
            result[name + "mix.weight"] = skip @ mix / math.sqrt(channels)
        else:
            result[name + "mix.weight"] = mix
            skip = [weight.transpose(1, 2, 0) for weight in layer.skip]
            result[name + "skip.weight"] = skip[0] if len(skip) == 1 else np.stack(skip, axis=1)
        products = []
        for degree, (tables, weights) in enumerate(zip(layer.tables, layer.weights, strict=True)):
            path = f"products.{t}.symmetric_contractions.contractions.{degree}"
            maps, error, signs = _project(tables, degree, l_max, change, path)
            largest, shown = max(largest, error), shown and signs
            products += [
                np.einsum("qk,zqc->zkc", matrix, weight)
                for matrix, weight in zip(maps, weights, strict=True)
            ]
        joined = np.concatenate(products, axis=1)
        result[name + "product.weight"] = np.broadcast_to(
            joined, (elements, *joined.shape[1:])
        ).copy()
        result[name + "out.weight"] = _squeeze([weight.T for weight in layer.out])
    for t, weight in enumerate(stored.readouts[:-1]):
        result[f"readouts.{t}.0.weight"] = weight.T
    last = stored.factor / mace._SILU_SCALE * stored.readouts[-1].T
    result[f"readouts.{layers - 1}.1.weight"] = last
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


def read_mace(root: ModuleRecord, *, head: str | None = None) -> MACESource:
    """Convert a stored MACE model of upstream.

    Supported are ``MACE`` and ``ScaleShiftMACE`` with the agnostic interaction blocks, features
    with the same number of ``0e``, ``1o`` and ``2e``, Bessel functions with the cutoff in the
    radial basis, and one hidden layer in the last readout.

    Args:
        root: Outermost module.
        head: Name of the head. A model with several heads needs it.

    Returns:
        Settings, parameters and the use of every tensor.

    Raises:
        ValueError: If the head is missing or unknown, if our network cannot represent the model, or
            if the tree has a part that this version does not know.
    """

    # One copy of each number in FP64 and one in our layout.
    count = sum(array.size for array in root.all_tensors().values())
    _admission.admit(additional_bytes=16 * count)
    stored, name, uses = _read(root, head)
    settings: Mapping[str, Any] = stored.settings
    # The checks of the settings come before the calculation.
    config = mace.MACEConfig(**settings)
    parameters, error, signs = _convert(stored)
    return MACESource(config, parameters, name, uses, error, _notes(uses, error, signs))
