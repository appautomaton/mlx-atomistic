"""Sparse equivariant contractions with generated Metal kernels for all derivatives.

Both contractions of an equivariant network are derivatives of a multilinear form with a
constant sparse table. `ChannelProduct` belongs to ``sum w_t a[i_t] b[j_t] c[k_t]`` for each
atom and channel, and `PairContraction` to the same kind of form with a sum over the neighbors.
The derivative of such a form with respect to one argument is again a derivative of the same
form. One source generator therefore covers the value and the gradients of every order, which a
loss on forces needs.

Each contraction also has a route of ordinary MLX operations. It serves the CPU and FP64, and it
is the reference for the kernel. The kernel runs by default for FP32 on Metal.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from typing import Literal, NamedTuple

import mlx.core as mx
import numpy as np

from mlx_atomistic._metal_precision import matmul_fp32
from mlx_atomistic.mlip_graph import PairList

Route = Literal["kernel", "plain"]

_forced_route: Route | None = None
# Kernels run with at most this many threads in a group. The limit of a pipeline falls with its
# register use, and all generated kernels stay above this value.
_GROUP_THREADS = 256
_CHANNEL_PARTS = 4


@contextmanager
def contraction_route(route: Route | None):
    """Force one route inside a ``with`` block, for tests and benchmarks.

    The choice applies when MLX records an operation. A function that was compiled before keeps
    its route.

    Args:
        route: ``"kernel"``, ``"plain"``, or ``None`` for the automatic choice.

    Yields:
        Nothing. The previous choice returns at the end of the block.
    """

    global _forced_route
    previous, _forced_route = _forced_route, route
    try:
        yield
    finally:
        _forced_route = previous


def selected_route(dtype: mx.Dtype) -> Route:
    """Return the route that a contraction of this type takes on the current device."""

    on_metal = dtype == mx.float32 and mx.default_device() == mx.gpu and mx.metal.is_available()
    if _forced_route == "kernel" and not on_metal:
        raise RuntimeError("the kernel route needs FP32 arrays and the Metal device")
    return _forced_route or ("kernel" if on_metal else "plain")


class _Term(NamedTuple):
    """One entry of a table, with the component index in each argument and its weight."""

    indices: tuple[int, ...]
    weight: float


def _literal(value: float) -> str:
    text = f"{value:.9g}"
    return f"{text}f" if "." in text or "e" in text else f"{text}.0f"


def _scaled(weight: float, expression: str) -> str:
    return expression if weight == 1.0 else f"{_literal(weight)} * {expression}"


class _Lanes:
    """Channels are handled four at a time if their number allows it."""

    def __init__(self, channels: int) -> None:
        self.width = 4 if channels % 4 == 0 else 1
        self.count = channels // self.width
        self.type = "float4" if self.width == 4 else "float"

    def load(self, name: str, offset: str) -> str:
        if self.width == 1:
            return f"{name}[{offset}]"
        return f"float4({', '.join(f'{name}[{offset} + {i}]' for i in range(4))})"

    def store(self, name: str, offset: str, value: str) -> str:
        if self.width == 1:
            return f"{name}[{offset}] = {value};"
        return " ".join(f"{name}[{offset} + {i}] = {value}[{i}];" for i in range(4))


def _group_size(width: int, grid: tuple[int, int]) -> tuple[int, int, int]:
    columns = min(width, grid[0], _GROUP_THREADS)
    return columns, max(1, min(grid[1], _GROUP_THREADS // columns)), 1


def _channel_parts(lanes: _Lanes) -> int:
    """Return the number of threads that share the sum over the channels of one pair."""

    return min(_CHANNEL_PARTS, lanes.count)


class ChannelProduct:
    """Sparse bilinear map ``out[n, k, c] = sum_t w_t a[n, i_t, c] b[n, j_t, c]``."""

    def __init__(self, table: Sequence[tuple[int, int, int, float]], sizes: tuple[int, int, int]):
        """Store the table and prepare one map for each argument of the trilinear form.

        Args:
            table: Entries ``(i, j, k, w)``.
            sizes: Number of components of ``a``, ``b`` and the output.
        """

        self.terms = tuple(_Term((int(i), int(j), int(k)), float(w)) for i, j, k, w in table)
        self.sizes = sizes
        # Every pair of factors is formed once, also when several outputs use it.
        self._pairs = sorted({term.indices[:2] for term in self.terms})
        self._matrix = np.zeros((sizes[2], len(self._pairs)))
        for (i, j, k), weight in self.terms:
            self._matrix[k, self._pairs.index((i, j))] += weight
        self._kernels: dict[tuple[int, int], Callable[..., mx.array]] = {}
        self._partials: dict[int, Callable[..., mx.array]] = {}

    def __call__(self, a: mx.array, b: mx.array) -> mx.array:
        """Evaluate the map on the selected route.

        Args:
            a: First factor, shape ``(N, I, C)``.
            b: Second factor, shape ``(N, J, C)``.

        Returns:
            Array of shape ``(N, K, C)``.
        """

        if selected_route(a.dtype) == "kernel":
            return self._partial(2)(a, b)
        rows, columns = (mx.array([pair[side] for pair in self._pairs]) for side in (0, 1))
        products = a[:, rows] * b[:, columns]
        return matmul_fp32(mx.array(self._matrix, dtype=a.dtype), products)

    def _partial(self, output: int) -> Callable[..., mx.array]:
        """Return the derivative of the trilinear form for one argument."""

        if output in self._partials:
            return self._partials[output]
        inputs = [slot for slot in range(3) if slot != output]

        @mx.custom_function
        def apply(first: mx.array, second: mx.array) -> mx.array:
            return self._run(output, first, second)

        @apply.vjp
        def pull(primals, cotangent, _):
            values = dict(zip(inputs, primals, strict=True))
            values[output] = cotangent
            return tuple(
                self._partial(slot)(*(values[other] for other in range(3) if other != slot))
                for slot in inputs
            )

        self._partials[output] = apply
        return apply

    def _run(self, output: int, first: mx.array, second: mx.array) -> mx.array:
        atoms, _, channels = first.shape
        kernel = self._kernels.get((output, channels))
        if kernel is None:
            kernel = self._kernels[output, channels] = mx.fast.metal_kernel(
                name=f"channel_product_{output}",
                input_names=["x", "y"],
                output_names=["out"],
                source=self._source(output, channels),
            )
        lanes = _Lanes(channels)
        grid = (lanes.count, atoms)
        return kernel(
            inputs=[first, second],
            grid=(*grid, 1),
            threadgroup=_group_size(lanes.count, grid),
            output_shapes=[(atoms, self.sizes[output], channels)],
            output_dtypes=[mx.float32],
        )[0]

    def _source(self, output: int, channels: int) -> str:
        lanes = _Lanes(channels)
        inputs = [slot for slot in range(3) if slot != output]
        lines = [f"const uint c = thread_position_in_grid.x * {lanes.width};"]
        lines.append("const uint n = thread_position_in_grid.y;")
        for name, slot in zip("xy", inputs, strict=True):
            for index in sorted({term.indices[slot] for term in self.terms}):
                offset = f"(n * {self.sizes[slot]} + {index}) * {channels} + c"
                lines.append(f"const {lanes.type} {name}{index} = {lanes.load(name, offset)};")
        # Entries that share an output and the second factor share one multiplication.
        rows: dict[int, dict[int, list[str]]] = {k: {} for k in range(self.sizes[output])}
        for term in self.terms:
            left, right = (term.indices[slot] for slot in inputs)
            rows[term.indices[output]].setdefault(right, []).append(
                _scaled(term.weight, f"x{left}")
            )
        for row, factors in rows.items():
            total = " + ".join(f"({' + '.join(xs)}) * y{right}" for right, xs in factors.items())
            lines.append(f"const {lanes.type} o{row} = {total or '0.0f'};")
            offset = f"(n * {self.sizes[output]} + {row}) * {channels} + c"
            lines.append(lanes.store("out", offset, f"o{row}"))
        return "\n".join(lines)


# Arguments of the pair form in the order of the table.
_RADIAL, _FEATURES, _HARMONICS, _DENSITY = range(4)
_NAMES = ("radial", "features", "harmonics", "density")


class PairContraction:
    """Project neighbor features on harmonics and sum over the neighbors of each atom.

    The map is ``density[n, k, c] = sum_neighbors sum_t w_t radial[e, p_t, c]
    features[m, i_t, c] harmonics[e, y_t]``. A pair ``e`` of atoms is stored once. Seen from its
    second atom, harmonics of odd degree change their sign.

    Features of degree 0 need one entry for each harmonic. Features of higher degree have the
    coupling coefficients as weights and one radial function for each path.

    The radial functions can depend on the direction of a pair, for example through the elements
    of the sender and the receiver. The rows ``e`` then belong to the first atom of each pair as
    the center, and the rows ``P + e`` to the second atom.
    """

    def __init__(
        self,
        table: Sequence[tuple[int, int, int, int, float]],
        sizes: tuple[int, int, int, int],
        odd: Sequence[bool],
        *,
        directed: bool = False,
    ) -> None:
        """Store the table and prepare one map for each argument of the form.

        Args:
            table: Entries ``(p, i, y, k, w)``.
            sizes: Number of radial functions, feature components, harmonics and outputs.
            odd: True for each harmonic that changes sign under inversion.
            directed: The radial functions have one row for each direction of a pair.
        """

        self.terms = tuple(_Term((p, i, y, k), float(w)) for p, i, y, k, w in table)
        self.sizes = sizes
        self.odd = tuple(bool(flag) for flag in odd)
        self.directed = directed
        self._kernels: dict[tuple[int, int], Callable[..., mx.array]] = {}
        self._partials: dict[int, Callable[..., mx.array]] = {}
        self._prepare_plain()

    def __call__(
        self, radial: mx.array, features: mx.array, harmonics: mx.array, pairs: PairList
    ) -> mx.array:
        """Evaluate the density of every atom on the selected route.

        Args:
            radial: Radial functions of each pair, shape ``(P, R, C)``, or ``(2 P, R, C)`` if they
                depend on the direction.
            features: Features of each atom, shape ``(A, I, C)``.
            harmonics: Harmonics of each pair vector, shape ``(P, Y)``.
            pairs: Pairs and their positions in the neighbor table.

        Returns:
            Array of shape ``(A, K, C)``.
        """

        if selected_route(radial.dtype) == "kernel":
            index = (pairs.first, pairs.second, pairs.neighbors, pairs.slots, pairs.signs)
            return self._partial(_DENSITY)(radial, features, harmonics, *index, pairs.degree)
        return self._plain(radial, features, harmonics, pairs)

    @property
    def group_count(self) -> int:
        """Number of products of a radial function and a feature component in the table."""

        return len(self._groups)

    def _prepare_plain(self) -> None:
        """Group the entries by radial function and feature, so that each group is one product."""

        self._groups: list[tuple[int, int, list[int]]] = []
        rows: dict[tuple[int, int, int], int] = {}
        for p, i in sorted({term.indices[:2] for term in self.terms}):
            used = sorted({t.indices[2] for t in self.terms if t.indices[:2] == (p, i)})
            for y in used:
                rows[p, i, y] = len(rows)
            self._groups.append((p, i, used))
        matrix = np.zeros((self.sizes[_DENSITY], len(rows)))
        for (p, i, y, k), weight in self.terms:
            matrix[k, rows[p, i, y]] += weight
        identity = matrix.shape[0] == matrix.shape[1] and np.array_equal(matrix, np.eye(len(rows)))
        self._matrix = None if identity else matrix

    def _plain(
        self, radial: mx.array, features: mx.array, harmonics: mx.array, pairs: PairList
    ) -> mx.array:
        used = mx.abs(pairs.signs)
        parity = mx.stack([pairs.signs if odd else used for odd in self.odd], axis=-1)
        seen = (harmonics[pairs.slots] * parity.astype(harmonics.dtype)).swapaxes(1, 2)
        # The gradient of a split joins the parts. That of a slice is an array of full size, which
        # would add up over many groups.
        rows = pairs.directed_slots() if self.directed else pairs.slots
        gathered_radial = mx.split(radial[rows], self.sizes[_RADIAL], axis=2)
        gathered_features = mx.split(features[pairs.neighbors], self.sizes[_FEATURES], axis=2)
        parts = []
        for p, i, block in self._groups:
            weighted = gathered_radial[p][:, :, 0] * gathered_features[i][:, :, 0]
            low, high = block[0], block[-1] + 1
            rows = (
                seen[:, low:high]
                if high - low == len(block)
                else seen[:, mx.array(block, dtype=mx.int32)]
            )
            parts.append(matmul_fp32(rows, weighted))
        joined = mx.concatenate(parts, axis=1)
        if self._matrix is None:
            return joined
        return matmul_fp32(mx.array(self._matrix, dtype=joined.dtype), joined)

    def _partial(self, output: int) -> Callable[..., mx.array]:
        """Return the derivative of the form for one argument as a differentiable function."""

        if output in self._partials:
            return self._partials[output]
        inputs = [slot for slot in range(4) if slot != output]

        @mx.custom_function
        def apply(*arguments: mx.array) -> mx.array:
            return self._run(output, arguments[:3], arguments[3:])

        @apply.vjp
        def pull(primals, cotangent, _):
            values = dict(zip(inputs, primals[:3], strict=True))
            values[output] = cotangent
            index = primals[3:]
            gradients = [
                self._partial(slot)(*(values[o] for o in range(4) if o != slot), *index)
                for slot in inputs
            ]
            return (*gradients, *(mx.zeros_like(array) for array in index))

        self._partials[output] = apply
        return apply

    def _run(
        self, output: int, arguments: Sequence[mx.array], index: Sequence[mx.array]
    ) -> mx.array:
        first, neighbors = index[0], index[2]
        channels = next(array.shape[2] for array in arguments if array.ndim == 3)
        kernel = self._kernels.get((output, channels))
        inputs = [name for slot, name in enumerate(_NAMES) if slot != output]
        if kernel is None:
            kernel = self._kernels[output, channels] = mx.fast.metal_kernel(
                name=f"pair_contraction_{_NAMES[output]}",
                input_names=[*inputs, "first", "second", "neighbors", "slots", "signs", "degree"],
                output_names=["out"],
                source=self._source(output, channels),
            )
        lanes = _Lanes(channels)
        sites = first.shape[0] if output in (_RADIAL, _HARMONICS) else neighbors.shape[0]
        if output == _RADIAL and self.directed:
            sites *= 2
        shape: tuple[int, ...] = (sites, self.sizes[output], channels)
        grid = (lanes.count, sites)
        group = _group_size(lanes.count, grid)
        if output == _HARMONICS:
            parts = _channel_parts(lanes)
            shape, grid = (sites, parts, self.sizes[output]), (parts, sites)
            group = _group_size(parts, grid)
        result = kernel(
            inputs=[*arguments, *index],
            grid=(*grid, 1),
            threadgroup=group,
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )[0]
        return mx.sum(result, axis=1) if output == _HARMONICS else result

    def _source(self, output: int, channels: int) -> str:
        """Write the kernel for one argument of the form."""

        lanes = _Lanes(channels)
        writer = _PairSource(self, output, channels, lanes)
        if output in (_DENSITY, _FEATURES):
            return writer.over_neighbors()
        return writer.over_pairs()


class _PairSource:
    """Metal source of one derivative of a `PairContraction`."""

    def __init__(self, form: PairContraction, output: int, channels: int, lanes: _Lanes) -> None:
        self.form, self.output, self.channels, self.lanes = form, output, channels, lanes
        self.rows = range(form.sizes[output])
        self._declared: set[str] = set()

    def over_neighbors(self) -> str:
        """Walk the neighbor table of the atom that owns the output."""

        # An atom collects density as the center of its edges, and the derivative for its
        # features as the neighbor. The table stores the direction from atom ``n`` to ``m``.
        density = self.output == _DENSITY
        lines = [
            f"const uint c = thread_position_in_grid.x * {self.lanes.width};",
            "const uint n = thread_position_in_grid.y;",
            *self._accumulators(),
            "const uint start = n * neighbors_shape[1];",
            "for (uint s = start; s < start + uint(degree[n]); ++s) {",
            "const uint e = slots[s], m = neighbors[s];",
            f"const float sign = {'' if density else '-'}signs[s];",
            *self._load_harmonics(),
            *self._directed_row("sign > 0.0f"),
            *self._edge(*("nm" if density else "mn"), "sign * ", self._row),
            "}",
            *self._store("n"),
        ]
        return "\n".join(lines)

    def over_pairs(self) -> str:
        """Visit both directions of the pair that owns the output."""

        radial = self.output == _RADIAL
        if radial and self.form.directed:
            return self._over_directions()
        back = "(e + first_shape[0])" if self.form.directed else "e"
        directions = [*self._edge("a", "b", ""), *self._edge("b", "a", "-", back)]
        lines = [
            "const uint e = thread_position_in_grid.y;",
            "const int a = first[e], b = second[e];",
            *self._accumulators(),
        ]
        if radial:
            lines += [
                f"const uint c = thread_position_in_grid.x * {self.lanes.width};",
                "if (a >= 0) {",
                *self._load_harmonics(),
                *directions,
                "}",
                *self._store("e"),
            ]
            return "\n".join(lines)
        # The sum over the channels is split, because one thread for each pair would leave most of
        # the device idle. The caller adds the parts in a fixed order.
        parts, step = _channel_parts(self.lanes), self.lanes.width
        lines += [
            "const uint part = thread_position_in_grid.x;",
            "if (a >= 0) {",
            f"for (uint c = part * {step}; c < {self.channels}; c += {parts * step}) {{",
            *directions,
            "}",
            "}",
        ]
        for row in self.rows:
            total = f"dot(o{row}, float4(1.0f))" if step == 4 else f"o{row}"
            lines.append(f"out[(e * {parts} + part) * {len(self.rows)} + {row}] = {total};")
        return "\n".join(lines)

    def _over_directions(self) -> str:
        """Visit the one direction of a pair that owns a row of the radial functions."""

        lines = [
            "const uint q = thread_position_in_grid.y;",
            "const bool forward = q < first_shape[0];",
            "const uint e = forward ? q : q - first_shape[0];",
            "const int a = forward ? first[e] : second[e], b = forward ? second[e] : first[e];",
            "const float sign = forward ? 1.0f : -1.0f;",
            *self._accumulators(),
            f"const uint c = thread_position_in_grid.x * {self.lanes.width};",
            "if (a >= 0) {",
            *self._load_harmonics(),
            *self._edge("a", "b", "sign * "),
            "}",
            *self._store("q"),
        ]
        return "\n".join(lines)

    @property
    def _row(self) -> str:
        return "row" if self.form.directed else "e"

    def _directed_row(self, forward: str) -> list[str]:
        """Find the row of the radial functions, whose center is the first atom if ``forward``."""

        if not self.form.directed:
            return []
        return [f"const uint row = {forward} ? e : e + first_shape[0];"]

    def _edge(self, center: str, neighbor: str, sign: str, row: str = "e") -> list[str]:
        """Add the terms of one directed edge to the accumulators.

        The density belongs to ``center`` and the features to ``neighbor``. ``sign`` is a prefix
        that applies the orientation of the edge to harmonics of odd degree. ``row`` is the row of
        the radial functions.
        """

        lines: list[str] = []

        def value(name: str, expression: str) -> str:
            if name not in self._declared:
                self._declared.add(name)
                lines.append(f"const {self.lanes.type} {name} = {expression};")
            return name

        def signed(component: int, factor: str) -> str:
            return f"({sign}{factor})" if self.form.odd[component] else factor

        groups: dict[tuple[int, int], list[_Term]] = {}
        for term in self.form.terms:
            groups.setdefault(term.indices[:2], []).append(term)
        # Both directions of a pair can appear in one kernel with different radial functions.
        prefix = "r" if row == "e" else "r_"
        for (p, i), terms in groups.items():
            radial = feature = ""
            if self.output != _RADIAL:
                radial = value(f"{prefix}{p}", self._load(_RADIAL, row, p))
            if self.output != _FEATURES:
                feature = value(f"h_{neighbor}{i}", self._load(_FEATURES, neighbor, i))
            if self.output in (_DENSITY, _HARMONICS):
                shared = value(f"g_{neighbor}{p}_{i}", f"{radial} * {feature}")
                for (_, _, y, k), weight in terms:
                    if self.output == _DENSITY:
                        target, other = k, f"y{y}"
                    else:
                        target, other = y, value(f"d_{center}{k}", self._load(_DENSITY, center, k))
                    term = _scaled(weight, f"{shared} * {signed(y, other)}")
                    lines.append(f"o{target} += {term};")
                continue
            projected = " + ".join(
                _scaled(
                    weight,
                    f"{value(f'd_{center}{k}', self._load(_DENSITY, center, k))} * "
                    f"{signed(y, f'y{y}')}",
                )
                for (_, _, y, k), weight in terms
            )
            target, factor = (p, feature) if self.output == _RADIAL else (i, radial)
            lines.append(f"o{target} += {factor} * ({projected});")
        return lines

    def _accumulators(self) -> list[str]:
        return [f"{self.lanes.type} o{row} = 0.0f;" for row in self.rows]

    def _load(self, slot: int, site: str, component: int) -> str:
        offset = f"({site} * {self.form.sizes[slot]} + {component}) * {self.channels} + c"
        return self.lanes.load(_NAMES[slot], offset)

    def _load_harmonics(self) -> list[str]:
        used = sorted({term.indices[_HARMONICS] for term in self.form.terms})
        size = self.form.sizes[_HARMONICS]
        return [f"const float y{y} = harmonics[e * {size} + {y}];" for y in used]

    def _store(self, site: str) -> list[str]:
        size = len(self.rows)
        return [
            self.lanes.store("out", f"({site} * {size} + {row}) * {self.channels} + c", f"o{row}")
            for row in self.rows
        ]


__all__ = ["ChannelProduct", "PairContraction", "contraction_route", "selected_route"]
