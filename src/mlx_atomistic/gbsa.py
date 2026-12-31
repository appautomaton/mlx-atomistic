"""GB-OBC implicit solvent with ACE surface-area approximation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.core import Cell, _stricter_limit, as_mx_array

DEFAULT_SOLVENT_DIELECTRIC = 78.5
DEFAULT_SOLUTE_DIELECTRIC = 1.0
DEFAULT_SURFACE_AREA_ENERGY_KJ_MOL_A2 = 0.0225936
DEFAULT_PROBE_RADIUS_A = 1.4
DEFAULT_RADIUS_OFFSET_A = 0.09
DEFAULT_COULOMB_CONSTANT_KJ_MOL_ANGSTROM = 1389.3545764438198


def _zero_energy(positions: mx.array) -> mx.array:
    return mx.sum(positions[:, 0] * 0.0)


def _tile_ranges(count: int, width: int) -> Iterator[tuple[int, int, slice, slice]]:
    """Visit each block of the upper triangle once, including partial blocks."""
    for i, left in enumerate(range(0, count, width)):
        for j, right in enumerate(range(left, count, width), start=i):
            if left == right and min(width, count - left) == 1:
                continue
            yield (
                i,
                j,
                slice(left, min(left + width, count)),
                slice(right, min(right + width, count)),
            )


def _distance_squared(delta: mx.array) -> mx.array:
    return mx.maximum(mx.sum(delta * delta, axis=-1), 1e-12)


def _tile_mask(i: int, j: int, size: int) -> mx.array | None:
    if i != j:
        return None
    indices = mx.arange(size, dtype=mx.int32)
    return indices[:, None] < indices[None, :]


def _masked(value: mx.array, mask: mx.array | None) -> mx.array:
    return value if mask is None else mx.where(mask, value, 0.0)


def _cache_guard():
    if mx.default_device().type == mx.DeviceType.gpu:
        return _stricter_limit(mx.set_cache_limit, 128 << 20)
    return nullcontext()


@mx.custom_function
def _first_derivatives(x, h, dx, dh):
    return dx, dh


@_first_derivatives.vjp
def _no_second_derivatives(primals, cotangents, outputs):
    raise NotImplementedError("Tiled GBSA supports first derivatives only")


@_first_derivatives.jvp
def _no_second_tangents(primals, tangents):
    raise NotImplementedError("Tiled GBSA supports first derivatives only")


def _leaf(value: mx.array) -> mx.array:
    """Return the evaluated array without its derivative graph.

    DLPack shares the buffer where MLX supports it. A CPU-only build cannot
    alias a CPU array, so leave copy unset and let MLX copy there.
    """
    return mx.from_dlpack(value)


class _TileGradient:
    """Accumulate both endpoints of one displacement derivative before releasing it."""

    def __init__(
        self,
        x: mx.array,
        width: int,
        *,
        cell_gradient: Cell | None = None,
        separate_tapes: bool = False,
    ):
        self.x = x
        self.blocks = [mx.zeros_like(x[s : s + width]) for s in range(0, x.shape[0], width)]
        self.cell = cell_gradient
        self.separate_tapes = separate_tapes
        self.matrix = mx.zeros((3, 3), dtype=x.dtype)

    def results(self, *values: mx.array) -> tuple[mx.array, ...]:
        if not self.separate_tapes:
            return values
        # Under an outer mx.grad, eval alone keeps the nested derivative graph.
        # Borrow each evaluated result as a fresh MLX leaf *before* accumulating
        # it.
        mx.eval(*values)
        return tuple(_leaf(value) for value in values)

    def add(
        self, i: int, j: int, left: slice, right: slice, derivative: mx.array, *outputs: mx.array
    ) -> None:
        # At a fixed lattice image the displacement Jacobians are +I and -I.
        self.blocks[i] = self.blocks[i] + mx.sum(derivative, axis=1)
        self.blocks[j] = self.blocks[j] - mx.sum(derivative, axis=0)
        if self.cell is not None:
            # External differentiation can also request cell strain. Let Cell
            # propagate its own integer basis transform, including skew lattices.
            raw = self.x[left, None, :] - self.x[None, right, :]
            _, (dh,) = mx.vjp(
                lambda h: Cell(h).minimum_image(raw), [self.cell.matrix], [derivative]
            )
            self.matrix = self.matrix + self.results(dh)[0]
        mx.eval(self.blocks[i], self.blocks[j], self.matrix, *outputs)

    def positions(self) -> mx.array:
        return mx.concatenate(self.blocks) if self.blocks else mx.zeros_like(self.x)


def _vector_parameter(value: object, *, count: int, name: str) -> mx.array:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float32)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} values must be finite"
        raise ValueError(msg)
    return as_mx_array(array)


@dataclass(frozen=True)
class GBSAForcePotential:
    """Generalized-Born OBC implicit solvent plus ACE nonpolar term.

    Positions and radii are in Angstrom. Energies are in kJ/mol.
    Each atom interacts with every other atom. The optional ``tile_size``
    sets the maximum number of atoms on either side of a pair block.
    The default is 256. Smaller blocks reduce scratch space while retaining
    the complete OBC2 descreening, polar energy and ACE surface-area term.
    The scalar energy methods support first derivatives in positions and cell.
    """

    # Position validation reads a scalar before the differentiated energy.
    supports_compile = False

    charges: object
    radius: object
    scale: object
    solvent_dielectric: float = DEFAULT_SOLVENT_DIELECTRIC
    solute_dielectric: float = DEFAULT_SOLUTE_DIELECTRIC
    surface_area_energy: float = DEFAULT_SURFACE_AREA_ENERGY_KJ_MOL_A2
    probe_radius: float = DEFAULT_PROBE_RADIUS_A
    radius_offset: float = DEFAULT_RADIUS_OFFSET_A
    coulomb_constant: float = DEFAULT_COULOMB_CONSTANT_KJ_MOL_ANGSTROM
    name: str = "gbsa"
    supports_virial: bool = True
    tile_size: int = 256

    def __post_init__(self) -> None:
        if (
            isinstance(self.tile_size, (bool, np.bool_))
            or not isinstance(self.tile_size, (int, np.integer))
            or self.tile_size < 1
        ):
            raise ValueError("tile_size must be a positive integer")
        object.__setattr__(self, "tile_size", int(self.tile_size))
        charges = np.asarray(self.charges, dtype=np.float32)
        if charges.ndim != 1:
            msg = "charges must have shape (n_atoms,)"
            raise ValueError(msg)
        if not np.all(np.isfinite(charges)):
            msg = "charges values must be finite"
            raise ValueError(msg)
        count = charges.shape[0]
        # Linear host staging and three retained MLX parameter vectors.
        _admission.admit(additional_bytes=6 * count * 4)
        radius = np.asarray(self.radius, dtype=np.float32)
        scale = np.asarray(self.scale, dtype=np.float32)
        if radius.shape != (count,):
            msg = f"radius must have shape ({count},)"
            raise ValueError(msg)
        if scale.shape != (count,):
            msg = f"scale must have shape ({count},)"
            raise ValueError(msg)
        if not np.all(np.isfinite(radius)) or np.any(radius <= 0.0):
            msg = "radius values must be finite and positive"
            raise ValueError(msg)
        if not np.all(np.isfinite(scale)) or np.any(scale < 0.0):
            msg = "scale values must be finite and non-negative"
            raise ValueError(msg)
        radius_offset = float(self.radius_offset)
        if not np.isfinite(radius_offset) or radius_offset < 0.0:
            msg = "radius_offset must be finite and non-negative"
            raise ValueError(msg)
        if np.any(radius <= radius_offset):
            msg = "radius values must be larger than radius_offset"
            raise ValueError(msg)
        for name in (
            "solvent_dielectric",
            "solute_dielectric",
            "surface_area_energy",
            "probe_radius",
            "coulomb_constant",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                msg = f"{name} must be finite"
                raise ValueError(msg)
            if name.endswith("dielectric") and value <= 0.0:
                msg = f"{name} must be positive"
                raise ValueError(msg)
            if name in {"probe_radius", "coulomb_constant"} and value < 0.0:
                msg = f"{name} must be non-negative"
                raise ValueError(msg)
        object.__setattr__(self, "charges", as_mx_array(charges))
        object.__setattr__(self, "radius", _vector_parameter(radius, count=count, name="radius"))
        object.__setattr__(self, "scale", _vector_parameter(scale, count=count, name="scale"))

    @property
    def required_neighbor_cutoff(self) -> float:
        """Return infinity because every pair contributes to the Born radii."""

        return float("inf")

    def _all_pairs_forecast_bytes(
        self, n_atoms: int, *, cell: Cell | None, pairs_provided: bool
    ) -> int:
        """Cover linear accumulators and one tile, including the local reverse pass."""
        del pairs_provided
        # The caller's pairs cannot narrow the solvent model. Allow space for
        # radii, their adjoints, force blocks, and the final concatenations.
        width = min(self.tile_size, n_atoms) if n_atoms > 1 else 0
        # Cover a nested MLX derivative tape plus the previous tile's outputs.
        # Triclinic image selection can hold 27 three-vectors per displacement
        # plus their squares, distances and selected images.
        values = 320 + (320 if cell is not None and not cell.is_orthorhombic else 0)
        return 4096 + 4 * (128 * n_atoms + values * width**2)

    def _validate_positions(self, positions: object, cell: Cell | None) -> mx.array:
        _admission.ensure_workspace(
            self._all_pairs_forecast_bytes(self.charges.size, cell=cell, pairs_provided=False)
        )
        positions_mx = as_mx_array(positions)
        if positions_mx.ndim != 2 or positions_mx.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if positions_mx.shape[0] != self.charges.shape[0]:
            msg = f"positions must contain {self.charges.shape[0]} atoms"
            raise ValueError(msg)
        if not bool(mx.all(mx.isfinite(positions_mx)).item()):
            msg = "positions values must be finite"
            raise ValueError(msg)
        return positions_mx

    def _validated_pairs(self, pairs: object | None, count: int) -> mx.array | None:
        if pairs is None:
            return None
        if isinstance(pairs, mx.array):
            pair_mx = pairs.astype(mx.int32)
            if pair_mx.size == 0:
                return mx.zeros((0, 2), dtype=mx.int32)
            if pair_mx.ndim != 2 or pair_mx.shape[1] != 2:
                msg = "pairs must have shape (n, 2)"
                raise ValueError(msg)
            min_idx = mx.min(pair_mx)
            max_idx = mx.max(pair_mx)
            mx.eval(min_idx, max_idx)
            if int(min_idx.item()) < 0 or int(max_idx.item()) >= count:
                msg = "pairs contain atom indices outside [0, n_atoms)"
                raise ValueError(msg)
            return pair_mx
        array = np.asarray(pairs, dtype=np.int32)
        if array.size == 0:
            array = np.empty((0, 2), dtype=np.int32)
        if array.ndim != 2 or array.shape[1] != 2:
            msg = "pairs must have shape (n, 2)"
            raise ValueError(msg)
        if array.size and (np.any(array < 0) or np.any(array >= count)):
            msg = "pairs contain atom indices outside [0, n_atoms)"
            raise ValueError(msg)
        return mx.array(array, dtype=mx.int32)

    def _born_radii(self, integral: mx.array) -> mx.array:
        offset_radius = self.radius - self.radius_offset
        psi = integral * offset_radius
        tanh_arg = psi - 0.8 * psi * psi + 4.85 * psi * psi * psi
        return 1.0 / (1.0 / offset_radius - mx.tanh(tanh_arg) / self.radius)

    def _born_integral(
        self,
        r: mx.array,
        offset_radius1: mx.array,
        offset_radius2: mx.array,
        scale2: mx.array,
    ) -> mx.array:
        scaled_radius2 = scale2 * offset_radius2
        u = r + scaled_radius2
        d = mx.abs(r - scaled_radius2)
        lower = mx.maximum(offset_radius1, d)
        c = (
            2.0
            * (1.0 / offset_radius1 - 1.0 / lower)
            * (scaled_radius2 - r - offset_radius1 >= 0.0)
        )
        radius_difference = r - scaled_radius2 * scaled_radius2 / r
        value = 0.5 * (
            1.0 / lower
            - 1.0 / u
            + 0.25 * (1.0 / (u * u) - 1.0 / (lower * lower)) * radius_difference
            + 0.5 * mx.log(lower / u) / r
            + c
        )
        return mx.where(r + scaled_radius2 - offset_radius1 >= 0.0, value, 0.0)

    def _integral_tile(
        self,
        delta: mx.array,
        left: slice,
        right: slice,
        mask: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        r = mx.sqrt(_distance_squared(delta))
        a = self.radius[left, None] - self.radius_offset
        b = self.radius[None, right] - self.radius_offset
        ab = self._born_integral(r, a, b, self.scale[None, right])
        ba = self._born_integral(r, b, a, self.scale[left, None])
        return mx.sum(_masked(ab, mask), axis=1), mx.sum(_masked(ba, mask), axis=0)

    def _integrals(self, x: mx.array, cell: Cell | None) -> mx.array:
        """Pass one sums both directed descreening integrals into atom-sized storage."""
        count = x.shape[0]
        totals = [
            mx.zeros_like(self.radius[s : s + self.tile_size])
            for s in range(0, count, self.tile_size)
        ]
        for i, j, left, right in _tile_ranges(count, self.tile_size):
            delta = x[left, None, :] - x[None, right, :]
            if cell is not None:
                delta = cell.minimum_image(delta)
            mask = _tile_mask(i, j, delta.shape[0])
            a, b = self._integral_tile(delta, left, right, mask)
            totals[i] = totals[i] + a
            totals[j] = totals[j] + b
            mx.eval(totals[i], totals[j])
        return mx.concatenate(totals) if totals else mx.zeros_like(self.radius)

    def _atomic_energy(self, born: mx.array, *, surface_only: bool) -> mx.array:
        ratio = self.radius / born
        ratio6 = ratio * ratio * ratio * ratio * ratio * ratio
        surface = mx.sum(
            4.0
            * np.pi
            * self.surface_area_energy
            * (self.radius + self.probe_radius)
            * (self.radius + self.probe_radius)
            * ratio6
        )
        if surface_only:
            return surface
        dielectric = (1.0 / self.solute_dielectric) - (1.0 / self.solvent_dielectric)
        return -0.5 * self.coulomb_constant * dielectric * mx.sum(self.charges**2 / born) + surface

    def _pair_energy_tile(
        self,
        delta: mx.array,
        a: mx.array,
        b: mx.array,
        left: slice,
        right: slice,
        mask: mx.array | None,
    ) -> mx.array:
        r2 = _distance_squared(delta)
        product = a[:, None] * b[None, :]
        f = mx.sqrt(r2 + product * mx.exp(-r2 / (4.0 * product)))
        dielectric = (1.0 / self.solute_dielectric) - (1.0 / self.solvent_dielectric)
        charges = self.charges[left, None] * self.charges[None, right]
        return mx.sum(_masked(-self.coulomb_constant * dielectric * charges / f, mask))

    def _energy_from_integrals(
        self,
        x: mx.array,
        cell: Cell | None,
        integral: mx.array,
        *,
        surface_only: bool,
        gradient: _TileGradient,
    ) -> mx.array:
        """Evaluate energy and propagate derivatives through the radii."""
        count = x.shape[0]
        if not count:
            return _zero_energy(x)
        born = self._born_radii(integral)
        atomic, db = mx.value_and_grad(partial(self._atomic_energy, surface_only=surface_only))(
            born
        )
        atomic, db = gradient.results(atomic, db)
        adjoints = [db[s : s + self.tile_size] for s in range(0, count, self.tile_size)]

        # Pass two accumulates the pair energy, direct force and both dE/dB terms.
        pairs = mx.array(0.0, dtype=x.dtype)
        if not surface_only:
            for i, j, left, right in _tile_ranges(count, self.tile_size):
                delta = x[left, None, :] - x[None, right, :]
                if cell is not None:
                    delta = cell.minimum_image(delta)
                mask = _tile_mask(i, j, delta.shape[0])
                energy, (direct, da, db) = mx.value_and_grad(
                    self._pair_energy_tile, argnums=(0, 1, 2)
                )(delta, born[left], born[right], left, right, mask)
                energy, direct, da, db = gradient.results(energy, direct, da, db)
                pairs = pairs + energy
                adjoints[i] = adjoints[i] + da
                adjoints[j] = adjoints[j] + db
                gradient.add(i, j, left, right, direct, pairs, adjoints[i], adjoints[j])

        # Pass three recomputes just one integral tile at a time. A global
        # reverse pass would keep every pair intermediate on the MLX tape.
        _, (weights,) = mx.vjp(self._born_radii, [integral], [mx.concatenate(adjoints)])
        (weights,) = gradient.results(weights)
        mx.eval(weights)
        for i, j, left, right in _tile_ranges(count, self.tile_size):
            delta = x[left, None, :] - x[None, right, :]
            if cell is not None:
                delta = cell.minimum_image(delta)
            mask = _tile_mask(i, j, delta.shape[0])
            _, (indirect,) = mx.vjp(
                partial(self._integral_tile, left=left, right=right, mask=mask),
                [delta],
                [weights[left], weights[right]],
            )
            gradient.add(i, j, left, right, gradient.results(indirect)[0])
        return atomic + pairs

    def _differentiable_energy(
        self,
        x: mx.array,
        cell: Cell | None,
        *,
        surface_only: bool,
    ) -> mx.array:
        """Retain just the energy and its position and cell derivatives for MLX."""
        if not x.size:
            return _zero_energy(x)
        matrix = mx.zeros((3, 3), dtype=x.dtype) if cell is None else cell.matrix
        with _cache_guard():
            # Start a separate graph, then restore the chain rule below.
            pos = _leaf(x)
            box = None if cell is None else Cell(_leaf(matrix))
            integral = self._integrals(pos, box)
            gradient = _TileGradient(pos, self.tile_size, cell_gradient=box, separate_tapes=True)
            energy = self._energy_from_integrals(
                pos, box, integral, surface_only=surface_only, gradient=gradient
            )
            dx, dh = gradient.positions(), gradient.matrix
            mx.eval(energy, dx, dh)

        @mx.custom_function
        def value(pos, matrix):
            return energy

        @value.vjp
        def backward(primals, cotangent, output):
            gx, gh = _first_derivatives(*primals, dx, dh)
            return cotangent * gx, cotangent * gh

        @value.jvp
        def forward(primals, tangents):
            gradients = _first_derivatives(*primals, dx, dh)
            return sum(
                mx.sum(t * g) for t, g in zip(tangents, gradients, strict=True) if t is not None
            )

        return value(x, matrix)

    def ace_surface_area_energy(self, positions: object, cell: Cell | None = None) -> mx.array:
        """Return the ACE nonpolar (surface-area) solvation energy.

        MLX supports first derivatives in positions and cell. A second
        derivative raises ``NotImplementedError``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances.

        Returns:
            The nonpolar solvation energy as a scalar array.
        """

        positions = self._validate_positions(positions, cell)
        return self._differentiable_energy(positions, cell, surface_only=True)

    def potential_energy(
        self,
        positions: object,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> mx.array:
        """Return the GB/SA implicit-solvent energy (polar + nonpolar terms).

        MLX supports first derivatives in positions and cell. A second
        derivative raises ``NotImplementedError``. Use ``energy_forces`` when
        the calculation needs both the scalar energy and forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances.
            pairs: Ignored. Every distinct pair contributes to the calculation.

        Returns:
            Total implicit-solvent energy as a scalar array.
        """

        del pairs
        positions = self._validate_positions(positions, cell)
        return self._differentiable_energy(positions, cell, surface_only=False)

    def energy_forces(
        self,
        positions: object,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the GB/SA implicit-solvent energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image distances.
            pairs: Ignored. Every distinct pair contributes to the calculation.

        Returns:
            An ``(energy, forces)`` tuple with energy in kJ/mol and forces of
            shape ``(n_atoms, 3)`` in kJ/mol/Angstrom.
        """

        del pairs
        positions = self._validate_positions(positions, cell)
        with _cache_guard():
            integral = self._integrals(positions, cell)
            gradient = _TileGradient(positions, self.tile_size)
            energy = self._energy_from_integrals(
                positions, cell, integral, surface_only=False, gradient=gradient
            )
            return energy, -gradient.positions()


__all__ = [
    "DEFAULT_PROBE_RADIUS_A",
    "DEFAULT_RADIUS_OFFSET_A",
    "DEFAULT_SOLUTE_DIELECTRIC",
    "DEFAULT_SOLVENT_DIELECTRIC",
    "DEFAULT_SURFACE_AREA_ENERGY_KJ_MOL_A2",
    "GBSAForcePotential",
]
