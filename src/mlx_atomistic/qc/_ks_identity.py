"""Identity of the Kohn-Sham model that an SCF or linear-response result solved."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from mlx_atomistic.qc._validation import _update_f64_array, _update_int
from mlx_atomistic.qc.mol_grids import GridLevel, MolecularGrid
from mlx_atomistic.qc.mol_xc import FunctionalSpec

_GRID_DOMAIN = b"mlx_atomistic.qc.molecular_grid.v1\0"


def compute_grid_fingerprint(grid: MolecularGrid) -> str:
    """Return a SHA-256 digest of the points, weights and owning atoms of ``grid``.

    The level is only a label, so it is left out.
    """

    hasher = hashlib.sha256(_GRID_DOMAIN)
    _update_f64_array(hasher, grid.coords_bohr, "coords_bohr")
    _update_f64_array(hasher, grid.weights, "weights")
    _update_int(hasher, grid.atom_indices.size)
    hasher.update(np.ascontiguousarray(grid.atom_indices, dtype="<i8").tobytes())
    return hasher.hexdigest()


@dataclass(frozen=True)
class KSModel:
    """Functional, density floor and quadrature that a Kohn-Sham calculation used.

    A functional without semilocal exchange or correlation uses neither a grid nor a
    floor, so all fields except ``functional`` are then ``None``.

    The model records what was requested. It does not prove that a result solves it,
    because the fields of a result can be edited.

    Attributes:
        functional: Resolved functional with all of its parameters.
        density_floor: Density threshold used in the grid integration.
        grid_level: Level label of the grid.
        grid_points: Number of grid points.
        grid_fingerprint: SHA-256 digest of the points, weights and owning atoms.
        grid: The grid object that the caller passed to the SCF. It is a reference and
            not a copy. ``None`` if the SCF driver built the grid from ``grid_level``,
            and always ``None`` in a response result. Not compared.
    """

    functional: FunctionalSpec
    density_floor: float | None = None
    grid_level: GridLevel | None = None
    grid_points: int | None = None
    grid_fingerprint: str | None = None
    grid: MolecularGrid | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_inputs(
        cls, functional: FunctionalSpec, density_floor: float, grid: MolecularGrid | None
    ) -> KSModel:
        """Return the model of a calculation and keep a reference to ``grid``."""

        if grid is None or not functional.has_dft_xc:
            return cls(functional)
        return cls(
            functional,
            density_floor=density_floor,
            grid_level=grid.level,
            grid_points=grid.n_grid,
            grid_fingerprint=compute_grid_fingerprint(grid),
            grid=grid,
        )

    def without_grid(self) -> KSModel:
        """Return the same model without the reference to the grid arrays."""

        return self if self.grid is None else replace(self, grid=None)

    def differences_from(self, reference: KSModel) -> list[str]:
        """Describe how this model differs from ``reference``.

        The list is empty if both define the same energy expression. The name of a
        functional and the level of a grid do not count, only their parameters and points.
        """

        differences = []
        own, other = self.functional, reference.functional
        if replace(own, name=other.name) != other:
            differences.append(
                f"functional {own.name!r} with other parameters"
                if own.name == other.name
                else f"functional {own.name!r} instead of {other.name!r}"
            )
        # A grid and a floor are comparable only if both functionals use them.
        if self.grid_fingerprint is None or reference.grid_fingerprint is None:
            return differences
        if self.grid_fingerprint != reference.grid_fingerprint:
            differences.append(
                f"another grid ({self.grid_level!r}, {self.grid_points} points) than "
                f"({reference.grid_level!r}, {reference.grid_points} points)"
            )
        if self.density_floor != reference.density_floor:
            differences.append(
                f"density_floor {self.density_floor!r} instead of {reference.density_floor!r}"
            )
        return differences
