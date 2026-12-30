"""Identity of the Kohn-Sham model that an SCF or linear-response result solved."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from mlx_atomistic.qc._validation import _update_f64_array, _update_int
from mlx_atomistic.qc.mol_grids import GridLevel, MolecularGrid
from mlx_atomistic.qc.mol_xc import FunctionalSpec

if TYPE_CHECKING:
    from mlx_atomistic.qc.mol_ks import RKSResult, UKSResult

_GRID_DOMAIN = b"mlx_atomistic.qc.molecular_grid.v1\0"
_GRID_OWNER_DOMAIN = b"mlx_atomistic.qc.molecular_grid_owners.v1\0"


def tda_reference_fingerprint(result: RKSResult, n_frozen: int) -> str:
    """Bind a TDA amplitude basis to its reference, including orbital order and signs."""
    digest = hashlib.sha256(b"mlx_atomistic.qc.tda_reference.v1\0")
    for value in (
        result.geometry_fingerprint,
        result.basis_fingerprint,
        result.aux_basis_fingerprint,
        result.electronic_embedding_fingerprint,
        result.core_hamiltonian_fingerprint,
    ):
        raw = (value or "").encode()
        _update_int(digest, len(raw))
        digest.update(raw)
    for count in (*result.mo_coefficients.shape, result.n_occ, n_frozen):
        _update_int(digest, count)
    # RKSResult owns contiguous float64 arrays. Hash their buffers without
    # copying a coefficient matrix or retaining the SCF result.
    digest.update(result.orbital_energies)
    digest.update(result.mo_coefficients)
    return digest.hexdigest()


def compute_grid_fingerprint(grid: MolecularGrid) -> str:
    """Return a SHA-256 digest of the points, weights and owning atoms of ``grid``.

    The level is only a label, so it is left out.
    """

    hasher = hashlib.sha256(_GRID_DOMAIN)
    _update_f64_array(hasher, grid.coords_bohr, "coords_bohr")
    _update_f64_array(hasher, grid.weights, "weights")
    _update_owners(hasher, grid)
    return hasher.hexdigest()


def compute_grid_owner_fingerprint(grid: MolecularGrid) -> str:
    """Return a SHA-256 digest of the owning atom of every point of ``grid``, in order."""

    hasher = hashlib.sha256(_GRID_OWNER_DOMAIN)
    _update_owners(hasher, grid)
    return hasher.hexdigest()


def _update_owners(hasher: hashlib._Hash, grid: MolecularGrid) -> None:
    _update_int(hasher, grid.atom_indices.size)
    hasher.update(np.ascontiguousarray(grid.atom_indices, dtype="<i8").tobytes())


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
        grid_owner_fingerprint: SHA-256 digest of the owning atoms alone. Energies and
            Fock matrices do not depend on them, but nuclear gradients do.
        grid: The grid object that the caller passed to the SCF. It is a reference and
            not a copy. ``None`` if the SCF driver built the grid from ``grid_level``,
            and always ``None`` in a response result. Not compared.
    """

    functional: FunctionalSpec
    density_floor: float | None = None
    grid_level: GridLevel | None = None
    grid_points: int | None = None
    grid_fingerprint: str | None = None
    grid_owner_fingerprint: str | None = None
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
            grid_owner_fingerprint=compute_grid_owner_fingerprint(grid),
            grid=grid,
        )

    def without_grid(self) -> KSModel:
        """Return the same model without the reference to the grid arrays."""

        return self if self.grid is None else replace(self, grid=None)

    def has_functional_of(self, reference: KSModel) -> bool:
        """Return whether both functionals have the same parameters, whatever their names."""

        return replace(self.functional, name=reference.functional.name) == reference.functional

    def has_grid_of(self, reference: KSModel) -> bool:
        """Return whether both use the same points and weights, or one of them uses no grid."""

        return (
            self.grid_fingerprint is None
            or reference.grid_fingerprint is None
            or self.grid_fingerprint == reference.grid_fingerprint
        )

    def differences_from(self, reference: KSModel, *, ignore_grid: bool = False) -> list[str]:
        """Describe how this model differs from ``reference``.

        The list is empty if both define the same energy expression. The name of a
        functional and the level of a grid do not count, only their parameters and points.
        ``ignore_grid`` leaves out the grid but not the density floor.
        """

        differences = []
        own, other = self.functional, reference.functional
        if not self.has_functional_of(reference):
            differences.append(
                f"functional {own.name!r} with other parameters"
                if own.name == other.name
                else f"functional {own.name!r} instead of {other.name!r}"
            )
        # A grid and a floor are comparable only if both functionals use them.
        if self.grid_fingerprint is None or reference.grid_fingerprint is None:
            return differences
        if not ignore_grid and not self.has_grid_of(reference):
            differences.append(
                f"another grid ({self.grid_level!r}, {self.grid_points} points) than "
                f"({reference.grid_level!r}, {reference.grid_points} points)"
            )
        if self.density_floor != reference.density_floor:
            differences.append(
                f"density_floor {self.density_floor!r} instead of {reference.density_floor!r}"
            )
        return differences


def recorded_ks_model(result: RKSResult | UKSResult, name: str) -> KSModel | None:
    """Return the model that an SCF result records, or ``None`` if it is unknown.

    Raises:
        ValueError: If the functional name or grid labels of the result were edited, so
            that they disagree with the model.
    """

    model = result.ks_model
    if model is None:
        return None
    if result.functional != model.functional.name or (
        model.grid_fingerprint is not None
        and (result.grid_level, result.grid_points) != (model.grid_level, model.grid_points)
    ):
        msg = (
            f"{name}.functional, grid_level or grid_points does not match {name}.ks_model. Pass "
            "the result as returned by the SCF"
        )
        raise ValueError(msg)
    return model


def require_scf_model(
    used: KSModel, result: RKSResult | UKSResult, name: str, *, is_grid_omitted: bool
) -> bool:
    """Require a calculation that reuses ``result`` as its solution to use the same model.

    This compares records and does not replace a check of the orbitals. It finds changes
    that are too small for a residual limit, and it says what differs.

    Other points or weights in a grid that the caller passed are not rejected here.
    Coordinates that were rounded to FP32 give another fingerprint for practically the same
    grid, so its effect on the Fock matrix has to decide. That matrix does not depend on
    which atom owns a point, but a gradient does, so other owners are rejected here.

    Args:
        used: Model of the new calculation.
        result: SCF result to reuse. Nothing is compared if its model is unknown.
        name: Argument name used in error messages.
        is_grid_omitted: Whether the caller left the grid to this result.

    Returns:
        Whether the grid is known to be the one of the SCF, or the model is unknown.

    Raises:
        ValueError: If the functional or density floor differs, if an omitted grid could
            not be recovered, or if the points of a grid belong to other atoms.
    """

    scf = result.ks_model
    if scf is None:
        return True
    is_same_grid = used.has_grid_of(scf)
    if is_grid_omitted and not is_same_grid:
        source = (
            f"The grid rebuilt from {name}.grid_level"
            if scf.grid is None
            else f"{name}.ks_model.grid"
        )
        msg = (
            f"{source} is not the grid that the SCF used. Pass the SCF grid as grid, or rerun "
            "the SCF"
        )
        raise ValueError(msg)
    # Grids of different sizes are reported by the caller, which compares the labels.
    if (
        not is_same_grid
        and used.grid_points == scf.grid_points
        and used.grid_owner_fingerprint != scf.grid_owner_fingerprint
    ):
        msg = (
            f"grid.atom_indices assigns points to other atoms than the grid of {name}, or in "
            "another order. The gradient moves each point with its atom. Omit grid to use the "
            "SCF grid, or rerun the SCF with this one"
        )
        raise ValueError(msg)
    differences = used.differences_from(scf, ignore_grid=True)
    if differences:
        msg = (
            f"{name} solves another Kohn-Sham model than the one requested: "
            f"{', '.join(differences)}. Omit these options, and a config that only sets "
            "density_floor, to use those of the SCF. Otherwise rerun the SCF with them"
        )
        raise ValueError(msg)
    return is_same_grid
