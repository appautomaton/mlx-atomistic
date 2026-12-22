"""Couple a learned solute energy to a classical periodic system.

``mlx_atomistic.prep.mlmm`` removes the solute's classical internal energy.
`AceFFSoluteForceTerm` supplies the replacement at run time. The embedding is
mechanical, so the solute keeps fixed classical charges for every interaction
with its surroundings.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import mlx.core as mx
import numpy as np

from mlx_atomistic.artifacts import PreparedMLXArtifact
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.tensornet2 import (
    _SYMBOL_TO_Z,
    EV_TO_KJ_MOL_CODATA,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
)
from mlx_atomistic.units import MDUnitSystem

STRIP_SCHEMA = "mlx-atomistic.mlmm-solute-strip.v1"


class SoluteGeometryError(ValueError):
    """Raised when a solute is not one connected molecule inside the PME cutoff."""


class AceFFSoluteForceTerm:
    """Add the AceFF-2.0 vacuum energy of one molecule to a periodic system.

    Combine this term with the force terms of a system prepared by
    ``strip_solute_internal_terms``. On a system that still has the solute's
    classical internal terms, the same energy would count twice.

    Each evaluation unwraps the solute along its bonds, so the input can be
    wrapped in any way. It also checks that every solute pair is closer than the
    PME real-space cutoff and raises `SoluteGeometryError` otherwise. The check
    reads one value back to the host, so the term cannot run inside
    ``mx.compile``. The MD loop compiles only runs without a neighbor manager.

    Virials, pressure diagnostics and NPT are unsupported.
    """

    uses_neighbor_list = False
    supports_virial = False
    supports_npt = False
    # Lets the nonbonded term keep its tile route when this term is present.
    _neighbor_tile_diagnostic_policy = "ignore"

    def __init__(
        self,
        model: AceFFForceTerm,
        active_indices: Sequence[int] | np.ndarray,
        solute_bonds: Sequence[Sequence[int]] | np.ndarray,
        *,
        atom_count: int,
        real_cutoff: float,
        units: MDUnitSystem,
        name: str = "aceff_solute",
    ) -> None:
        """Bind a gas-phase AceFF model to the solute atoms of a larger system.

        `from_artifact` reads every argument except the model from a stripped
        artifact and is the safer choice.

        Args:
            model: AceFF term for the solute in eV and Angstrom. It must use
                ``coulomb_cutoff=None``, ``remove_ref_energy=True``,
                ``energy_scale=1.0`` and zero total charge.
            active_indices: Global index of each solute atom in model order.
            solute_bonds: Global index pairs that connect the whole solute.
            atom_count: Number of atoms in the complete system.
            real_cutoff: PME real-space cutoff in the system's length unit.
            units: Units of the system's coordinates and energies.
            name: Energy component label for MD diagnostics.
        """

        if model.coulomb_cutoff is not None:
            msg = (
                "AceFF must use gas-phase Coulomb with coulomb_cutoff=None because the "
                f"solvent is explicit, got {model.coulomb_cutoff:g}"
            )
            raise ValueError(msg)
        if model.remove_ref_energy is not True:
            raise ValueError("AceFF must use remove_ref_energy=True in a hybrid system")
        if model.energy_scale != 1.0:
            msg = f"AceFF must return eV with energy_scale=1.0, got {model.energy_scale:g}"
            raise ValueError(msg)
        if model.total_charge != 0.0:
            msg = f"AceFF solute charge must be zero, got {model.total_charge:g}"
            raise ValueError(msg)
        active = np.asarray(active_indices)
        if (
            active.ndim != 1
            or not np.issubdtype(active.dtype, np.integer)
            or np.any((active < 0) | (active >= atom_count))
            or np.unique(active).size != active.size
        ):
            raise ValueError("active_indices must be unique, in-range integer atom indices")
        if active.size != model._n_atoms:
            msg = f"AceFF describes {model._n_atoms} atoms but the solute has {active.size}"
            raise ValueError(msg)
        # Only kJ/mol passes validation, so the energy factor is always from eV.
        units.validate()

        self.model = model
        self.name = name
        self.real_cutoff = float(real_cutoff)
        self.length_scale = units.coordinate_scale_to_angstrom
        self.energy_scale = EV_TO_KJ_MOL_CODATA
        self._atom_count = int(atom_count)
        self._solute = active.astype(np.int64)
        self._bonds = np.asarray(solute_bonds, dtype=np.int64).reshape((-1, 2))
        self._active = as_mx_array(active.astype(np.int32), dtype=mx.int32)
        tree = _bond_tree(self._solute, self._bonds)
        # Row a of the path matrix marks the tree edges between the root and atom a.
        paths = np.zeros((active.size, len(tree)), dtype=np.float32)
        for edge, (parent, child) in enumerate(tree):
            paths[child] = paths[parent]
            paths[child, edge] = 1.0
        parents_children = np.asarray(tree, dtype=np.int32).reshape((-1, 2))
        self._parents = as_mx_array(parents_children[:, 0], dtype=mx.int32)
        self._children = as_mx_array(parents_children[:, 1], dtype=mx.int32)
        self._paths = as_mx_array(paths)
        self._checked_cell: tuple[Cell, mx.array] | None = None

    @classmethod
    def from_artifact(
        cls,
        artifact: PreparedMLXArtifact,
        weights: TensorNet2Weights,
        config: TensorNet2Config,
        *,
        name: str = "aceff_solute",
    ) -> AceFFSoluteForceTerm:
        """Build the term from an artifact whose solute was stripped.

        Args:
            artifact: Artifact made with ``strip_solute_internal_terms``.
            weights: Validated AceFF-2.0 weights.
            config: Validated AceFF-2.0 configuration.
            name: Energy component label for MD diagnostics.

        Returns:
            A term for the recorded solute in the artifact's units.

        Raises:
            ValueError: If the artifact has no stripping record, physical units
                or PME cutoff.
        """

        record = artifact.metadata.get("protocol_metadata", {}).get("mlmm", {})
        if record.get("schema") != STRIP_SCHEMA:
            msg = (
                "artifact has no solute stripping record. Adding AceFF to a complete "
                "classical system would count the solute's internal energy twice"
            )
            raise ValueError(msg)
        if artifact.unit_system is None:
            raise ValueError("artifact must declare physical units")
        real_cutoff = np.asarray(artifact.arrays.get("pme_real_cutoff", ()))
        if real_cutoff.size != 1:
            raise ValueError("artifact must have PME configured")
        solute = np.asarray(record["solute_indices"], dtype=np.int64)
        symbols = np.asarray(artifact.arrays["symbols"])[solute]
        model = AceFFForceTerm(
            weights,
            config,
            np.asarray([_SYMBOL_TO_Z[str(symbol)] for symbol in symbols]),
            coulomb_cutoff=None,
            remove_ref_energy=True,
        )
        return cls(
            model,
            solute,
            record["solute_bonds"],
            atom_count=artifact.atom_count,
            real_cutoff=float(real_cutoff.item()),
            units=artifact.unit_system,
            name=name,
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the solute energy and its forces on the complete system.

        Args:
            positions: Full-system coordinates, shape ``(N, 3)``, wrapped or not.
            cell: Orthorhombic periodic cell of the classical system.
            pairs: Accepted for interface uniformity and ignored.

        Returns:
            Scalar energy and ``(N, 3)`` forces, exactly zero on every other atom.

        Raises:
            SoluteGeometryError: If a solute pair reaches the PME real-space
                cutoff or that cutoff exceeds half the shortest box edge.
        """

        del pairs
        positions = as_mx_array(positions)
        if positions.shape != (self._atom_count, 3):
            msg = f"positions must have shape ({self._atom_count}, 3), got {positions.shape}"
            raise ValueError(msg)
        lengths = self._cell_lengths(cell)
        molecule = self._unwrapped_solute(positions, lengths)
        self._require_within_cutoff(molecule, positions, lengths)
        energy, model_forces = self.model.energy_forces(self.length_scale * molecule)
        # The chain rule through the coordinate conversion gives the length factor.
        solute_forces = (self.length_scale * self.energy_scale) * model_forces
        forces = mx.zeros_like(positions).at[self._active].add(solute_forces)
        return self.energy_scale * energy, forces

    def _cell_lengths(self, cell: Cell | None) -> mx.array:
        """Return the box edges, checking each new cell object once."""

        if self._checked_cell is not None and self._checked_cell[0] is cell:
            return self._checked_cell[1]
        if cell is None or not cell.is_orthorhombic:
            raise ValueError("a hybrid solute requires an orthorhombic periodic cell")
        lengths = mx.diag(cell.matrix)
        _require_cutoff_fits_cell(self.real_cutoff, np.asarray(lengths, dtype=np.float64))
        self._checked_cell = (cell, lengths)
        return lengths

    def _unwrapped_solute(self, positions: mx.array, lengths: mx.array) -> mx.array:
        """Return the solute as one molecule relative to its first atom.

        The image shifts and the origin are constants for differentiation. The
        derivative with respect to each atom is then the identity.
        """

        local = positions[self._active]
        steps = local[self._children] - local[self._parents]
        shifts = mx.round(local[0] / lengths) + mx.matmul(
            self._paths, mx.round(steps / lengths)
        )
        # Unwrapping must not add rounding to the stored coordinates. Moving the
        # molecule to the box around zero only shrinks them, and a box edge split
        # into two short parts has exact FP32 products with small integers.
        coarse = mx.round(lengths * 64.0) / 64.0
        molecule = local - mx.stop_gradient(shifts * coarse)
        molecule = molecule - mx.stop_gradient(shifts * (lengths - coarse))
        return molecule - mx.stop_gradient(molecule[0])

    def _require_within_cutoff(
        self, molecule: mx.array, positions: mx.array, lengths: mx.array
    ) -> None:
        delta = molecule[:, None] - molecule[None]
        within = mx.all(mx.sum(delta * delta, axis=-1) < self.real_cutoff**2)
        if not within.item():
            # The FP64 check names the atoms and also rejects nonfinite positions.
            require_solute_within_cutoff(
                np.asarray(positions),
                self._solute,
                self._bonds,
                cell_lengths=np.asarray(lengths),
                real_cutoff=self.real_cutoff,
            )


def require_solute_within_cutoff(
    positions: np.ndarray,
    solute_indices: np.ndarray,
    solute_bonds: np.ndarray,
    *,
    cell_lengths: np.ndarray,
    real_cutoff: float,
) -> float:
    """Check that every excluded solute pair lies inside the PME real-space cutoff.

    PME cancels an excluded pair exactly only while its real-space part is
    evaluated. A pair beyond the cutoff leaves an energy error and a jump at
    the crossing.

    Args:
        positions: Full-system coordinates, wrapped or unwrapped.
        solute_indices: Global atom indices of the solute.
        solute_bonds: Global index pairs that connect the whole solute.
        cell_lengths: Orthorhombic box edges in the coordinate unit.
        real_cutoff: PME real-space cutoff in the coordinate unit.

    Returns:
        The largest solute pair distance.

    Raises:
        SoluteGeometryError: If the largest distance is not below ``real_cutoff``
            or ``real_cutoff`` exceeds half the shortest box edge.
    """

    solute = np.asarray(solute_indices, dtype=np.int64)
    lengths = np.asarray(cell_lengths, dtype=np.float64)
    _require_cutoff_fits_cell(real_cutoff, lengths)
    molecule = _unwrapped_solute(positions, solute, solute_bonds, lengths)
    distances = np.linalg.norm(molecule[:, None] - molecule[None], axis=-1)
    if not np.all(np.isfinite(distances)):
        msg = "solute positions must be finite"
        raise SoluteGeometryError(msg)
    first, second = np.unravel_index(int(np.argmax(distances)), distances.shape)
    extent = float(distances[first, second])
    if extent >= real_cutoff:
        msg = (
            f"solute atoms {solute[first]} and {solute[second]} are {extent:.4f} apart, "
            f"which is not below real_cutoff {real_cutoff:g}"
        )
        raise SoluteGeometryError(msg)
    return extent


def _require_cutoff_fits_cell(real_cutoff: float, cell_lengths: np.ndarray) -> None:
    half_edge = 0.5 * float(cell_lengths.min())
    if not 0.0 < real_cutoff <= half_edge:
        msg = (
            f"real_cutoff {real_cutoff:g} must be positive and at most half the "
            f"shortest box edge {half_edge:g}"
        )
        raise SoluteGeometryError(msg)


def _unwrapped_solute(
    positions: np.ndarray,
    solute: np.ndarray,
    solute_bonds: np.ndarray,
    cell_lengths: np.ndarray,
) -> np.ndarray:
    """Return solute coordinates as one connected molecule by walking its bonds."""

    molecule = np.asarray(positions, dtype=np.float64)[solute].copy()
    for parent, child in _bond_tree(solute, solute_bonds):
        step = molecule[child] - molecule[parent]
        molecule[child] -= cell_lengths * np.round(step / cell_lengths)
    return molecule


def _bond_tree(solute: np.ndarray, solute_bonds: np.ndarray) -> list[tuple[int, int]]:
    """Return local parent-child pairs in breadth-first order from the first atom."""

    local = {int(atom): index for index, atom in enumerate(solute)}
    neighbors: list[list[int]] = [[] for _ in range(solute.size)]
    for left, right in np.asarray(solute_bonds, dtype=np.int64).reshape((-1, 2)):
        neighbors[local[int(left)]].append(local[int(right)])
        neighbors[local[int(right)]].append(local[int(left)])
    tree: list[tuple[int, int]] = []
    seen = {0}
    queue = deque([0])
    while queue:
        parent = queue.popleft()
        for child in neighbors[parent]:
            if child not in seen:
                seen.add(child)
                tree.append((parent, child))
                queue.append(child)
    if len(seen) != solute.size:
        missing = [int(solute[index]) for index in range(solute.size) if index not in seen]
        msg = f"solute bonds do not connect atoms {missing} to atom {int(solute[0])}"
        raise SoluteGeometryError(msg)
    return tree


__all__ = [
    "STRIP_SCHEMA",
    "AceFFSoluteForceTerm",
    "SoluteGeometryError",
    "require_solute_within_cutoff",
]
