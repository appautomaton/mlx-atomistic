"""Couple a learned or quantum active region to a classical system.

``mlx_atomistic.prep.mlmm`` removes the classical internal energy of a whole
solute or a covalently embedded active region. `AceFFSoluteForceTerm` supplies
the replacement for a whole solute with mechanical embedding.
`AceFFRespSoluteForceTerm` uses AceFF-2-RESP-1 and can replace those charges in
the Coulomb energy between the solute and its environment.
`CovalentMLMMForceTerm` evaluates any isolated active-region model or quantum
chemistry term on an active region capped by link atoms and maps the link-atom
forces back onto the boundary atoms by the exact chain rule.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic._metal_precision import matmul_fp32
from mlx_atomistic._nearest_image import prepare_cell
from mlx_atomistic.artifacts import PreparedMLXArtifact
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.mlip_weights import SUPPORTED_TOTAL_CHARGES
from mlx_atomistic.qc.molecule import (
    _SYMBOL_TO_Z as _ALL_SYMBOL_TO_Z,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM
from mlx_atomistic.tensornet2 import (
    _SYMBOL_TO_Z,
    EV_TO_KJ_MOL_CODATA,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
    tensornet2_energy_forces,
)
from mlx_atomistic.units import MDUnitSystem

STRIP_SCHEMA = "mlx-atomistic.mlmm-solute-strip.v1"
COVALENT_STRIP_SCHEMA = "mlx-atomistic.covalent-mlmm-strip.v1"
EMBEDDING_ARMS = ("control", "static", "dynamic")
# Canonical element symbols supported by PET-MAD checkpoints (atomic numbers 1 through 102).
PET_ELEMENT_SYMBOLS: frozenset[str] = frozenset(
    symbol for symbol, atomic_number in _ALL_SYMBOL_TO_Z.items() if 1 <= atomic_number <= 102
)
# Standard hydrogen link-atom placement ratios g = r(Q1-H) / r(Q1-M1) indexed
# by (Q1_element, M1_element).
DEFAULT_LINK_SCALE_FACTORS: dict[tuple[str, str], float] = {
    ("C", "C"): 0.723,
    ("C", "N"): 0.747,
    ("N", "C"): 0.692,
    ("C", "O"): 0.762,
    ("O", "C"): 0.671,
    ("C", "S"): 0.599,
    ("S", "C"): 0.736,
    ("C", "P"): 0.592,
    ("P", "C"): 0.772,
    ("N", "N"): 0.697,
    ("O", "P"): 0.596,
    ("P", "O"): 0.882,
    ("S", "S"): 0.654,
}
_HARTREE_TO_EV = 27.211386245988
# Units that the built-in molecular terms can have.
_KJ_MOL_PER_ENERGY_UNIT = {
    "kJ/mol": 1.0,
    "kcal/mol": 4.184,
    "eV": EV_TO_KJ_MOL_CODATA,
    "hartree": _HARTREE_TO_EV * EV_TO_KJ_MOL_CODATA,
}
_ANGSTROM_PER_LENGTH_UNIT = {"angstrom": 1.0, "bohr": BOHR_TO_ANGSTROM}
_TRICLINIC_OFFSETS_F64 = np.asarray(
    [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
    ],
    dtype=np.float64,
)
_NEUTRAL_LIMIT_E = 1.0e-3
_RECIPROCAL_CUTOFF_PER_ANGSTROM = 2.0
# Largest Gaussian weight exp(-k^2 / 4 alpha^2) that the reciprocal cutoff may drop. The
# default cutoff reaches it at alpha 0.28 per Angstrom, where gate R4 checks the energy.
_RECIPROCAL_TAIL_LIMIT = 3.0e-6
# Forces on the solute and on its environment for given charge differences.
_PartForces = Callable[[mx.array], tuple[mx.array, mx.array]]
# Degree-12 Chebyshev polynomial coefficients (highest power first) for
# erfcx(x) / t with t = 2 / (x + 2) and u = 1 - 2 * t in [-1, 1], following
# Shepherd and Laframboise (1981). Relative error is below 2e-9 in float64 and
# below 3e-7 in float32 across all x >= 0 without branching or division by x.
_ERFCX_CHEBYSHEV_COEFFS: tuple[float, ...] = (
    -8.5088685118e-06,
    1.3273962967e-06,
    6.7687803059e-05,
    3.2951537339e-05,
    -3.2810014401e-04,
    -4.2702014905e-04,
    1.5440476812e-03,
    3.2418548947e-03,
    -1.0755116152e-02,
    -1.8221384246e-02,
    1.3973603266e-01,
    -3.4358033297e-01,
    5.1079135276e-01,
)


def _erfcx_nonnegative(x: mx.array) -> mx.array:
    """Evaluate the scaled complementary error function ``exp(x**2) * erfc(x)``.

    Args:
        x: Non-negative real MLX array.

    Returns:
        MLX array with the same shape and dtype as ``x`` containing ``erfcx(x)``.
    """

    t = 2.0 / (x + 2.0)
    u = 1.0 - 2.0 * t
    poly = mx.array(_ERFCX_CHEBYSHEV_COEFFS[0], dtype=x.dtype)
    for coeff in _ERFCX_CHEBYSHEV_COEFFS[1:]:
        poly = poly * u + coeff
    return t * poly


def _erfc_exp_nonnegative(x: mx.array, exp_neg_x2: mx.array) -> mx.array:
    """Evaluate ``erfc(x)`` for ``x >= 0`` reusing a precomputed ``exp(-x**2)``.

    Args:
        x: Non-negative real MLX array.
        exp_neg_x2: Precomputed ``mx.exp(-(x * x))`` array matching ``x``.

    Returns:
        Cancellation-free ``erfc(x)`` array matching ``x``.
    """

    return _erfcx_nonnegative(x) * exp_neg_x2


def _erfc_nonnegative(x: mx.array) -> mx.array:
    """Evaluate ``erfc(x)`` for ``x >= 0`` without ``1.0 - erf(x)`` cancellation.

    Uses Cody's exact-square splitting before exponentiation so ``float32``
    rounding of ``x * x`` does not amplify at large ``x``.

    Args:
        x: Non-negative real MLX array.

    Returns:
        Cancellation-free ``erfc(x)`` array matching ``x``.
    """

    limit = 12.0 if x.dtype == mx.float32 else 28.0
    x_clamped = mx.minimum(x, limit)
    x_hi = mx.floor(16.0 * x_clamped) * 0.0625
    exp_neg_x2 = mx.exp(-(x_hi * x_hi)) * mx.exp(-(x_clamped - x_hi) * (x_clamped + x_hi))
    return _erfc_exp_nonnegative(x, exp_neg_x2)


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
    reads one value back to the host, so ``supports_compile`` is ``False`` and
    the MD loop keeps evaluation outside ``mx.compile``.

    Virials, pressure diagnostics and NPT are unsupported.
    """

    uses_neighbor_list: ClassVar[bool] = False
    supports_compile: ClassVar[bool] = False
    supports_virial: ClassVar[bool] = False
    supports_npt: ClassVar[bool] = False
    # Lets the nonbonded term keep its tile route when this term is present.
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"

    def __init__(
        self,
        model: AceFFForceTerm,
        active_indices: Sequence[int] | np.ndarray,
        solute_bonds: Sequence[Sequence[int]] | np.ndarray,
        *,
        atom_count: int,
        real_cutoff: float,
        units: MDUnitSystem,
        total_charge: int = 0,
        name: str = "aceff_solute",
    ) -> None:
        """Bind a gas-phase AceFF model to the solute atoms of a larger system.

        `from_artifact` reads every argument except the model from a stripped
        artifact and is the safer choice.

        Args:
            model: AceFF term for the solute in eV and Angstrom. It must use
                ``coulomb_cutoff=None``, ``remove_ref_energy=True``,
                ``energy_scale=1.0`` and a total charge matching ``total_charge``.
            active_indices: Global index of each solute atom in model order.
            solute_bonds: Global index pairs that connect the whole solute.
            atom_count: Number of atoms in the complete system.
            real_cutoff: PME real-space cutoff in the system's length unit.
            units: Units of the system's coordinates and energies. `Simulation` and the
                ASE calculator refuse the term if their length unit differs.
            total_charge: Net integer solute charge in ``SUPPORTED_TOTAL_CHARGES``.
            name: Energy component label for MD diagnostics.
        """

        charge = _validate_total_charge(total_charge, label="total_charge")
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
        if not np.isfinite(model.total_charge) or model.total_charge != float(charge):
            if charge == 0:
                msg = f"AceFF solute charge must be zero, got {model.total_charge:g}"
            else:
                msg = (
                    f"AceFF solute charge must match total_charge {charge}, "
                    f"got {model.total_charge:g}"
                )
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
        self.total_charge = charge
        self.real_cutoff = float(real_cutoff)
        self.length_scale = units.coordinate_scale_to_angstrom
        self.energy_scale = EV_TO_KJ_MOL_CODATA
        # Only the unit check reads this. It is not part of the checkpoint identity.
        self._outer_units = units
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
        total_charge: int | None = None,
        name: str = "aceff_solute",
    ) -> AceFFSoluteForceTerm:
        """Build the term from an artifact whose solute was stripped.

        Args:
            artifact: Artifact made with ``strip_solute_internal_terms``.
            weights: Validated AceFF-2.0 weights.
            config: Validated AceFF-2.0 configuration.
            total_charge: Optional net integer solute charge. Defaults to the
                ``solute_charge`` recorded in the artifact metadata, or ``0``
                for older artifacts without that field.
            name: Energy component label for MD diagnostics.

        Returns:
            A term for the recorded solute in the artifact's units.

        Raises:
            ValueError: If the artifact has no stripping record, physical units
                or PME cutoff, or if ``total_charge`` is invalid or conflicts
                with the artifact metadata.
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
        recorded_charge = _validate_total_charge(
            record.get("solute_charge", 0), label="artifact solute_charge"
        )
        if total_charge is not None:
            requested_charge = _validate_total_charge(total_charge, label="total_charge")
            if requested_charge != recorded_charge:
                msg = (
                    f"total_charge {requested_charge} conflicts with artifact "
                    f"solute_charge {recorded_charge}"
                )
                raise ValueError(msg)
        solute = np.asarray(record["solute_indices"], dtype=np.int64)
        if "charges" in artifact.arrays:
            classical = np.asarray(artifact.arrays["charges"], dtype=np.float64)
            if classical.shape != (artifact.atom_count,):
                raise ValueError(f"artifact charges must hold {artifact.atom_count} values")
            _require_total_charge("classical solute charges", classical[solute], recorded_charge)
        symbols = np.asarray(artifact.arrays["symbols"])[solute]
        model = AceFFForceTerm(
            weights,
            config,
            np.asarray(
                [_SYMBOL_TO_Z[_normalize_element_symbol(str(symbol))] for symbol in symbols]
            ),
            total_charge=recorded_charge,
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
            total_charge=recorded_charge,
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


class AceFFRespSoluteForceTerm(AceFFSoluteForceTerm):
    """Add the AceFF-2-RESP-1 energy of one molecule and a charge correction.

    The classical system keeps its fixed solute charges in PME. This term adds the
    vacuum energy of the solute and the periodic Coulomb energy ``dE`` between the charge
    differences ``d_i = q_i - q_i_classical`` of the solute atoms ``i`` and the charges
    ``q_j`` of all other atoms ``j``. It is an Ewald sum with two parts::

        direct     = k_e * sum_ij d_i * q_j * erfc(alpha * r_ij) / r_ij
        reciprocal = (4 pi k_e / V) * sum_k exp(-k^2 / (4 alpha^2)) / k^2
                     * Re[conj(sum_i d_i exp(i k r_i)) * sum_j q_j exp(i k r_j)]

    The direct sum takes every pair once, at its nearest image and without a cutoff. The
    reciprocal sum runs over all nonzero lattice vectors up to ``reciprocal_cutoff``. It
    has no background term, because the charge differences sum to zero. The total does
    not depend on ``alpha`` while ``erfc(alpha * L / 2)`` is negligible for the shortest
    box edge ``L``. With ``include_reciprocal=False`` the term keeps only the direct part,
    which is the published formula. That value depends on ``alpha``. The solute's
    interaction with its own periodic images keeps the classical charges.

    ``arm`` selects ``q_i``:

    - ``"control"`` keeps the classical charges, so ``dE`` is zero.
    - ``"static"`` uses the given ``static_charges``.
    - ``"dynamic"`` uses the model charges at the current geometry. The forces then
      include the response of the charges to the solute coordinates.

    The environment also receives forces from ``dE``. The checks and limits of
    `AceFFSoluteForceTerm` apply here too. Every arm evaluates the neural pairs that
    ``model`` selects with ``neural_pairs``. This choice does not change ``dE``, which
    always has all charge pairs.
    """

    def __init__(
        self,
        model: AceFFForceTerm,
        active_indices: Sequence[int] | np.ndarray,
        solute_bonds: Sequence[Sequence[int]] | np.ndarray,
        *,
        atom_count: int,
        real_cutoff: float,
        units: MDUnitSystem,
        charges: Sequence[float] | np.ndarray,
        alpha: float,
        arm: str,
        static_charges: Sequence[float] | np.ndarray | None = None,
        include_reciprocal: bool = True,
        reciprocal_cutoff: float | None = None,
        total_charge: int = 0,
        name: str = "aceff_resp_solute",
    ) -> None:
        """Bind an AceFF-2-RESP-1 model to the solute atoms of a larger system.

        Args:
            model: AceFF-2-RESP-1 term for the solute, with the settings that
                `AceFFSoluteForceTerm` requires.
            active_indices: Global index of each solute atom in model order.
            solute_bonds: Global index pairs that connect the whole solute.
            atom_count: Number of atoms in the complete system.
            real_cutoff: PME real-space cutoff in the system's length unit.
            units: Units of the system's coordinates and energies. `Simulation` and the
                ASE calculator refuse the term if their length unit differs.
            charges: Classical charge of every atom in the complete system.
            alpha: PME splitting parameter in the inverse of the system's length unit.
            arm: ``"control"``, ``"static"`` or ``"dynamic"``.
            static_charges: Solute charges in model order for the static arm, for
                example from `conformer_averaged_charges`. Other arms reject them.
            include_reciprocal: Add the reciprocal part of ``dE``.
            reciprocal_cutoff: Largest lattice vector in the inverse of the system's
                length unit. Defaults to 2.0 per Angstrom, which is enough for
                ``alpha`` up to 0.28 per Angstrom. A larger ``alpha`` needs a cutoff that
                grows in proportion.
            total_charge: Net integer solute charge in ``SUPPORTED_TOTAL_CHARGES``.
            name: Energy component label for MD diagnostics.

        Raises:
            ValueError: If the model is not AceFF-2-RESP-1, the arm and
                ``static_charges`` do not fit together, ``total_charge`` is
                invalid, a charge set does not sum to ``total_charge`` on the
                solute, or ``reciprocal_cutoff`` is too small for ``alpha``.
        """

        super().__init__(
            model,
            active_indices,
            solute_bonds,
            atom_count=atom_count,
            real_cutoff=real_cutoff,
            units=units,
            total_charge=total_charge,
            name=name,
        )
        if not model.config.is_resp:
            raise ValueError("charge embedding needs the AceFF-2-RESP-1 model")
        if arm not in EMBEDDING_ARMS:
            raise ValueError(f"arm must be one of {EMBEDDING_ARMS}, got {arm!r}")
        if (arm == "static") != (static_charges is not None):
            raise ValueError("static_charges are required by the static arm and only there")
        if not (np.isfinite(alpha) and alpha > 0.0):
            raise ValueError(f"alpha must be positive, got {alpha:g}")
        if reciprocal_cutoff is None:
            reciprocal_cutoff = _RECIPROCAL_CUTOFF_PER_ANGSTROM * self.length_scale
        smallest_cutoff = 2.0 * alpha * np.sqrt(-np.log(_RECIPROCAL_TAIL_LIMIT))
        if include_reciprocal and not 0.0 < reciprocal_cutoff < np.inf:
            raise ValueError(f"reciprocal_cutoff must be positive, got {reciprocal_cutoff:g}")
        if include_reciprocal and reciprocal_cutoff < smallest_cutoff:
            msg = (
                f"reciprocal_cutoff {reciprocal_cutoff:g} is too small for alpha {alpha:g}, "
                f"use at least {smallest_cutoff:.4g}"
            )
            raise ValueError(msg)
        classical = np.asarray(charges, dtype=np.float64)
        if classical.shape != (self._atom_count,) or not np.all(np.isfinite(classical)):
            raise ValueError(f"charges must hold {self._atom_count} finite values")
        _require_total_charge(
            "classical solute charges", classical[self._solute], self.total_charge
        )

        self.arm = arm
        self.alpha = float(alpha)
        self.include_reciprocal = bool(include_reciprocal)
        self.reciprocal_cutoff = float(reciprocal_cutoff)
        self._lattice: _ReciprocalLattice | None = None
        self.static_charges = None
        if static_charges is not None:
            frozen = np.asarray(static_charges, dtype=np.float64)
            if frozen.shape != self._solute.shape:
                raise ValueError(f"static_charges must hold {self._solute.size} values")
            _require_total_charge("static_charges", frozen, self.total_charge)
            _require_total_charge("static charge difference", frozen - classical[self._solute], 0)
            self.static_charges = as_mx_array(frozen.astype(np.float32))
        environment = np.setdiff1d(np.arange(self._atom_count), self._solute)
        self._environment = as_mx_array(environment.astype(np.int32), dtype=mx.int32)
        self._classical_charges = as_mx_array(classical[self._solute].astype(np.float32))
        # Coulomb constant times charge, in energy times length per unit charge.
        self._sources = as_mx_array(
            (units.coulomb_constant * classical[environment]).astype(np.float32)
        )
        self._atomic_numbers = np.asarray(model._z_mx)[0]

    @classmethod
    def from_artifact(
        cls,
        artifact: PreparedMLXArtifact,
        weights: TensorNet2Weights,
        config: TensorNet2Config,
        *,
        arm: str,
        static_charges: Sequence[float] | np.ndarray | None = None,
        include_reciprocal: bool = True,
        reciprocal_cutoff: float | None = None,
        total_charge: int | None = None,
        name: str = "aceff_resp_solute",
    ) -> AceFFRespSoluteForceTerm:
        """Build the term from an artifact whose solute was stripped.

        The classical charges and the PME splitting parameter come from the artifact.

        Args:
            artifact: Artifact made with ``strip_solute_internal_terms``.
            weights: Validated AceFF-2-RESP-1 weights.
            config: Validated AceFF-2-RESP-1 configuration.
            arm: ``"control"``, ``"static"`` or ``"dynamic"``.
            static_charges: Solute charges in model order for the static arm.
            include_reciprocal: Add the reciprocal part of ``dE``.
            reciprocal_cutoff: Largest lattice vector in the inverse of the artifact's
                length unit. Defaults to 2.0 per Angstrom.
            total_charge: Optional net integer solute charge. Defaults to the
                ``solute_charge`` recorded in the artifact metadata, or ``0``
                for older artifacts without that field.
            name: Energy component label for MD diagnostics.

        Returns:
            A term for the recorded solute in the artifact's units.

        Raises:
            ValueError: If the artifact has no stripping record, physical units
                or PME settings, if ``total_charge`` is invalid or conflicts
                with the artifact metadata, or if the arm and charges do not
                fit together.
        """

        base = AceFFSoluteForceTerm.from_artifact(
            artifact, weights, config, total_charge=total_charge
        )
        alpha = np.asarray(artifact.arrays.get("pme_alpha", ()))
        if alpha.size != 1:
            raise ValueError("artifact must have PME configured")
        return cls(
            base.model,
            base._solute,
            base._bonds,
            atom_count=artifact.atom_count,
            real_cutoff=base.real_cutoff,
            units=artifact.unit_system,
            charges=artifact.arrays["charges"],
            alpha=float(alpha.item()),
            arm=arm,
            static_charges=static_charges,
            include_reciprocal=include_reciprocal,
            reciprocal_cutoff=reciprocal_cutoff,
            total_charge=base.total_charge,
            name=name,
        )

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the model energy plus ``dE`` and the forces on every atom.

        Args:
            positions: Full-system coordinates, shape ``(N, 3)``, wrapped or not.
            cell: Orthorhombic periodic cell of the classical system.
            pairs: Accepted for interface uniformity and ignored.

        Returns:
            Scalar energy and ``(N, 3)`` forces.
        """

        energy, forces, _ = self.energy_forces_with_components(positions, cell, pairs)
        return energy, forces

    def energy_forces_with_components(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Return energy, forces and the separate model and embedding energies.

        Args:
            positions: Full-system coordinates, shape ``(N, 3)``, wrapped or not.
            cell: Orthorhombic periodic cell of the classical system.
            pairs: Accepted for interface uniformity and ignored.

        Returns:
            Scalar energy, ``(N, 3)`` forces and the energies ``model`` and
            ``embedding``. The embedding energy is ``dE``.
        """

        positions = as_mx_array(positions)
        if self.arm == "dynamic":
            return self._dynamic(positions, cell)
        model_energy, forces = super().energy_forces(positions, cell, pairs)
        if self.arm == "control":
            components = {"model": model_energy, "embedding": mx.zeros_like(model_energy)}
            return model_energy, forces, components
        potential, forces_at = self._coupling(positions, self._cell_lengths(cell))
        difference = self.static_charges - self._classical_charges
        embedding, pair_forces = mx.sum(difference * potential), forces_at(difference)
        components = {"model": model_energy, "embedding": embedding}
        return model_energy + embedding, forces + pair_forces, components

    def _dynamic(
        self, positions: mx.array, cell: Cell | None
    ) -> tuple[mx.array, mx.array, dict[str, mx.array]]:
        """Evaluate the dynamic arm with one forward and one backward model pass."""

        if positions.shape != (self._atom_count, 3):
            msg = f"positions must have shape ({self._atom_count}, 3), got {positions.shape}"
            raise ValueError(msg)
        lengths = self._cell_lengths(cell)
        molecule = self._unwrapped_solute(positions, lengths)
        delta = molecule[:, None] - molecule[None]
        within_mx = mx.all(mx.sum(delta * delta, axis=-1) < self.real_cutoff**2)
        potential, forces_at = self._coupling(positions, lengths)
        # The potential is dE/dq and depends only on positions. As the cotangent of the
        # charges it gives the charge-response force in the model's own backward pass.
        output, model_forces = tensornet2_energy_forces(
            self.model.weights,
            self.model.config,
            self._atomic_numbers,
            self.length_scale * molecule,
            total_charge=self.total_charge,
            coulomb_cutoff=None,
            remove_ref_energy=True,
            charge_cotangent=potential / self.energy_scale,
            neural_pairs=self.model._neural_pairs,
        )
        resp_charges = output.final_charges[:, 0]
        difference = resp_charges - self._classical_charges
        resp_sum_mx = mx.sum(resp_charges)
        diff_sum_mx = mx.sum(difference)
        mx.eval(within_mx, resp_sum_mx, diff_sum_mx)
        if not bool(within_mx.item()):
            require_solute_within_cutoff(
                np.asarray(positions),
                self._solute,
                self._bonds,
                cell_lengths=np.asarray(lengths),
                real_cutoff=self.real_cutoff,
            )
        resp_total = float(resp_sum_mx.item())
        net_difference = float(diff_sum_mx.item())
        if (
            not np.isfinite(resp_total)
            or abs(resp_total - float(self.total_charge)) > _NEUTRAL_LIMIT_E
        ):
            msg = (
                f"dynamic RESP charges must sum to {self.total_charge:d} e within "
                f"{_NEUTRAL_LIMIT_E:g} e, got {resp_total:g} e"
            )
            raise ValueError(msg)
        if not np.isfinite(net_difference) or abs(net_difference) > _NEUTRAL_LIMIT_E:
            msg = (
                f"dynamic charge difference must sum to zero within {_NEUTRAL_LIMIT_E:g} e, "
                f"got {net_difference:g} e"
            )
            raise ValueError(msg)
        embedding, forces = mx.sum(difference * potential), forces_at(difference)
        solute_forces = (self.length_scale * self.energy_scale) * model_forces
        model_energy = self.energy_scale * output.energy_interaction
        components = {"model": model_energy, "embedding": embedding}
        forces = forces.at[self._active].add(solute_forces)
        return model_energy + embedding, forces, components

    def _coupling(
        self, positions: mx.array, lengths: mx.array
    ) -> tuple[mx.array, Callable[[mx.array], mx.array]]:
        """Return ``d(dE)/dq`` on each solute atom and the forces of ``dE``.

        The forces come as a function of the charge differences and hold them fixed. The
        potential is available before the model has computed the charges.
        """

        parts = [self._direct_part(positions, lengths)]
        if self.include_reciprocal:
            parts.append(self._reciprocal_part(positions, lengths))

        def forces_at(difference: mx.array) -> mx.array:
            forces = mx.zeros_like(positions)
            for _, part_forces in parts:
                on_solute, on_environment = part_forces(difference)
                forces = forces.at[self._active].add(on_solute)
                forces = forces.at[self._environment].add(on_environment)
            return forces

        return sum(potential for potential, _ in parts), forces_at

    def _direct_part(
        self, positions: mx.array, lengths: mx.array
    ) -> tuple[mx.array, _PartForces]:
        """Return the screened nearest-image potential and its force function."""

        delta = positions[self._active][:, None] - positions[self._environment][None]
        delta = delta - lengths * mx.round(delta / lengths)
        r2 = mx.sum(delta * delta, axis=-1)
        distance = mx.sqrt(r2)
        alpha_distance = self.alpha * distance
        exp_term = mx.exp(-(self.alpha**2) * r2)
        erfc_term = _erfc_exp_nonnegative(alpha_distance, exp_term)
        pair_potential = self._sources * erfc_term / distance
        gaussian = (2.0 * self.alpha / float(np.sqrt(np.pi))) * exp_term
        radial = (pair_potential + self._sources * gaussian) / r2
        # Force on solute atom i from environment atom j for unit charge on i.
        unit_forces = radial[..., None] * delta

        def forces(difference: mx.array) -> tuple[mx.array, mx.array]:
            pair_forces = difference[:, None, None] * unit_forces
            return mx.sum(pair_forces, axis=1), -mx.sum(pair_forces, axis=0)

        return mx.sum(pair_potential, axis=1), forces

    def _reciprocal_part(
        self, positions: mx.array, lengths: mx.array
    ) -> tuple[mx.array, _PartForces]:
        """Return the reciprocal-space potential and its force function."""

        # The cell check returns the same array until it gets another cell object.
        if self._lattice is None or self._lattice.lengths is not lengths:
            self._lattice = _ReciprocalLattice(lengths, self.alpha, self.reciprocal_cutoff)
        lattice = self._lattice
        # Small phases keep their FP32 accuracy however far a molecule has moved.
        wrapped = positions - lengths * mx.round(positions / lengths)
        solute = lattice.waves(wrapped[self._active])
        environment = lattice.waves(wrapped[self._environment])
        potential, field = lattice.field(solute, lattice.density(environment, self._sources))

        def forces(difference: mx.array) -> tuple[mx.array, mx.array]:
            _, reaction = lattice.field(environment, lattice.density(solute, difference))
            return difference[:, None] * field, self._sources[:, None] * reaction

        return potential, forces


class _ReciprocalLattice:
    """Evaluate Ewald reciprocal-space fields between two sets of point charges.

    On an orthorhombic cell ``exp(i k r)`` is a product of one factor for each axis. The
    lattice is a grid of ``(kx, ky)`` rows and ``kz`` columns, so every sum over atoms or
    lattice vectors is a matrix product. The vectors ``k`` and ``-k`` contribute equally.
    The grid therefore holds one of each pair with twice its weight.
    """

    def __init__(self, lengths: mx.array, alpha: float, cutoff: float) -> None:
        """Tabulate the lattice vectors and weights of one cell."""

        self.lengths = lengths
        edges = np.asarray(lengths, dtype=np.float64)
        spacing = 2.0 * np.pi / edges
        top = np.floor(cutoff / spacing).astype(int)
        nx, ny, nz = np.meshgrid(
            np.arange(top[0] + 1),
            np.arange(-top[1], top[1] + 1),
            np.arange(-top[2], top[2] + 1),
            indexing="ij",
        )
        kx, ky, kz = nx * spacing[0], ny * spacing[1], nz * spacing[2]
        k2 = kx**2 + ky**2 + kz**2
        one_of_each_pair = (nx > 0) | ((nx == 0) & ((ny > 0) | ((ny == 0) & (nz > 0))))
        used = one_of_each_pair & (k2 <= cutoff**2)
        weights = np.zeros_like(k2)
        weights[used] = 2.0 * np.exp(-k2[used] / (4.0 * alpha**2)) / k2[used]
        weights *= 4.0 * np.pi / edges.prod()
        rows = k2.shape[0] * k2.shape[1]
        self._axes = tuple(
            as_mx_array(values.astype(np.float32))
            for values in (kx[:, 0, 0], ky[0, :, 0], kz[0, 0])
        )
        self._k_rows = as_mx_array(
            np.stack([kx[:, :, 0].ravel(), ky[:, :, 0].ravel()], axis=1).astype(np.float32)
        )
        self._weights = as_mx_array(weights.reshape(rows, -1).astype(np.float32))

    def waves(self, points: mx.array) -> tuple[mx.array, mx.array]:
        """Return ``exp(i k r)`` of each point as its row factor and column factor."""

        x, y, z = (mx.exp(1j * points[:, axis, None] * k) for axis, k in enumerate(self._axes))
        return (x[:, :, None] * y[:, None]).reshape(points.shape[0], -1), z

    def density(self, waves: tuple[mx.array, mx.array], charges: mx.array) -> mx.array:
        """Return the weighted structure factor of point charges on the grid."""

        rows, columns = waves
        return self._weights * mx.matmul((charges[:, None] * rows).T, columns)

    def field(
        self, waves: tuple[mx.array, mx.array], density: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Return the potential of a density at each point and minus its gradient."""

        rows, columns = (mx.conj(factor) for factor in waves)
        terms = rows * mx.matmul(columns, density.T)
        terms_z = rows * mx.matmul(columns, (density * self._axes[2]).T)
        imag_terms = mx.imag(terms)
        if imag_terms.shape[0] <= 1:
            # Avoid MLX block_masked_mm gemv kernel misses for M <= 1 with narrow N = 2.
            field_xy = -mx.sum(imag_terms[:, :, None] * self._k_rows[None, :, :], axis=1)
        else:
            field_xy = -matmul_fp32(imag_terms, self._k_rows)
        field_z = -mx.sum(mx.imag(terms_z), axis=1, keepdims=True)
        return mx.sum(mx.real(terms), axis=1), mx.concatenate([field_xy, field_z], axis=1)


def conformer_averaged_charges(
    model: AceFFForceTerm,
    conformers: Sequence[np.ndarray] | np.ndarray,
    active_indices: Sequence[int] | np.ndarray,
    solute_bonds: Sequence[Sequence[int]] | np.ndarray,
) -> np.ndarray:
    """Return fixed solute charges for the static arm.

    The model charges are averaged over the conformers and then over atoms that the
    bond graph cannot tell apart, such as the three hydrogens of a methyl group.

    Args:
        model: AceFF-2-RESP-1 term for the solute.
        conformers: Solute coordinates in Angstrom, shape ``(C, n, 3)``.
        active_indices: Global index of each solute atom in model order.
        solute_bonds: Global index pairs that connect the whole solute.

    Returns:
        One FP64 charge for each atom in model order.

    Raises:
        ValueError: If the model is not AceFF-2-RESP-1, there is no conformer or
            ``active_indices`` has the wrong length.
        SoluteGeometryError: If the bonds do not connect exactly the solute atoms.
    """

    if not model.config.is_resp:
        raise ValueError("charge averaging needs the AceFF-2-RESP-1 model")
    if len(conformers) == 0:
        raise ValueError("conformers must hold at least one geometry")
    numbers = np.asarray(model._z_mx)[0]
    active = np.asarray(active_indices, dtype=np.int64)
    if active.shape != numbers.shape:
        raise ValueError(f"active_indices must hold {numbers.size} atoms, got {active.size}")
    _bond_tree(active, solute_bonds)
    charges = np.mean(
        [np.asarray(model.charges(frame), dtype=np.float64)[:, -1] for frame in conformers],
        axis=0,
    )
    # Refine the element labels by the labels of the bonded atoms until they are stable.
    neighbors = _bond_neighbors(active, solute_bonds)
    labels = [int(number) for number in numbers]
    for _ in range(numbers.size):
        keys = [(labels[a], *sorted(labels[b] for b in neighbors[a])) for a in range(numbers.size)]
        ranks = {key: rank for rank, key in enumerate(sorted(set(keys)))}
        labels = [ranks[key] for key in keys]
    totals = np.bincount(labels, weights=charges)
    return (totals / np.bincount(labels))[labels]


def _validate_total_charge(value: object, *, label: str = "total_charge") -> int:
    """Validate that a net charge is a non-bool integer in ``SUPPORTED_TOTAL_CHARGES``."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{label} must be an integer in {SUPPORTED_TOTAL_CHARGES}, got {value!r}"
        raise ValueError(msg)
    charge = int(value)
    if charge not in SUPPORTED_TOTAL_CHARGES:
        msg = f"{label} must be in {SUPPORTED_TOTAL_CHARGES}, got {charge}"
        raise ValueError(msg)
    return charge


def _require_total_charge(label: str, charges: np.ndarray, expected: int = 0) -> None:
    total = float(np.sum(charges, dtype=np.float64))
    if not np.all(np.isfinite(charges)) or not abs(total - float(expected)) <= _NEUTRAL_LIMIT_E:
        if expected == 0:
            raise ValueError(f"{label} must sum to zero, got {total:g} e")
        raise ValueError(f"{label} must sum to {expected:d} e, got {total:g} e")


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


def _bond_neighbors(
    solute: np.ndarray, solute_bonds: Sequence[Sequence[int]] | np.ndarray
) -> list[list[int]]:
    """Return the local indices of the atoms bonded to each solute atom."""

    local = {int(atom): index for index, atom in enumerate(solute)}
    neighbors: list[list[int]] = [[] for _ in range(solute.size)]
    for left, right in np.asarray(solute_bonds, dtype=np.int64).reshape((-1, 2)).tolist():
        if left not in local or right not in local:
            msg = f"solute bond ({left}, {right}) has an atom outside the solute"
            raise SoluteGeometryError(msg)
        neighbors[local[left]].append(local[right])
        neighbors[local[right]].append(local[left])
    return neighbors


def _bond_tree(solute: np.ndarray, solute_bonds: np.ndarray) -> list[tuple[int, int]]:
    """Return local parent-child pairs in breadth-first order from the first atom."""

    neighbors = _bond_neighbors(solute, solute_bonds)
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


def _normalize_element_symbol(symbol: object) -> str:
    """Normalize an element symbol and verify it exists in the periodic table."""

    if not isinstance(symbol, str):
        msg = f"element symbol must be a string, got {symbol!r}"
        raise ValueError(msg)
    normalized = symbol.strip().capitalize()
    if normalized not in _ALL_SYMBOL_TO_Z:
        msg = f"unsupported element symbol: {symbol!r}"
        raise ValueError(msg)
    return normalized


def _element_symbol_to_z(symbol: str) -> int:
    """Map an element symbol to its atomic number."""

    return _ALL_SYMBOL_TO_Z[_normalize_element_symbol(symbol)]


def _require_nonbool_int(value: object, *, label: str) -> int:
    """Validate that a value is an integer and not a bool."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        msg = f"{label} must be an integer, got {value!r}"
        raise ValueError(msg)
    return int(value)


def _require_positive_float(value: object, *, label: str) -> float:
    """Validate that a value is a finite positive real scalar."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{label} must be a positive finite real number, got {value!r}"
        raise ValueError(msg)
    scalar = float(value)
    if not np.isfinite(scalar) or scalar <= 0.0:
        msg = f"{label} must be positive and finite, got {value!r}"
        raise ValueError(msg)
    return scalar


def _as_float_mx(value: mx.array | np.ndarray | Sequence[Sequence[float]]) -> mx.array:
    """Convert numeric coordinates to an MLX array while preserving floating dtype."""

    if isinstance(value, mx.array):
        if mx.issubdtype(value.dtype, mx.floating):
            return value
        return value.astype(mx.float32)
    return as_mx_array(value)


@dataclass(frozen=True)
class LinkAtomSpec:
    """Specification of one covalent-boundary link atom.

    Each link atom caps a cut covalent bond ``(q1_global, m1_global)`` between an
    active-region atom ``Q1`` and a classical environment host atom ``M1``. The
    link atom sits at ``R_L = R_Q1 + scale * minimum_image(R_M1 - R_Q1)``.

    Args:
        q1_local: Index of the active boundary atom inside ``active_indices``.
        q1_global: Global atom index of the active boundary atom.
        m1_global: Global atom index of the classical boundary host atom.
        scale: Fractional placement weight along ``Q1 -> M1`` in ``(0, 1)``.
        element: Element symbol of the capping link atom. Defaults to ``"H"``.
        atomic_number: Atomic number matching ``element``. Defaults to ``1``.
    """

    q1_local: int
    q1_global: int
    m1_global: int
    scale: float
    element: str = "H"
    atomic_number: int = 1

    def __post_init__(self) -> None:
        """Validate indices, placement scale, and element metadata."""

        q1_local = _require_nonbool_int(self.q1_local, label="q1_local")
        q1_global = _require_nonbool_int(self.q1_global, label="q1_global")
        m1_global = _require_nonbool_int(self.m1_global, label="m1_global")
        if q1_local < 0 or q1_global < 0 or m1_global < 0:
            raise ValueError("link atom indices must be non-negative")
        if q1_global == m1_global:
            raise ValueError("q1_global and m1_global must be distinct atom indices")
        scale = _require_positive_float(self.scale, label="scale")
        if scale >= 1.0:
            msg = f"link atom scale must lie strictly in (0, 1), got {scale:g}"
            raise ValueError(msg)
        element = _normalize_element_symbol(self.element)
        expected_z = _ALL_SYMBOL_TO_Z[element]
        atomic_number = _require_nonbool_int(self.atomic_number, label="atomic_number")
        if atomic_number != expected_z:
            msg = (
                f"atomic_number {atomic_number} does not match element {element!r} "
                f"(expected {expected_z})"
            )
            raise ValueError(msg)
        object.__setattr__(self, "q1_local", q1_local)
        object.__setattr__(self, "q1_global", q1_global)
        object.__setattr__(self, "m1_global", m1_global)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "element", element)
        object.__setattr__(self, "atomic_number", atomic_number)


def _validate_active_and_links(
    active_indices: Sequence[int] | np.ndarray | mx.array,
    link_specs: Sequence[LinkAtomSpec],
    n_atoms: int,
) -> tuple[np.ndarray, tuple[LinkAtomSpec, ...]]:
    """Validate active indices and link specifications against system size."""

    atom_count = _require_nonbool_int(n_atoms, label="n_atoms")
    if atom_count <= 0:
        raise ValueError("n_atoms must be positive")
    active = np.asarray(active_indices)
    if (
        active.ndim != 1
        or active.size == 0
        or not np.issubdtype(active.dtype, np.integer)
        or np.any((active < 0) | (active >= atom_count))
        or np.unique(active).size != active.size
    ):
        raise ValueError("active_indices must be nonempty, unique, in-range integer atom indices")
    active_i64 = active.astype(np.int64)
    active_set = set(active_i64.tolist())
    specs = tuple(link_specs)
    seen_cut_bonds: set[tuple[int, int]] = set()
    for spec in specs:
        if not isinstance(spec, LinkAtomSpec):
            msg = f"link_specs entries must be LinkAtomSpec instances, got {type(spec).__name__}"
            raise TypeError(msg)
        if spec.q1_local >= active_i64.size:
            msg = (
                f"link spec q1_local={spec.q1_local} is out of range for "
                f"{active_i64.size} active atoms"
            )
            raise ValueError(msg)
        if int(active_i64[spec.q1_local]) != spec.q1_global:
            msg = (
                f"link spec q1_global={spec.q1_global} does not match "
                f"active_indices[{spec.q1_local}]={int(active_i64[spec.q1_local])}"
            )
            raise ValueError(msg)
        if spec.m1_global >= atom_count:
            msg = f"link spec m1_global={spec.m1_global} is outside [0, {atom_count})"
            raise ValueError(msg)
        if spec.m1_global in active_set:
            msg = f"link spec m1_global={spec.m1_global} must lie outside active_indices"
            raise ValueError(msg)
        cut_key = (spec.q1_global, spec.m1_global)
        if cut_key in seen_cut_bonds:
            msg = f"duplicate link spec for cut bond ({spec.q1_global}, {spec.m1_global})"
            raise ValueError(msg)
        seen_cut_bonds.add(cut_key)
    return active_i64, specs


def _spanning_forest_arrays(
    active: np.ndarray,
    active_bonds: Sequence[Sequence[int]] | np.ndarray | None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Build spanning-forest unwrapping arrays for one or more active fragments.

    Atoms within each covalently connected fragment unwrap along internal bonds.
    Additional fragments align their root to ``active[0]`` by minimum image.
    """

    n_active = int(active.size)
    if n_active <= 1:
        empty_idx = as_mx_array(np.empty((0,), dtype=np.int32), dtype=mx.int32)
        empty_paths = as_mx_array(np.zeros((n_active, 0), dtype=np.float32), dtype=mx.float32)
        return empty_idx, empty_idx, empty_paths

    if active_bonds is None or np.asarray(active_bonds).size == 0:
        tree = [(0, idx) for idx in range(1, n_active)]
    else:
        neighbors = _bond_neighbors(active, active_bonds)
        tree = []
        seen: set[int] = set()
        for start in range(n_active):
            if start in seen:
                continue
            seen.add(start)
            if start != 0:
                tree.append((0, start))
            queue = deque([start])
            while queue:
                parent = queue.popleft()
                for child in neighbors[parent]:
                    if child not in seen:
                        seen.add(child)
                        tree.append((parent, child))
                        queue.append(child)

    paths = np.zeros((n_active, len(tree)), dtype=np.float32)
    for edge, (parent, child) in enumerate(tree):
        paths[child] = paths[parent]
        paths[child, edge] = 1.0
    pairs = np.asarray(tree, dtype=np.int32).reshape((-1, 2))
    return (
        as_mx_array(pairs[:, 0], dtype=mx.int32),
        as_mx_array(pairs[:, 1], dtype=mx.int32),
        as_mx_array(paths, dtype=mx.float32),
    )


def _minimum_image_preserve_dtype(displacement: mx.array, cell: Cell) -> mx.array:
    """Return the shortest periodic images of displacements in their own precision."""

    if displacement.size == 0:
        return displacement
    if displacement.dtype != mx.float64:
        return cell.minimum_image(displacement)
    if cell.is_orthorhombic:
        lengths = mx.diag(cell.matrix).astype(mx.float64)
        image = mx.stop_gradient(mx.round(displacement / lengths))
        return displacement - lengths * image
    # Vectors of the same lattice in which the 27 nearest cells always hold the shortest image.
    # The search gives the same image for every description of the cell.
    basis, inverse = prepare_cell(np.asarray(cell.matrix, dtype=np.float64))
    matrix = mx.array(basis, dtype=mx.float64)
    fractional = mx.matmul(displacement, mx.array(inverse, dtype=mx.float64))
    base_offset = mx.stop_gradient(mx.round(fractional))
    detached_base = mx.stop_gradient(displacement) - mx.matmul(base_offset, matrix)
    offsets = mx.array(_TRICLINIC_OFFSETS_F64, dtype=mx.float64)
    shifts = mx.matmul(offsets, matrix)
    candidates = detached_base[..., None, :] + shifts
    best_index = mx.argmin(mx.sum(candidates * candidates, axis=-1), axis=-1)
    chosen_offset = mx.stop_gradient(offsets[best_index])
    return displacement + mx.matmul(chosen_offset - base_offset, matrix)


def _unwrap_active_with_tree(
    local: mx.array,
    cell: Cell | None,
    parents: mx.array,
    children: mx.array,
    paths: mx.array,
) -> mx.array:
    """Unwrap active coordinates with constant integer lattice shifts."""

    if cell is None:
        return local
    dtype = local.dtype
    if cell.is_orthorhombic:
        lengths = mx.diag(cell.matrix).astype(dtype)
        base_shift = mx.floor(local[0] / lengths)
        if local.shape[0] > 1:
            steps = local[children] - local[parents]
            edge_shifts = mx.round(steps / lengths)
            shifts = base_shift + mx.round(mx.matmul(paths.astype(dtype), edge_shifts))
        else:
            shifts = base_shift[None, :]
        if dtype == mx.float32:
            coarse = mx.round(lengths * 64.0) / 64.0
            unwrapped = local - mx.stop_gradient(shifts * coarse)
            return unwrapped - mx.stop_gradient(shifts * (lengths - coarse))
        return local - mx.stop_gradient(shifts * lengths)

    if dtype != mx.float64:
        matrix = cell.matrix.astype(dtype)
        inv_matrix = cell._inv_matrix.astype(dtype)
    else:
        matrix_np = np.asarray(cell.matrix, dtype=np.float64)
        matrix = mx.array(matrix_np, dtype=dtype)
        inv_matrix = mx.array(np.linalg.inv(matrix_np), dtype=dtype)
    base_n = mx.floor(_matmul_3x3(local[0:1], inv_matrix))
    if local.shape[0] > 1:
        steps = local[children] - local[parents]
        min_steps = _minimum_image_preserve_dtype(steps, cell)
        edge_n = mx.round(_matmul_3x3(steps - min_steps, inv_matrix))
        atom_n = base_n + mx.round(mx.matmul(paths.astype(dtype), edge_n))
    else:
        atom_n = base_n
    return local - mx.stop_gradient(_matmul_3x3(atom_n, matrix))


def project_link_atoms(
    positions: mx.array,
    active_indices: Sequence[int] | np.ndarray | mx.array,
    link_specs: Sequence[LinkAtomSpec],
    cell: Cell | None = None,
    *,
    active_bonds: Sequence[Sequence[int]] | np.ndarray | None = None,
) -> mx.array:
    """Build differentiable active-plus-link coordinates from full-system positions.

    Under periodic boundary conditions, active atoms are first unwrapped relative
    to ``active_indices[0]`` along ``active_bonds`` (or by minimum image when
    ``active_bonds`` is omitted), so periodic wall crossings never tear the
    active region apart. Each link atom is then placed at
    ``R_q1_unwrapped + g * minimum_image(R_m1 - R_q1, cell)``. Away from exact image
    ties the bond vectors are independent of the lattice basis. The whole cluster can
    move by a lattice translation.

    Args:
        positions: Full-system Cartesian coordinates of shape ``(N, 3)``.
        active_indices: Global atom indices of the active region in local order.
        link_specs: Sequence of link-atom specifications for cut boundary bonds.
        cell: Optional periodic simulation cell. Defaults to ``None``.
        active_bonds: Optional global index pairs for covalent bonds internal to
            the active region used for spanning-forest unwrapping.

    Returns:
        Coordinate array of shape ``(n_active + n_links, 3)`` preserving the
        floating-point dtype of ``positions``.

    Raises:
        ValueError: If ``positions``, ``active_indices``, or ``link_specs`` are
            inconsistent, or if the cell vectors are too skewed to find the
            shortest image.
        TypeError: If any entry of ``link_specs`` is not a `LinkAtomSpec`.
    """

    pos = _as_float_mx(positions)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] == 0:
        msg = f"positions must have shape (n_atoms, 3), got {tuple(pos.shape)}"
        raise ValueError(msg)
    active, specs = _validate_active_and_links(active_indices, link_specs, int(pos.shape[0]))
    active_mx = as_mx_array(active.astype(np.int32), dtype=mx.int32)
    local = pos[active_mx]
    if cell is not None:
        parents, children, paths = _spanning_forest_arrays(active, active_bonds)
        unwrapped = _unwrap_active_with_tree(local, cell, parents, children, paths)
    else:
        unwrapped = local
    if not specs:
        return unwrapped
    q1_local = as_mx_array([spec.q1_local for spec in specs], dtype=mx.int32)
    q1_global = as_mx_array([spec.q1_global for spec in specs], dtype=mx.int32)
    m1_global = as_mx_array([spec.m1_global for spec in specs], dtype=mx.int32)
    scales = mx.array([spec.scale for spec in specs], dtype=pos.dtype)[:, None]
    raw_delta = pos[m1_global] - pos[q1_global]
    bond_vectors = raw_delta if cell is None else _minimum_image_preserve_dtype(raw_delta, cell)
    link_positions = unwrapped[q1_local] + scales * bond_vectors
    return mx.concatenate([unwrapped, link_positions], axis=0)


def project_link_forces(
    qm_forces: mx.array,
    active_indices: Sequence[int] | np.ndarray | mx.array,
    link_specs: Sequence[LinkAtomSpec],
    n_atoms: int,
) -> mx.array:
    """Project active-plus-link forces onto the full system by the chain rule.

    Each active atom receives its direct force ``F_qm[a]``, while each link-atom
    force ``F_qm[n_active + l]`` splits as ``(1 - g) * F_L`` onto ``q1_global``
    and ``g * F_L`` onto ``m1_global``. The total force sum is conserved
    identically.

    Args:
        qm_forces: Forces on the active-plus-link cluster of shape
            ``(n_active + n_links, 3)``.
        active_indices: Global atom indices of the active region in local order.
        link_specs: Sequence of link-atom specifications matching the trailing
            rows of ``qm_forces``.
        n_atoms: Total atom count of the full system.

    Returns:
        Full-system forces of shape ``(n_atoms, 3)`` preserving the dtype of
        ``qm_forces``.

    Raises:
        ValueError: If ``qm_forces``, ``active_indices``, ``link_specs``, or
            ``n_atoms`` are invalid or inconsistent.
        TypeError: If any entry of ``link_specs`` is not a `LinkAtomSpec`.
    """

    forces_qm = _as_float_mx(qm_forces)
    active, specs = _validate_active_and_links(active_indices, link_specs, n_atoms)
    n_active = int(active.size)
    expected_rows = n_active + len(specs)
    if forces_qm.shape != (expected_rows, 3):
        msg = f"qm_forces must have shape ({expected_rows}, 3), got {tuple(forces_qm.shape)}"
        raise ValueError(msg)
    active_mx = as_mx_array(active.astype(np.int32), dtype=mx.int32)
    dtype = forces_qm.dtype
    global_forces = mx.zeros((int(n_atoms), 3), dtype=dtype)
    global_forces = global_forces.at[active_mx].add(forces_qm[:n_active])
    if specs:
        link_forces = forces_qm[n_active:]
        q1_global = as_mx_array([spec.q1_global for spec in specs], dtype=mx.int32)
        m1_global = as_mx_array([spec.m1_global for spec in specs], dtype=mx.int32)
        scales = mx.array([spec.scale for spec in specs], dtype=dtype)[:, None]
        one = mx.array(1.0, dtype=dtype)
        global_forces = global_forces.at[q1_global].add((one - scales) * link_forces)
        global_forces = global_forces.at[m1_global].add(scales * link_forces)
    return global_forces


def _units_from_metadata_mapping(raw_units: Mapping[str, Any] | None) -> MDUnitSystem | None:
    """Resolve physical MD units from a prepared metadata mapping.

    Returns ``None`` if the mapping does not name a length. The term then reads angstrom
    as without ``units``, and the unit check does not take that default for a fact.
    """

    if not raw_units:
        return None
    for key, value in raw_units.items():
        if "reduced" in str(value).lower():
            msg = f"covalent ML/MM requires physical units, got {key}={value!r}"
            raise ValueError(msg)
    has_full_schema = (
        ("coordinates" in raw_units or "length" in raw_units)
        and all(k in raw_units for k in ("mass", "charge", "energy", "time", "temperature"))
    )
    if has_full_schema:
        return MDUnitSystem.from_metadata(raw_units)
    named_length = raw_units.get("coordinates") or raw_units.get("length")
    coordinates = str(named_length or "angstrom")
    energy = str(raw_units.get("energy") or "kilojoule_per_mole")
    raw_coulomb = raw_units.get("coulomb_constant")
    units = MDUnitSystem(
        coordinates=coordinates,
        energy=energy,
        coulomb_constant=None if raw_coulomb is None else float(raw_coulomb),
    )
    units.validate()
    return units if named_length else None


def _parse_covalent_record(
    protocol_metadata: Mapping[str, Any],
    symbols: np.ndarray,
    atom_count: int,
) -> tuple[np.ndarray, np.ndarray, tuple[LinkAtomSpec, ...], np.ndarray]:
    """Parse and validate a ``covalent_mlmm`` stripping record."""

    record = protocol_metadata.get("covalent_mlmm", {})
    if not isinstance(record, Mapping) or record.get("schema") != COVALENT_STRIP_SCHEMA:
        msg = (
            "system has no covalent ML/MM stripping record. Adding an active-region "
            "term to a complete classical system would double-count internal energy"
        )
        raise ValueError(msg)
    active = np.asarray(record["active_indices"], dtype=np.int64)
    if (
        active.ndim != 1
        or active.size == 0
        or np.any((active < 0) | (active >= atom_count))
        or np.unique(active).size != active.size
    ):
        raise ValueError("recorded covalent_mlmm active_indices are invalid")
    active_bonds = np.asarray(record.get("active_bonds", ()), dtype=np.int64).reshape((-1, 2))
    local_index = {int(atom): idx for idx, atom in enumerate(active.tolist())}
    specs: list[LinkAtomSpec] = []
    for entry in record.get("link_bonds", ()):
        q1_global = _require_nonbool_int(entry["q1"], label="link_bonds.q1")
        if q1_global not in local_index:
            msg = f"link bond q1={q1_global} is not present in recorded active_indices"
            raise ValueError(msg)
        m1_global = _require_nonbool_int(entry["m1"], label="link_bonds.m1")
        scale = _require_positive_float(entry["scale"], label="link_bonds.scale")
        link_element = _normalize_element_symbol(entry.get("link_element", "H"))
        specs.append(
            LinkAtomSpec(
                q1_local=local_index[q1_global],
                q1_global=q1_global,
                m1_global=m1_global,
                scale=scale,
                element=link_element,
                atomic_number=_element_symbol_to_z(link_element),
            )
        )
    active_z = [_element_symbol_to_z(str(sym)) for sym in np.asarray(symbols)[active]]
    link_z = [spec.atomic_number for spec in specs]
    qm_z = np.asarray(active_z + link_z, dtype=np.int32)
    return active, active_bonds, tuple(specs), qm_z


def _require_cluster_elements(
    label: str,
    numbers: object,
    qm_atomic_numbers: np.ndarray | None,
    link_numbers: Sequence[int],
) -> None:
    """Compare the elements of a term with the cluster, or only with its known link atoms."""

    given = np.asarray(numbers)
    if qm_atomic_numbers is not None:
        matches = np.array_equal(given, qm_atomic_numbers)
        expected = f"active plus link cluster {qm_atomic_numbers.tolist()}"
    else:
        matches = np.array_equal(given[given.size - len(link_numbers) :], link_numbers)
        expected = f"link atoms {list(link_numbers)} at the end"
    if not matches:
        msg = (
            f"{label} atomic numbers do not match {expected}, got {given.tolist()}. Build it with "
            "the active atoms in the order of active_indices, then the link atoms"
        )
        raise ValueError(msg)


def _require_isolated_cluster(
    term: object,
    n_qm: int,
    qm_atomic_numbers: np.ndarray | None,
    link_numbers: Sequence[int],
) -> None:
    """Check that a built-in term describes the capped cluster without periodic images."""

    from mlx_atomistic._session.model_contracts import is_periodic_model

    label = type(term).__name__
    if is_periodic_model(term):
        msg = (
            f"{label} has periodic pbc axes or a periodic cell, but the active plus link "
            "cluster is isolated. Use a term without them. To compute the cluster in a vacuum "
            "cell on purpose, pass a callable that evaluates this term"
        )
        raise ValueError(msg)
    subset = getattr(getattr(term, "_graphs", None), "_options", {}).get("active_indices")
    if subset is not None and not np.array_equal(subset, np.arange(n_qm)):
        msg = (
            f"{label} used inside CovalentMLMMForceTerm must act on all {n_qm} active plus "
            "link atoms without subset active_indices"
        )
        raise ValueError(msg)
    numbers = getattr(term, "atomic_numbers", None)
    if numbers is None:
        # A QM/MM term does not know the elements of its MM atoms.
        return
    if len(numbers) != n_qm:
        msg = (
            f"{label} expects {len(numbers)} atoms, but active plus link cluster has {n_qm}. "
            "Build it with the active atoms and the link atoms"
        )
        raise ValueError(msg)
    _require_cluster_elements(label, numbers, qm_atomic_numbers, link_numbers)


def _resolve_active_term_adapter(
    active_term: object,
    *,
    n_qm: int,
    qm_atomic_numbers: np.ndarray | None,
    sys_to_angstrom: float,
    link_numbers: Sequence[int] = (),
) -> tuple[str, float, float]:
    """Inspect ``active_term`` and return ``(mode, auto_energy_scale, auto_length_scale)``."""

    from mlx_atomistic._session.model_contracts import model_units

    if isinstance(active_term, AceFFForceTerm):
        if active_term._n_atoms != n_qm:
            msg = (
                f"AceFFForceTerm expects {active_term._n_atoms} atoms, "
                f"but active plus link cluster has {n_qm}"
            )
            raise ValueError(msg)
        _require_cluster_elements(
            "AceFFForceTerm", np.asarray(active_term._z_mx)[0], qm_atomic_numbers, link_numbers
        )
        term_energy_scale = _require_positive_float(
            active_term.energy_scale,
            label="AceFFForceTerm.energy_scale",
        )
        auto_energy = EV_TO_KJ_MOL_CODATA / term_energy_scale
        return "force_term", auto_energy, sys_to_angstrom

    if isinstance(active_term, MLIPForceTerm):
        if active_term.periodic:
            raise ValueError(
                "MLIPForceTerm used inside CovalentMLMMForceTerm must set periodic=False"
            )
        if active_term._n_atoms != n_qm:
            msg = (
                f"MLIPForceTerm expects {active_term._n_atoms} atoms, "
                f"but active plus link cluster has {n_qm}"
            )
            raise ValueError(msg)
        if active_term._n_active != n_qm:
            msg = (
                f"MLIPForceTerm used inside CovalentMLMMForceTerm must act on all {n_qm} "
                f"active plus link atoms, got subset of {active_term._n_active}"
            )
            raise ValueError(msg)
        _require_cluster_elements(
            "MLIPForceTerm", active_term._numbers, qm_atomic_numbers, link_numbers
        )
        return "force_term", 1.0, 1.0

    units = model_units(active_term)
    if units is not None:
        _require_isolated_cluster(active_term, n_qm, qm_atomic_numbers, link_numbers)
        length_unit, energy_unit = units
        return (
            "force_term",
            _KJ_MOL_PER_ENERGY_UNIT[energy_unit],
            sys_to_angstrom / _ANGSTROM_PER_LENGTH_UNIT[length_unit],
        )

    if callable(getattr(active_term, "energy_forces", None)):
        return "force_term", 1.0, 1.0

    if callable(active_term):
        if qm_atomic_numbers is None:
            raise ValueError("atomic_numbers are required when active_term is a raw callable")
        return "callable", 1.0, 1.0

    msg = (
        "active_term must expose energy_forces(positions, cell=None) or be a callable "
        "(qm_positions, atomic_numbers) -> (energy, forces)"
    )
    raise TypeError(msg)


class CovalentMLMMForceTerm:
    """Evaluate a capped active-region model inside a classical atomistic system.

    This term projects the active atoms and covalent-boundary link atoms into an
    isolated cluster, evaluates ``active_term`` on that cluster, and distributes
    link-atom forces back onto each ``(Q1, M1)`` boundary pair using the exact
    chain rule. It composes with `MLIPForceTerm`, `AceFFForceTerm`,
    `PETForceTerm`, `MACEForceTerm`, `DPA4ForceTerm`, the molecular terms of
    ``mlx_atomistic.qc``, any custom `ForceTerm` accepting
    ``energy_forces(qm_positions, cell=None)``, or a raw callable
    ``(qm_positions, atomic_numbers) -> (energy, forces)``.

    The cluster has no periodic cell. The cell of the system only serves to unwrap
    it, and a built-in model with periodic axes is rejected.

    Pair this term with the classical force terms of a system stripped by
    ``strip_covalent_active_region``. Virials, pressure diagnostics, and NPT
    are unsupported.
    """

    uses_neighbor_list: ClassVar[bool] = False
    supports_compile: ClassVar[bool] = False
    supports_virial: ClassVar[bool] = False
    supports_npt: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"

    def __init__(
        self,
        active_term: object,
        active_indices: Sequence[int] | np.ndarray,
        link_specs: Sequence[LinkAtomSpec],
        *,
        atom_count: int,
        atomic_numbers: Sequence[int] | np.ndarray | None = None,
        active_bonds: Sequence[Sequence[int]] | np.ndarray | None = None,
        units: MDUnitSystem | None = None,
        energy_scale: float | None = None,
        length_scale: float | None = None,
        name: str = "covalent_mlmm",
    ) -> None:
        """Bind an isolated active-plus-link evaluator to a full classical system.

        `from_prepared` and `from_artifact` construct this term directly from
        the ``covalent_mlmm`` metadata written by ``strip_covalent_active_region``.

        Args:
            active_term: Force term exposing ``energy_forces(qm_positions, cell=None)``
                or callable ``(qm_positions, atomic_numbers) -> (energy, forces)``.
            active_indices: Global atom indices of the active region in model order.
            link_specs: Covalent-boundary link-atom specifications.
            atom_count: Total atom count of the full system.
            atomic_numbers: Optional 1D integer atomic numbers for the active plus
                link cluster of length ``len(active_indices) + len(link_specs)``.
                Required when ``active_term`` is a raw callable. A built-in term must
                have the same numbers in the same order. If ``atomic_numbers`` is
                omitted, the number of atoms and the link atoms at the end are checked,
                but not the elements of the active atoms.
            active_bonds: Optional global index pairs of bonds internal to the
                active region used for periodic spanning-forest unwrapping.
            units: Optional physical unit system of the classical simulation.
                Defaults to Angstrom and kJ/mol when omitted. If given,
                `Simulation` and the ASE calculator refuse the term when their
                length unit differs. Without it, or in a subclass, they cannot
                check the term.
            energy_scale: Optional explicit multiplier converting the energy
                returned by ``active_term`` into simulation energy units. When
                omitted, it follows from the energy unit of `AceFFForceTerm`,
                `PETForceTerm`, `MACEForceTerm`, `DPA4ForceTerm` and the molecular terms
                `QCForceTerm`, `KSForceTerm`, `TDAForceTerm`, `CISForceTerm`,
                `D3ForceTerm` and `ElectrostaticQMMMForceTerm`. It is ``1.0`` for
                `MLIPForceTerm`, which uses simulation units, and for every other
                term, whose units are unknown here.
            length_scale: Optional explicit multiplier converting simulation
                coordinates into the length unit expected by ``active_term``.
                When omitted, it follows from ``units`` and the length unit of
                the same terms, and is ``1.0`` otherwise. A subclass counts as
                its base class. Pass both scales if it has other units.
            name: Energy component label for MD diagnostics.

        Raises:
            TypeError: If ``active_term`` or ``link_specs`` have unsupported types.
            ValueError: If indices, atom counts, atomic numbers, units, or
                scaling factors are invalid or inconsistent, or if a built-in
                ``active_term`` is periodic or bound to other atoms.
        """

        active, specs = _validate_active_and_links(active_indices, link_specs, atom_count)
        n_active = int(active.size)
        n_links = len(specs)
        n_qm = n_active + n_links

        qm_z: np.ndarray | None = None
        if atomic_numbers is not None:
            raw_z = np.asarray(atomic_numbers)
            if (
                raw_z.ndim != 1
                or raw_z.size != n_qm
                or not np.issubdtype(raw_z.dtype, np.integer)
                or np.any((raw_z < 1) | (raw_z > 118))
            ):
                msg = (
                    f"atomic_numbers must be a 1D integer sequence of length {n_qm} "
                    "with values in [1, 118]"
                )
                raise ValueError(msg)
            qm_z = raw_z.astype(np.int32)
            expected_link_z = np.asarray([spec.atomic_number for spec in specs], dtype=np.int32)
            if n_links and not np.array_equal(qm_z[n_active:], expected_link_z):
                raise ValueError("trailing atomic_numbers must match link_specs atomic_number")

        if units is not None:
            units.validate()
            sys_to_angstrom = units.coordinate_scale_to_angstrom
        else:
            sys_to_angstrom = 1.0

        eval_mode, auto_energy, auto_length = _resolve_active_term_adapter(
            active_term,
            n_qm=n_qm,
            qm_atomic_numbers=qm_z,
            sys_to_angstrom=sys_to_angstrom,
            link_numbers=[spec.atomic_number for spec in specs],
        )
        eff_energy_scale = (
            auto_energy
            if energy_scale is None
            else _require_positive_float(energy_scale, label="energy_scale")
        )
        eff_length_scale = (
            auto_length
            if length_scale is None
            else _require_positive_float(length_scale, label="length_scale")
        )
        if not isinstance(name, str) or not name.strip():
            msg = f"name must be a nonempty string, got {name!r}"
            raise ValueError(msg)

        parents, children, paths = _spanning_forest_arrays(active, active_bonds)

        self.active_term = active_term
        self.active_indices = tuple(int(idx) for idx in active.tolist())
        self.link_specs = specs
        self.name = name.strip()
        self.energy_scale = eff_energy_scale
        self.length_scale = eff_length_scale
        # Only the unit check reads this. It is not part of the checkpoint identity.
        self._outer_units = units
        self._atom_count = int(atom_count)
        self._n_active = n_active
        self._n_links = n_links
        self._n_qm = n_qm
        self._eval_mode = eval_mode
        self._active_mx = as_mx_array(active.astype(np.int32), dtype=mx.int32)
        self._parents = parents
        self._children = children
        self._paths = paths
        self._q1_local_mx = (
            as_mx_array([spec.q1_local for spec in specs], dtype=mx.int32)
            if specs
            else as_mx_array(np.empty((0,), dtype=np.int32), dtype=mx.int32)
        )
        self._q1_global_mx = (
            as_mx_array([spec.q1_global for spec in specs], dtype=mx.int32)
            if specs
            else as_mx_array(np.empty((0,), dtype=np.int32), dtype=mx.int32)
        )
        self._m1_global_mx = (
            as_mx_array([spec.m1_global for spec in specs], dtype=mx.int32)
            if specs
            else as_mx_array(np.empty((0,), dtype=np.int32), dtype=mx.int32)
        )
        self._scales_np = np.asarray([spec.scale for spec in specs], dtype=np.float64)
        self._scales_f32 = as_mx_array(self._scales_np, dtype=mx.float32)[:, None]
        self._length_scale_f32 = as_mx_array(self.length_scale, dtype=mx.float32)
        self._energy_scale_f32 = as_mx_array(self.energy_scale, dtype=mx.float32)
        self._force_factor_f32 = as_mx_array(
            self.energy_scale * self.length_scale, dtype=mx.float32
        )
        self._one_f32 = as_mx_array(1.0, dtype=mx.float32)
        self._qm_atomic_numbers = qm_z
        self._qm_atomic_numbers_mx = (
            None if qm_z is None else as_mx_array(qm_z, dtype=mx.int32)
        )

    @classmethod
    def from_prepared(
        cls,
        prepared: Any,
        active_term: object,
        *,
        energy_scale: float | None = None,
        length_scale: float | None = None,
        name: str = "covalent_mlmm",
    ) -> CovalentMLMMForceTerm:
        """Build the term from a `PreparedSystem` stripped for covalent ML/MM.

        Args:
            prepared: Prepared system produced by ``strip_covalent_active_region``.
            active_term: Active-plus-link force term or callable evaluator.
            energy_scale: Optional explicit energy scale override.
            length_scale: Optional explicit length scale override.
            name: Energy component label for MD diagnostics.

        Returns:
            Configured `CovalentMLMMForceTerm` matching the recorded active
            indices, internal bonds, link atoms, and units.

        Raises:
            ValueError: If ``prepared`` lacks a valid ``covalent_mlmm`` record
                or disagrees with ``active_term``.
        """

        prepared.validate()
        active, active_bonds, specs, qm_z = _parse_covalent_record(
            prepared.metadata.protocol_metadata,
            np.asarray(prepared.symbols),
            prepared.atom_count,
        )
        units = _units_from_metadata_mapping(prepared.metadata.units)
        return cls(
            active_term,
            active,
            specs,
            atom_count=prepared.atom_count,
            atomic_numbers=qm_z,
            active_bonds=active_bonds,
            units=units,
            energy_scale=energy_scale,
            length_scale=length_scale,
            name=name,
        )

    @classmethod
    def from_artifact(
        cls,
        artifact: PreparedMLXArtifact,
        active_term: object,
        *,
        energy_scale: float | None = None,
        length_scale: float | None = None,
        name: str = "covalent_mlmm",
    ) -> CovalentMLMMForceTerm:
        """Build the term from a saved artifact stripped for covalent ML/MM.

        Args:
            artifact: Loaded prepared artifact created from a system stripped by
                ``strip_covalent_active_region``.
            active_term: Active-plus-link force term or callable evaluator.
            energy_scale: Optional explicit energy scale override.
            length_scale: Optional explicit length scale override.
            name: Energy component label for MD diagnostics.

        Returns:
            Configured `CovalentMLMMForceTerm` matching the artifact metadata.

        Raises:
            ValueError: If ``artifact`` lacks a valid ``covalent_mlmm`` record
                or disagrees with ``active_term``.
        """

        active, active_bonds, specs, qm_z = _parse_covalent_record(
            artifact.metadata.get("protocol_metadata", {}),
            np.asarray(artifact.arrays["symbols"]),
            artifact.atom_count,
        )
        units = (
            artifact.unit_system
            if artifact.unit_system is not None
            else _units_from_metadata_mapping(artifact.metadata.get("units", {}))
        )
        return cls(
            active_term,
            active,
            specs,
            atom_count=artifact.atom_count,
            atomic_numbers=qm_z,
            active_bonds=active_bonds,
            units=units,
            energy_scale=energy_scale,
            length_scale=length_scale,
            name=name,
        )

    def project_positions(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Project full-system coordinates to the active-plus-link cluster.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Optional periodic simulation cell. Defaults to ``None``.

        Returns:
            Unwrapped active-plus-link coordinates of shape
            ``(n_active + n_links, 3)``.
        """

        pos = _as_float_mx(positions)
        if pos.shape != (self._atom_count, 3):
            msg = f"positions must have shape ({self._atom_count}, 3), got {tuple(pos.shape)}"
            raise ValueError(msg)
        local = pos[self._active_mx]
        unwrapped = _unwrap_active_with_tree(
            local, cell, self._parents, self._children, self._paths
        )
        if self._n_links == 0:
            return unwrapped
        scales = (
            self._scales_f32
            if pos.dtype == mx.float32
            else mx.array(self._scales_np, dtype=pos.dtype)[:, None]
        )
        raw_delta = pos[self._m1_global_mx] - pos[self._q1_global_mx]
        bond_vectors = (
            raw_delta if cell is None else _minimum_image_preserve_dtype(raw_delta, cell)
        )
        link_positions = unwrapped[self._q1_local_mx] + scales * bond_vectors
        return mx.concatenate([unwrapped, link_positions], axis=0)

    def _scaled_cluster_positions(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> mx.array:
        qm_positions = self.project_positions(positions, cell=cell)
        if self.length_scale == 1.0:
            return qm_positions
        scale = (
            self._length_scale_f32
            if qm_positions.dtype == mx.float32
            else mx.array(self.length_scale, dtype=qm_positions.dtype)
        )
        return qm_positions * scale

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the scalar active-region energy in simulation energy units.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Optional periodic simulation cell. Defaults to ``None``.

        Returns:
            Scalar MLX energy array.
        """

        if self._eval_mode == "force_term":
            energy_fn = getattr(self.active_term, "potential_energy", None)
            if callable(energy_fn):
                eval_positions = self._scaled_cluster_positions(positions, cell)
                raw_energy = _as_float_mx(energy_fn(eval_positions, cell=None))
                if raw_energy.ndim != 0:
                    msg = f"active_term energy must be scalar, got shape {tuple(raw_energy.shape)}"
                    raise ValueError(msg)
                if self.energy_scale == 1.0:
                    return raw_energy
                escale = (
                    self._energy_scale_f32
                    if raw_energy.dtype == mx.float32
                    else mx.array(self.energy_scale, dtype=raw_energy.dtype)
                )
                return raw_energy * escale
        energy, _ = self.energy_forces(positions, cell=cell)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the active-region energy and chain-rule projected forces.

        Args:
            positions: Full-system coordinates of shape ``(N, 3)``.
            cell: Optional periodic simulation cell. Defaults to ``None``.
            pairs: Accepted for interface uniformity and ignored.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and ``(N, 3)`` forces.
            Atoms outside the active region and boundary ``M1`` hosts receive
            identically zero force.
        """

        del pairs
        eval_positions = self._scaled_cluster_positions(positions, cell)
        if self._eval_mode == "force_term":
            raw_energy, raw_forces = self.active_term.energy_forces(eval_positions, cell=None)
        else:
            raw_energy, raw_forces = self.active_term(eval_positions, self._qm_atomic_numbers_mx)

        energy_mx = _as_float_mx(raw_energy)
        forces_mx = _as_float_mx(raw_forces)
        if energy_mx.ndim != 0:
            msg = f"active_term energy must be scalar, got shape {tuple(energy_mx.shape)}"
            raise ValueError(msg)
        if forces_mx.shape != (self._n_qm, 3):
            msg = (
                f"active_term forces must have shape ({self._n_qm}, 3), "
                f"got {tuple(forces_mx.shape)}"
            )
            raise ValueError(msg)

        if self.energy_scale != 1.0:
            escale = (
                self._energy_scale_f32
                if energy_mx.dtype == mx.float32
                else mx.array(self.energy_scale, dtype=energy_mx.dtype)
            )
            energy_mx = energy_mx * escale
        force_factor = self.energy_scale * self.length_scale
        if force_factor != 1.0:
            fscale = (
                self._force_factor_f32
                if forces_mx.dtype == mx.float32
                else mx.array(force_factor, dtype=forces_mx.dtype)
            )
            forces_mx = forces_mx * fscale

        dtype = forces_mx.dtype
        global_forces = mx.zeros((self._atom_count, 3), dtype=dtype)
        global_forces = global_forces.at[self._active_mx].add(forces_mx[: self._n_active])
        if self._n_links > 0:
            link_forces = forces_mx[self._n_active :]
            scales = (
                self._scales_f32
                if dtype == mx.float32
                else mx.array(self._scales_np, dtype=dtype)[:, None]
            )
            one = self._one_f32 if dtype == mx.float32 else mx.array(1.0, dtype=dtype)
            global_forces = global_forces.at[self._q1_global_mx].add((one - scales) * link_forces)
            global_forces = global_forces.at[self._m1_global_mx].add(scales * link_forces)
        return energy_mx, global_forces


__all__ = [
    "COVALENT_STRIP_SCHEMA",
    "DEFAULT_LINK_SCALE_FACTORS",
    "EMBEDDING_ARMS",
    "PET_ELEMENT_SYMBOLS",
    "STRIP_SCHEMA",
    "AceFFRespSoluteForceTerm",
    "AceFFSoluteForceTerm",
    "CovalentMLMMForceTerm",
    "LinkAtomSpec",
    "SoluteGeometryError",
    "conformer_averaged_charges",
    "project_link_atoms",
    "project_link_forces",
    "require_solute_within_cutoff",
]
