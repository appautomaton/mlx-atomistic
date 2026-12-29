"""Umbrella restraint potentials and window execution helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal, Protocol, runtime_checkable

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import (
    _signed_dihedral_angle_iupac,
    dihedral_forces_from_d_energy_d_theta,
    dihedral_geometry,
    wrap_iupac_angle_mx,
)
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, _matmul_3x3, as_mx_array
from mlx_atomistic.enhanced_sampling._umbrella_helpers import (
    _analytic_distance_bias_eval,
    _apply_unwrapped_molecular_virial,
    _evaluate_cv_trajectory,
    _intramolecular_zero_virial_for_cv,
    _signed_excess_mx,
    _validate_vector,
    _wrap_periodic_np,
)
from mlx_atomistic.enhanced_sampling.cv import (
    CollectiveVariable,
    COMDistanceCV,
    DihedralCV,
    DistanceCombinationCV,
    DistanceCV,
    _contains_bool,
    _validate_positions_single,
    wrap_periodic_angle,
)
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms
from mlx_atomistic.forcefields import NonbondedPotential, _explicit_intramolecular_zero_virial
from mlx_atomistic.md import (
    NVTResult,
    RuntimeReporter,
    SimulationConfig,
    Thermostat,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import diagonal_strain_virial, normalize_molecule_ids

BiasForm = Literal["cosine", "harmonic"]


@runtime_checkable
class UmbrellaBias(Protocol):
    """Protocol for umbrella restraint potentials acting on a collective variable."""

    @property
    def cv(self) -> CollectiveVariable:
        """Collective variable restrained by this umbrella bias."""

    def bias_energy_from_cv(self, cv_values: np.ndarray) -> np.ndarray:
        """Evaluate restraint energies in FP64 directly from sampled CV values.

        Args:
            cv_values: Sampled CV coordinates matching ``self.cv.dim``.

        Returns:
            FP64 NumPy array of restraint energies.
        """

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return restraint energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """


@dataclass(frozen=True)
class PeriodicTorsionBiasPotential:
    """Analytical umbrella bias on a periodic ``DihedralCV``.

    Supports two forms in the physical IUPAC/OpenMM signed angle ``theta``:

    - ``"cosine"`` (default): ``sum_a k_a * (1 - cos(theta_a - theta0_a))``.
      Smooth everywhere on ``S^1`` with no cusp at ``theta0 +- pi``.
    - ``"harmonic"``: ``sum_a 0.5 * k_a * wrap(theta_a - theta0_a)^2``.
      Useful for stiff-window parity with wrapped harmonic restraints.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True

    cv: DihedralCV
    centers: object
    force_constants: object
    form: BiasForm = "cosine"
    name: str = "torsion_umbrella"
    supports_virial: bool = True
    analytic_virial_supported: bool = True
    _centers_np: np.ndarray = field(init=False, repr=False, compare=False)
    _force_constants_np: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.cv, DihedralCV):
            msg = "cv must be a DihedralCV instance"
            raise TypeError(msg)
        if self.form not in {"cosine", "harmonic"}:
            msg = f"unsupported bias form {self.form!r}, expected 'cosine' or 'harmonic'"
            raise ValueError(msg)
        dim = self.cv.dim
        centers_np = _validate_vector(self.centers, count=dim, name="centers", non_negative=False)
        centers_np = np.asarray(wrap_periodic_angle(centers_np), dtype=np.float64)
        k_np = _validate_vector(
            self.force_constants,
            count=dim,
            name="force_constants",
            non_negative=True,
        )
        object.__setattr__(self, "_centers_np", centers_np)
        object.__setattr__(self, "_force_constants_np", k_np)
        object.__setattr__(self, "centers", as_mx_array(centers_np.astype(np.float32)))
        object.__setattr__(self, "force_constants", as_mx_array(k_np.astype(np.float32)))

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the scalar umbrella restraint energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Scalar restraint energy in the active energy unit.
        """

        theta = self.cv.evaluate(positions, cell=cell)
        if self.form == "cosine":
            return mx.sum(self.force_constants * (1.0 - mx.cos(theta - self.centers)))
        delta = wrap_iupac_angle_mx(theta - self.centers)
        return mx.sum(0.5 * self.force_constants * delta * delta)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return umbrella restraint energy and analytic per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """

        del pairs
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[0]) <= self.cv._max_atom_index:
            msg = (
                f"positions contain {int(coords.shape[0])} atoms, "
                f"but atom index {self.cv._max_atom_index} was requested"
            )
            raise ValueError(msg)
        _, delta_ab, delta_bc, delta_cd, cross_ab_bc, cross_bc_cd = dihedral_geometry(
            coords,
            self.cv.atoms,
            cell,
        )
        theta = _signed_dihedral_angle_iupac(delta_ab, delta_bc, cross_ab_bc, cross_bc_cd)
        if self.form == "cosine":
            delta = theta - self.centers
            energy = mx.sum(self.force_constants * (1.0 - mx.cos(delta)))
            d_energy_d_theta = self.force_constants * mx.sin(delta)
        else:
            delta = wrap_iupac_angle_mx(theta - self.centers)
            energy = mx.sum(0.5 * self.force_constants * delta * delta)
            d_energy_d_theta = self.force_constants * delta

        forces = dihedral_forces_from_d_energy_d_theta(
            coords,
            self.cv.atoms,
            delta_ab,
            delta_bc,
            delta_cd,
            d_energy_d_theta,
            cross_ab_bc=cross_ab_bc,
            cross_bc_cd=cross_bc_cd,
        )
        return energy, forces

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None,
        masses: mx.array | None,
        molecule_ids: object | None,
    ) -> mx.array:
        """Return the analytic diagonal cell-strain virial tensor.

        Intramolecular torsion restraints contribute zero molecular virial.
        Intermolecular restraints fall back to ``diagonal_strain_virial``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Periodic cell.
            pairs: Ignored. Accepted for interface uniformity.
            masses: Optional particle masses for molecular center scaling.
            molecule_ids: Optional per-atom molecule identifiers.

        Returns:
            Diagonal ``(3, 3)`` virial tensor.
        """

        del pairs
        coords = as_mx_array(positions)
        zero = _explicit_intramolecular_zero_virial(
            self.cv.atoms,
            coords,
            molecule_ids,
        )
        if zero is not None:
            return zero
        return diagonal_strain_virial(
            coords,
            cell,
            self.potential_energy,
            masses=masses,
            molecule_ids=molecule_ids,
        )

    def bias_energy_from_cv(self, cv_values: np.ndarray) -> np.ndarray:
        """Evaluate the restraint energy in FP64 directly from CV values.

        Args:
            cv_values: Torsion angles in radians with trailing axis length
                equal to ``self.cv.dim``.

        Returns:
            FP64 NumPy array of restraint energies with the trailing CV axis
            reduced away.

        Raises:
            ValueError: If ``cv_values`` has mismatched trailing shape or
                non-finite entries.
        """

        values = np.asarray(cv_values, dtype=np.float64)
        if values.ndim == 0 or values.shape[-1] != self.cv.dim:
            msg = f"cv_values must have trailing dimension {self.cv.dim}, got {values.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(values)):
            msg = "cv_values must be finite"
            raise ValueError(msg)
        if self.form == "cosine":
            energy = np.sum(
                self._force_constants_np * (1.0 - np.cos(values - self._centers_np)),
                axis=-1,
            )
        else:
            delta = wrap_periodic_angle(values - self._centers_np)
            energy = np.sum(0.5 * self._force_constants_np * delta * delta, axis=-1)
        return np.asarray(energy, dtype=np.float64)


def _nonbonded_pair_override(term: NonbondedPotential, i: int, j: int) -> str | None:
    """Check one normalized pair against the force term's existing rules."""

    if (i, j) in term._exception_pair_set:
        return "has an explicit nonbonded exception"
    topology = term.topology
    if topology is not None:
        if (i, j) in topology.exclusion_set:
            return (
                "is excluded by the topology (bond, exclusion or exception). "
                "Restore the original topology and remove any added umbrella bond, "
                "even at zero strength"
            )
        if (i, j) in topology.one_four_set and (
            term.lj_one_four_scale != 1.0 or term.coulomb_one_four_scale != 1.0
        ):
            return "has 1-4 scaling"
    if term.has_nbfix:
        # Inspect only listed overrides. The runtime uses compact type IDs.
        def listed(rows: mx.array, a: int, b: int) -> bool:
            return any((x == a and y == b) or (x == b and y == a) for x, y in np.asarray(rows))

        if listed(term.nbfix_pairs, i, j):
            return "has an atom-pair NBFIX override"
        if term.nbfix_type_pairs.size:
            types = np.asarray(term._nbfix_atom_type_ids)
            if listed(term._nbfix_type_pair_ids, types[i], types[j]):
                return "has an atom-type NBFIX override"
    return None


@dataclass(frozen=True)
class HarmonicCVBiasPotential:
    """Harmonic or flat-bottom harmonic restraint on any ``CollectiveVariable``.

    Evaluates the restraint energy
    ``U(x) = 0.5 * sum_d k_d * max(0, |Delta s_d| - r0_d)^2``
    where ``Delta s_d`` is wrapped onto ``[-P/2, P/2)`` when ``cv.periodic`` is
    ``True`` and equals ``s_d - center_d`` otherwise.

    Args:
        cv: Differentiable collective variable implementing ``CollectiveVariable``.
        center: Restraint center scalar or 1D sequence of length ``cv.dim``.
        spring_constant: Non-negative force constant scalar or 1D sequence of
            length ``cv.dim``.
        flat_bottom_radius: Non-negative flat-bottom half-width scalar or 1D
            sequence of length ``cv.dim``. Defaults to ``0.0``.
        name: Force-term label used in diagnostics. Defaults to
            ``"harmonic_cv_bias"``.
        supports_virial: Whether this term advertises virial support.
            Defaults to ``True``.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True

    cv: CollectiveVariable
    center: object = field(kw_only=True)
    spring_constant: object = field(kw_only=True)
    flat_bottom_radius: object = field(default=0.0, kw_only=True)
    name: str = field(default="harmonic_cv_bias", kw_only=True)
    supports_virial: bool = field(default=True, kw_only=True)
    analytic_virial_supported: bool = field(init=False, repr=False, compare=False)
    _center_np: np.ndarray = field(init=False, repr=False, compare=False)
    _spring_constant_np: np.ndarray = field(init=False, repr=False, compare=False)
    _flat_bottom_radius_np: np.ndarray = field(init=False, repr=False, compare=False)
    _period: float | None = field(init=False, repr=False, compare=False)

    @classmethod
    def for_nonbonded_distance(
        cls,
        pair: tuple[int, int],
        *,
        nonbonded: NonbondedPotential,
        center: float,
        spring_constant: float,
    ) -> HarmonicCVBiasPotential:
        """Build a distance bias for a pair expected to use ordinary LJ and Coulomb rules.

        Checks the supplied force term once, including at zero spring strength.
        Both ``lambda_lj`` and ``lambda_electrostatics`` must equal one.
        For intentional bonded or modified pairs, construct the bias directly
        with `DistanceCV`. Neither route changes the topology.

        Args:
            pair: Two distinct, zero-based indices in the force term's runtime
                order. For prepared systems, use real atoms from ``bundle.system``.
                The builder moves virtual sites after real atoms.
            nonbonded: The combined nonbonded term used in the calculation.
            center: Target distance in the model's length unit.
            spring_constant: Nonnegative energy per squared length.

        Returns:
            A separate harmonic force term using minimum-image distances when
            a periodic cell is supplied.

        Raises:
            TypeError: If ``nonbonded`` is not a `NonbondedPotential`.
            ValueError: If the pair or bias parameters are invalid, or the pair
                is excluded, scaled or overridden.
        """

        if not isinstance(nonbonded, NonbondedPotential):
            raise TypeError("nonbonded must be the NonbondedPotential used in the calculation")
        indices = np.asarray(pair)
        if indices.shape != (2,) or _contains_bool(pair) or not np.issubdtype(
            indices.dtype, np.integer
        ):
            raise ValueError("pair must contain two integer atom indices")
        i, j = sorted(map(int, indices))
        n_atoms = int(nonbonded.charges.shape[0])
        if not 0 <= i < j < n_atoms:
            raise ValueError(f"pair {(i, j)} must contain distinct atom indices in [0, {n_atoms})")
        if nonbonded.has_soft_core:
            raise ValueError(
                f"Ordinary nonbonded pair {(i, j)} requires both lambdas to equal 1. "
                f"Got lambda_lj={nonbonded.lambda_lj} and "
                f"lambda_electrostatics={nonbonded.lambda_electrostatics}. "
                "For intentional scaling, use HarmonicCVBiasPotential(DistanceCV(pair), ...)."
            )
        reason = _nonbonded_pair_override(nonbonded, i, j)
        if reason is not None:
            raise ValueError(
                f"Expected an ordinary nonbonded pair, but {(i, j)} {reason}. "
                "For an intentional restraint on a bonded or modified pair, "
                "use HarmonicCVBiasPotential(DistanceCV(pair), ...)."
            )
        return cls(DistanceCV(indices), center=center, spring_constant=spring_constant)

    def __post_init__(self) -> None:
        if not isinstance(self.cv, CollectiveVariable):
            msg = "cv must implement CollectiveVariable"
            raise TypeError(msg)
        dim = int(self.cv.dim)
        if dim < 1:
            msg = f"cv.dim must be at least 1, got {dim}"
            raise ValueError(msg)
        if not isinstance(self.supports_virial, (bool, np.bool_)):
            msg = "supports_virial must be a boolean"
            raise ValueError(msg)
        period: float | None
        if bool(self.cv.periodic):
            raw_period = self.cv.period
            if (
                raw_period is None
                or isinstance(raw_period, (bool, np.bool_))
                or not isinstance(raw_period, (int, float, np.integer, np.floating))
            ):
                msg = "periodic cv must declare a positive finite period"
                raise ValueError(msg)
            period = float(raw_period)
            if not np.isfinite(period) or period <= 0.0:
                msg = "periodic cv must declare a positive finite period"
                raise ValueError(msg)
        else:
            period = None

        center_np = _validate_vector(self.center, count=dim, name="center", non_negative=False)
        if period is not None:
            center_np = _wrap_periodic_np(center_np, period)
        k_np = _validate_vector(
            self.spring_constant,
            count=dim,
            name="spring_constant",
            non_negative=True,
        )
        r0_np = _validate_vector(
            self.flat_bottom_radius,
            count=dim,
            name="flat_bottom_radius",
            non_negative=True,
        )
        center_ro = np.array(center_np, dtype=np.float64, copy=True)
        k_ro = np.array(k_np, dtype=np.float64, copy=True)
        r0_ro = np.array(r0_np, dtype=np.float64, copy=True)
        center_ro.flags.writeable = False
        k_ro.flags.writeable = False
        r0_ro.flags.writeable = False
        supports_virial_bool = bool(self.supports_virial)
        object.__setattr__(self, "supports_virial", supports_virial_bool)
        object.__setattr__(self, "analytic_virial_supported", supports_virial_bool)
        object.__setattr__(self, "_period", period)
        object.__setattr__(self, "_center_np", center_ro)
        object.__setattr__(self, "_spring_constant_np", k_ro)
        object.__setattr__(self, "_flat_bottom_radius_np", r0_ro)
        object.__setattr__(self, "center", as_mx_array(center_np.astype(np.float32)))
        object.__setattr__(self, "spring_constant", as_mx_array(k_np.astype(np.float32)))
        object.__setattr__(self, "flat_bottom_radius", as_mx_array(r0_np.astype(np.float32)))

    def _signed_excess_mx(self, cv_val: mx.array) -> mx.array:
        return _signed_excess_mx(
            cv_val,
            center=self.center,
            flat_bottom_radius=self.flat_bottom_radius,
            period=self._period,
        )

    def potential_energy(self, positions: mx.array, cell: Cell | None = None) -> mx.array:
        """Return the scalar harmonic or flat-bottom restraint energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.

        Returns:
            Scalar restraint energy in the active energy unit.
        """

        cv_val = self.cv.evaluate(positions, cell=cell)
        signed_excess = self._signed_excess_mx(cv_val)
        return 0.5 * mx.sum(self.spring_constant * signed_excess * signed_excess)

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return restraint energy and analytic per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """

        del pairs
        if isinstance(self.cv, (DistanceCV, DistanceCombinationCV, COMDistanceCV)):
            coords = _validate_positions_single(
                positions,
                max_atom_index=self.cv._max_atom_index,
            )
            energy, forces, _ = _analytic_distance_bias_eval(
                self.cv,
                coords,
                cell,
                center=self.center,
                spring_constant=self.spring_constant,
                flat_bottom_radius=self.flat_bottom_radius,
                period=self._period,
            )
            return energy, forces
        coords = as_mx_array(positions)
        energy, grad = mx.value_and_grad(lambda pos: self.potential_energy(pos, cell=cell))(coords)
        return energy, -grad

    def energy_forces_virial(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return restraint energy, forces, and the full atomic virial tensor.

        The virial tensor satisfies ``W[a, b] = -dU / d(strain[a, b])`` under
        affine deformation ``positions -> positions @ (I + strain)`` and
        ``cell.matrix -> cell.matrix @ (I + strain)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces, virial)`` with scalar energy, per-atom
            forces of shape ``(n_atoms, 3)``, and virial of shape ``(3, 3)``.
        """

        del pairs
        if isinstance(self.cv, (DistanceCV, DistanceCombinationCV, COMDistanceCV)):
            coords = _validate_positions_single(
                positions,
                max_atom_index=self.cv._max_atom_index,
            )
            return _analytic_distance_bias_eval(
                self.cv,
                coords,
                cell,
                center=self.center,
                spring_constant=self.spring_constant,
                flat_bottom_radius=self.flat_bottom_radius,
                period=self._period,
            )
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        zero_strain = mx.zeros((3, 3), dtype=coords.dtype)

        def _strained_energy(pos: mx.array, strain: mx.array) -> mx.array:
            deformation = mx.eye(3, dtype=pos.dtype) + strain
            strained_pos = _matmul_3x3(pos, deformation)
            strained_cell = (
                None if cell is None else Cell(_matmul_3x3(cell.matrix, deformation))
            )
            return self.potential_energy(strained_pos, cell=strained_cell)

        energy, (grad_pos, grad_strain) = mx.value_and_grad(
            _strained_energy,
            argnums=(0, 1),
        )(coords, zero_strain)
        return energy, -grad_pos, -grad_strain

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        """Return the analytic configurational virial tensor for pressure code.

        When ``molecule_ids`` is supplied, purely intramolecular restraints
        return an explicit zero tensor. Intermolecular restraints subtract the
        intramolecular virial contribution using anchor-relative minimum-image
        unwrapping for each active molecule, matching rigid-molecule geometric
        center scaling even when molecules straddle periodic boundaries
        (assuming active molecules have diameter smaller than ``L / 2``).
        Returns a diagonal ``(3, 3)`` tensor for orthorhombic cells and the
        full ``(3, 3)`` tensor for triclinic cells.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Periodic cell.
            pairs: Ignored. Accepted for interface uniformity. Defaults to
                ``None``.
            masses: Optional particle masses, validated for shape consistency.
                Defaults to ``None``.
            molecule_ids: Optional per-atom molecule identifiers. Defaults to
                ``None``.

        Returns:
            ``(3, 3)`` virial tensor.

        Raises:
            ValueError: If ``positions``, ``masses``, or ``molecule_ids`` have
                invalid shapes or out-of-range atom indices.
        """

        del pairs
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        n_atoms = int(coords.shape[0])
        if masses is not None and as_mx_array(masses).shape != (n_atoms,):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        active = np.asarray(self.cv.active_atoms, dtype=np.int32)
        if active.size == 0:
            return mx.zeros((3, 3), dtype=coords.dtype)
        max_atom_index = int(np.max(active))
        if n_atoms <= max_atom_index:
            msg = (
                f"positions contain {n_atoms} atoms, "
                f"but atom index {max_atom_index} was requested"
            )
            raise ValueError(msg)

        mol_ids_np: np.ndarray | None = None
        if molecule_ids is not None:
            mol_ids_np = normalize_molecule_ids(molecule_ids, particle_count=n_atoms)
            zero = _intramolecular_zero_virial_for_cv(self.cv, coords, mol_ids_np, active)
            if zero is not None:
                return zero

        _, forces, virial = self.energy_forces_virial(coords, cell=cell)
        if mol_ids_np is not None:
            virial = _apply_unwrapped_molecular_virial(
                virial,
                coords,
                forces,
                cell,
                mol_ids_np,
                active,
            )
        if cell.is_orthorhombic:
            return mx.diag(mx.diag(virial))
        return virial

    def bias_energy_from_cv(self, cv_values: np.ndarray) -> np.ndarray:
        """Evaluate restraint energies in FP64 directly from CV values.

        Accepts 1D ``(N,)`` arrays when ``self.cv.dim == 1`` as well as 2D
        ``(N, D)`` arrays for any dimension ``D == self.cv.dim``.

        Args:
            cv_values: Sampled CV values, shape ``(N,)`` (when ``dim == 1``),
                ``(N, dim)``, or trailing dimension ``dim``.

        Returns:
            FP64 NumPy array of restraint energies, shape ``(N,)`` for 1D
            scalar-CV or 2D inputs.

        Raises:
            ValueError: If ``cv_values`` contains booleans, non-finite values,
                or has an incompatible shape.
        """

        if _contains_bool(cv_values):
            msg = "cv_values must contain non-boolean finite floats"
            raise ValueError(msg)
        raw = np.asarray(cv_values)
        if (
            raw.dtype == np.bool_
            or not np.issubdtype(raw.dtype, np.number)
            or np.issubdtype(raw.dtype, np.complexfloating)
        ):
            msg = "cv_values must contain finite real numbers"
            raise ValueError(msg)
        values = np.asarray(raw, dtype=np.float64)
        if values.ndim == 0:
            msg = f"cv_values must be at least 1D, got shape {values.shape}"
            raise ValueError(msg)
        if not np.all(np.isfinite(values)):
            msg = "cv_values must be finite"
            raise ValueError(msg)
        if values.ndim == 1 and self.cv.dim == 1:
            delta = values[:, None] - self._center_np[None, :]
            if self._period is not None:
                delta = _wrap_periodic_np(delta, self._period)
            excess = np.maximum(np.abs(delta) - self._flat_bottom_radius_np[None, :], 0.0)
            energy = np.sum(0.5 * self._spring_constant_np[None, :] * excess * excess, axis=-1)
            return np.asarray(energy, dtype=np.float64)
        if values.shape[-1] != self.cv.dim:
            msg = f"cv_values must have trailing dimension {self.cv.dim}, got {values.shape}"
            raise ValueError(msg)
        delta = values - self._center_np
        if self._period is not None:
            delta = _wrap_periodic_np(delta, self._period)
        excess = np.maximum(np.abs(delta) - self._flat_bottom_radius_np, 0.0)
        energy = np.sum(0.5 * self._spring_constant_np * excess * excess, axis=-1)
        return np.asarray(energy, dtype=np.float64)


def evaluate_umbrella_bias_matrix(
    cv_samples: np.ndarray,
    restraints: Sequence[UmbrellaBias],
    kbt: float,
) -> np.ndarray:
    """Build the reduced bias matrix ``u_kn = U_k(s_n) / kbt`` in FP64.

    Args:
        cv_samples: Sampled CV values, shape ``(n_samples, dim)`` or
            ``(n_samples,)`` when ``dim == 1``.
        restraints: Sequence of ``K`` umbrella restraints implementing
            ``UmbrellaBias`` and sharing the same CV dimension.
        kbt: Thermal energy ``k_B * T`` in the same units as the restraint
            force constants. Must be positive and finite.

    Returns:
        FP64 NumPy array of shape ``(K, n_samples)``.

    Raises:
        TypeError: If any restraint does not implement ``UmbrellaBias``.
        ValueError: If inputs are empty, non-finite, non-positive ``kbt``, or
            have mismatched dimensions.
    """

    if isinstance(kbt, (bool, np.bool_)) or not isinstance(
        kbt, (int, float, np.integer, np.floating)
    ):
        msg = "kbt must be a finite positive scalar"
        raise ValueError(msg)
    kbt_val = float(kbt)
    if not np.isfinite(kbt_val) or kbt_val <= 0.0:
        msg = "kbt must be finite and positive"
        raise ValueError(msg)
    restraint_tuple = tuple(restraints)
    if not restraint_tuple:
        msg = "restraints must not be empty"
        raise ValueError(msg)
    for item in restraint_tuple:
        if not isinstance(item, UmbrellaBias):
            msg = "every restraint must implement UmbrellaBias"
            raise TypeError(msg)
    dim = restraint_tuple[0].cv.dim
    if any(item.cv.dim != dim for item in restraint_tuple):
        msg = "all restraints must share the same CV dimension"
        raise ValueError(msg)

    if _contains_bool(cv_samples):
        msg = "cv_samples must contain non-boolean finite floats"
        raise ValueError(msg)
    raw_samples = np.asarray(cv_samples)
    if (
        raw_samples.dtype == np.bool_
        or not np.issubdtype(raw_samples.dtype, np.number)
        or np.issubdtype(raw_samples.dtype, np.complexfloating)
    ):
        msg = "cv_samples must contain finite real numbers"
        raise ValueError(msg)
    samples = np.asarray(raw_samples, dtype=np.float64)
    if samples.ndim == 1:
        if dim != 1:
            msg = f"1D cv_samples require dim == 1, got dim == {dim}"
            raise ValueError(msg)
        samples = samples[:, None]
    elif samples.ndim != 2 or samples.shape[1] != dim:
        msg = f"cv_samples must have shape (n_samples, {dim}), got {samples.shape}"
        raise ValueError(msg)
    if samples.shape[0] == 0:
        msg = "cv_samples must contain at least one sample"
        raise ValueError(msg)
    if not np.all(np.isfinite(samples)):
        msg = "cv_samples must be finite"
        raise ValueError(msg)

    u_kn = np.empty((len(restraint_tuple), samples.shape[0]), dtype=np.float64)
    for index, restraint in enumerate(restraint_tuple):
        u_kn[index] = restraint.bias_energy_from_cv(samples) / kbt_val
    return u_kn


@dataclass(frozen=True)
class UmbrellaWindowResult:
    """Outputs from one restrained NVT umbrella window."""

    result: NVTResult
    restraint: UmbrellaBias
    cv_trajectory: np.ndarray
    bias_energy: np.ndarray
    sampled_steps: np.ndarray
    sampled_time: np.ndarray


def run_umbrella_window(
    positions: object,
    velocities: object,
    *,
    base_force_terms: ForceTerm | Sequence[ForceTerm],
    restraint: UmbrellaBias,
    masses: object | None = None,
    cell: Cell | None = None,
    neighbor_manager: NeighborListManager | None = None,
    config: SimulationConfig | None = None,
    thermostat: Thermostat | None = None,
    constraints: DistanceConstraints | None = None,
    reporters: RuntimeReporter | Sequence[RuntimeReporter] | None = None,
) -> UmbrellaWindowResult:
    """Run one umbrella window by delegating directly to ``simulate_nvt``.

    Args:
        positions: Initial atomic coordinates, shape ``(n_atoms, 3)``.
        velocities: Initial atomic velocities, shape ``(n_atoms, 3)``.
        base_force_terms: Unbiased system force term or sequence of terms.
        restraint: Umbrella restraint implementing ``UmbrellaBias`` added to
            ``base_force_terms``.
        masses: Optional per-particle masses, shape ``(n_atoms,)``.
        cell: Optional periodic cell.
        neighbor_manager: Optional neighbor-list manager.
        config: Optional simulation configuration.
        thermostat: Optional thermostat forwarded to ``simulate_nvt``.
        constraints: Optional distance constraints forwarded to ``simulate_nvt``.
        reporters: Optional runtime reporter or sequence of reporters.

    Returns:
        ``UmbrellaWindowResult`` containing the underlying ``NVTResult`` along
        with the sampled CV trajectory and restraint bias energies.

    Raises:
        TypeError: If ``restraint`` does not implement ``UmbrellaBias``.
    """

    if not isinstance(restraint, UmbrellaBias):
        msg = "restraint must implement UmbrellaBias"
        raise TypeError(msg)
    base_terms = _as_force_terms(base_force_terms)
    nvt_result = simulate_nvt(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=[*base_terms, restraint],
        neighbor_manager=neighbor_manager,
        config=config,
        thermostat=thermostat,
        constraints=constraints,
        reporters=reporters,
    )
    cv_trajectory = _evaluate_cv_trajectory(restraint.cv, nvt_result.sampled_positions, cell)
    bias_energy = (
        np.empty((0,), dtype=np.float64)
        if cv_trajectory.shape[0] == 0
        else np.asarray(restraint.bias_energy_from_cv(cv_trajectory), dtype=np.float64)
    )
    return UmbrellaWindowResult(
        result=nvt_result,
        restraint=restraint,
        cv_trajectory=cv_trajectory,
        bias_energy=bias_energy,
        sampled_steps=np.asarray(nvt_result.sampled_steps, dtype=np.int64),
        sampled_time=np.asarray(nvt_result.sampled_time, dtype=np.float64),
    )


__all__ = [
    "HarmonicCVBiasPotential",
    "PeriodicTorsionBiasPotential",
    "UmbrellaBias",
    "UmbrellaWindowResult",
    "evaluate_umbrella_bias_matrix",
    "run_umbrella_window",
]
