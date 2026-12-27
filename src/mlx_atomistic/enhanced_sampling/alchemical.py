"""Split-term ligand-scoped alchemical PME electrostatics and Beutler soft-core LJ.

This module decouples or annihilates a ligand atom subset while keeping the
environment-environment path on the unmodified production `NonbondedPotential`
and Metal PME kernels. An auxiliary `AlchemicalLigandPotential` restores
ligand-environment soft-core Lennard-Jones, intra-ligand Lennard-Jones and
electrostatics, and the missing long-range Lennard-Jones dispersion tail.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.enhanced_sampling._alchemical_kernels import (
    _AlchemicalLigandTables,
    _beutler_lj_energy_and_scalar,
    _build_alchemical_tables,
    _eval_pair_lj_table,
    _lj_cutoff_finite_strain_correction_diagonal,
    _pair_virial_3x3,
)
from mlx_atomistic.enhanced_sampling._alchemical_ukn import (
    _build_modified_nonbonded,
    _evaluate_alchemical_u_kn_impl,
    _locate_base_nonbonded,
    _summarize_mbar_leg,
    _validate_alchemical_atoms,
    _validate_base_nonbonded,
)
from mlx_atomistic.enhanced_sampling._restraints_helpers import (
    _freeze_array,
    _validate_bool_flag,
    _validate_non_negative_float,
    _validate_positive_float,
    _validate_real_float,
    _validate_unit_interval_float,
)
from mlx_atomistic.enhanced_sampling.mbar import MBARResult, solve_mbar
from mlx_atomistic.enhanced_sampling.restraints import (
    BoreschRestraintPotential,
    COMRestraintPotential,
)
from mlx_atomistic.force_evaluation import ForceTerm
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.nonbonded import _MoleculeReduction, normalize_molecule_ids

__all__ = [
    "ABFECycleResult",
    "AlchemicalLigandPotential",
    "AlchemicalState",
    "assemble_abfe_cycle",
    "build_alchemical_force_terms",
    "evaluate_alchemical_derivatives",
    "evaluate_alchemical_u_kn",
]


@dataclass(frozen=True)
class AlchemicalState:
    """Thermodynamic coupling state for alchemical free-energy calculations.

    Attributes:
        lambda_electrostatics: Electrostatic coupling parameter in ``[0, 1]``.
        lambda_lj: Lennard-Jones steric coupling parameter in ``[0, 1]``.
        lambda_restraints: Restraint coupling parameter in ``[0, 1]``.
    """

    lambda_electrostatics: float = 1.0
    lambda_lj: float = 1.0
    lambda_restraints: float = 1.0

    def __post_init__(self) -> None:
        for field_name in ("lambda_electrostatics", "lambda_lj", "lambda_restraints"):
            validated = _validate_unit_interval_float(
                getattr(self, field_name),
                name=field_name,
            )
            object.__setattr__(self, field_name, validated)


class AlchemicalLigandPotential:
    """Ligand-scoped soft-core LJ and intra-ligand nonbonded correction term.

    This companion term pairs with a charge-scaled, ligand-LJ-zeroed
    `NonbondedPotential` produced by `build_alchemical_force_terms`. It
    evaluates ligand-environment Beutler soft-core LJ, intra-ligand LJ (unscaled
    for decoupling or Beutler soft-core for annihilation), intra-ligand Coulomb
    restoration for electrostatic decoupling, and the missing long-range LJ
    dispersion tail when ``use_dispersion_correction=True``.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True
    supports_virial: ClassVar[bool] = True
    analytic_virial_supported: ClassVar[bool] = True

    def __init__(
        self,
        nonbonded: NonbondedPotential,
        *,
        alchemical_atoms: Sequence[int],
        state: AlchemicalState,
        softcore_alpha: float = 0.5,
        annihilate_electrostatics: bool = False,
        annihilate_sterics: bool = False,
        name: str = "alchemical_ligand",
    ) -> None:
        """Build the auxiliary ligand-scoped alchemical force term.

        Args:
            nonbonded: Unscaled base `NonbondedPotential` with
                ``electrostatics="pme"``.
            alchemical_atoms: Non-empty unique integer indices of the ligand
                atoms in ``[0, n_atoms)``.
            state: Target `AlchemicalState`.
            softcore_alpha: Non-negative Beutler soft-core ``alpha`` parameter.
                Defaults to ``0.5``.
            annihilate_electrostatics: If ``True``, intra-ligand electrostatics
                remain scaled by ``lambda_electrostatics**2``. If ``False``,
                intra-ligand real-space and 1-4 Coulomb interactions are
                restored to full strength for decoupling. Defaults to ``False``.
            annihilate_sterics: If ``True``, intra-ligand regular and 1-4
                exception LJ interactions use Beutler soft-core scaling at
                ``state.lambda_lj``. If ``False``, intra-ligand LJ interactions
                remain unscaled. Defaults to ``False``.
            name: Diagnostic force-term name. Defaults to
                ``"alchemical_ligand"``.

        Raises:
            TypeError: If ``nonbonded``, ``state``, or boolean flags have
                invalid types.
            ValueError: If ``alchemical_atoms``, ``softcore_alpha``, or the
                base `NonbondedPotential` configuration is invalid.
        """

        _validate_base_nonbonded(nonbonded)
        if not isinstance(state, AlchemicalState):
            msg = "state must be an AlchemicalState instance"
            raise TypeError(msg)
        alpha = _validate_non_negative_float(softcore_alpha, name="softcore_alpha")
        annihilate_elec = _validate_bool_flag(
            annihilate_electrostatics,
            name="annihilate_electrostatics",
        )
        annihilate_lj = _validate_bool_flag(
            annihilate_sterics,
            name="annihilate_sterics",
        )

        n_atoms = int(nonbonded.sigma.shape[0])
        lig_atoms = _validate_alchemical_atoms(alchemical_atoms, n_atoms=n_atoms)

        self.alchemical_atoms: tuple[int, ...] = lig_atoms
        self.state: AlchemicalState = state
        self.softcore_alpha: float = alpha
        self.annihilate_electrostatics: bool = annihilate_elec
        self.annihilate_sterics: bool = annihilate_lj
        self.n_atoms: int = n_atoms
        self.coulomb_constant: float = float(nonbonded.coulomb_constant)
        self.lj_cutoff: float | None = (
            None if nonbonded.cutoff is None else float(nonbonded.cutoff)
        )
        self.lj_shift: bool = bool(nonbonded.lj_shift)
        self.switch_distance: float | None = (
            None if nonbonded.switch_distance is None else float(nonbonded.switch_distance)
        )
        self.use_dispersion_correction: bool = bool(nonbonded.use_dispersion_correction)
        self.name: str = str(name)

        self._tables: _AlchemicalLigandTables = _build_alchemical_tables(
            nonbonded,
            lig_atoms=lig_atoms,
            lambda_electrostatics=state.lambda_electrostatics,
            lambda_lj=state.lambda_lj,
            softcore_alpha=alpha,
            annihilate_electrostatics=annihilate_elec,
            annihilate_sterics=annihilate_lj,
        )
        self.dispersion_coefficient: float = self._tables.dispersion_coefficient

    def _validate_positions(self, positions: mx.array) -> mx.array:
        coords = as_mx_array(positions)
        if coords.ndim != 2 or coords.shape[1] != 3:
            msg = "positions must have shape (n_atoms, 3)"
            raise ValueError(msg)
        if int(coords.shape[0]) != self.n_atoms:
            msg = f"positions must have {self.n_atoms} atoms, got {int(coords.shape[0])}"
            raise ValueError(msg)
        return coords

    def _evaluate(
        self,
        positions: mx.array,
        cell: Cell | None,
        *,
        compute_virial: bool,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        coords = self._validate_positions(positions)
        total_energy = mx.sum(coords[:, 0] * 0.0)
        forces = mx.zeros_like(coords)
        virial = mx.zeros((3, 3), dtype=coords.dtype) if compute_virial else None
        cutoff2 = None if self.lj_cutoff is None else self.lj_cutoff * self.lj_cutoff
        tables = self._tables

        if tables.le_regular is not None:
            le = tables.le_regular
            displacement = coords[le.lig_indices][:, None, :] - coords[le.env_indices][None, :, :]
            if cell is not None:
                displacement = cell.minimum_image(displacement)
            r2 = mx.sum(displacement * displacement, axis=-1)
            le_offset = (
                self.softcore_alpha
                * (1.0 - self.state.lambda_lj)
                * (1.0 - self.state.lambda_lj)
            )
            pair_mask = le.active_mask & (r2 >= 0.0 if le_offset > 0.0 else r2 > 0.0)
            if cutoff2 is not None:
                pair_mask = pair_mask & (r2 < cutoff2)
            pair_energy, pair_scalar = _beutler_lj_energy_and_scalar(
                r2,
                pair_mask,
                inv_sigma2=le.inv_sigma2,
                epsilon_ij=le.epsilon,
                lambda_lj=self.state.lambda_lj,
                softcore_alpha=self.softcore_alpha,
                cutoff=self.lj_cutoff,
                lj_shift=self.lj_shift,
                switch_distance=self.switch_distance,
            )
            total_energy = total_energy + mx.sum(pair_energy)
            pair_forces = pair_scalar[:, :, None] * displacement
            forces = forces.at[le.lig_indices].add(mx.sum(pair_forces, axis=1))
            forces = forces.at[le.env_indices].add(-mx.sum(pair_forces, axis=0))
            if virial is not None:
                virial = virial + _pair_virial_3x3(pair_forces, displacement)

        pair_lj_specs = (
            (
                tables.ll_regular_lj,
                tables.ll_lj_lambda,
                tables.ll_lj_alpha,
                self.lj_cutoff,
                self.lj_shift,
                self.switch_distance,
            ),
            (tables.le_exc_lj, self.state.lambda_lj, self.softcore_alpha, None, False, None),
            (tables.ll_exc_lj, tables.ll_lj_lambda, tables.ll_lj_alpha, None, False, None),
        )
        for table, lam_val, alpha_val, rc_val, shift_val, sw_val in pair_lj_specs:
            if table is None:
                continue
            part_e, part_f, part_w = _eval_pair_lj_table(
                coords,
                cell,
                table,
                lambda_lj=lam_val,
                softcore_alpha=alpha_val,
                cutoff=rc_val,
                lj_shift=shift_val,
                switch_distance=sw_val,
                compute_virial=compute_virial,
            )
            total_energy = total_energy + part_e
            forces = forces.at[table.atom_i].add(part_f).at[table.atom_j].add(-part_f)
            if virial is not None and part_w is not None:
                virial = virial + part_w

        if tables.ll_coulomb is not None:
            coul = tables.ll_coulomb
            displacement = coords[coul.atom_i] - coords[coul.atom_j]
            if cell is not None:
                displacement = cell.minimum_image(displacement)
            r2 = mx.sum(displacement * displacement, axis=-1)
            mask = r2 > 0.0
            safe_r2 = mx.where(mask, r2, 1.0)
            distance = mx.sqrt(safe_r2)
            pair_energy = mx.where(mask, coul.prefactor / distance, 0.0)
            pair_scalar = mx.where(mask, coul.prefactor / (safe_r2 * distance), 0.0)
            total_energy = total_energy + mx.sum(pair_energy)
            pair_forces = pair_scalar[:, None] * displacement
            forces = forces.at[coul.atom_i].add(pair_forces).at[coul.atom_j].add(-pair_forces)
            if virial is not None:
                virial = virial + _pair_virial_3x3(pair_forces, displacement)

        if self.use_dispersion_correction:
            if cell is None:
                msg = "LJ dispersion correction requires a periodic cell"
                raise ValueError(msg)
            if self.dispersion_coefficient != 0.0:
                disp_energy = (
                    mx.array(self.dispersion_coefficient, dtype=coords.dtype) / cell.volume
                )
                total_energy = total_energy + disp_energy
                if virial is not None:
                    virial = virial + mx.eye(3, dtype=coords.dtype) * disp_energy

        return total_energy, forces, virial

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the scalar ligand-scoped alchemical potential energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements and
                volume-dependent dispersion tails. Defaults to ``None``.

        Returns:
            Scalar potential energy in the active energy unit.
        """

        energy, _, _ = self._evaluate(positions, cell, compute_virial=False)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return the scalar energy and per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements and
                volume-dependent dispersion tails. Defaults to ``None``.
            pairs: Accepted for `ForceTerm` interface uniformity and ignored.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """

        del pairs
        energy, forces, _ = self._evaluate(positions, cell, compute_virial=False)
        return energy, forces

    def energy_forces_virial(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return scalar energy, per-atom forces, and the atomic virial tensor.

        The virial tensor follows the negative strain-derivative convention
        ``W_ab = -dU / d(eps_ab)`` under homogeneous atomic and cell strain.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements and
                volume-dependent dispersion tails. Defaults to ``None``.
            pairs: Accepted for `ForceTerm` interface uniformity and ignored.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces, virial)`` with scalar energy, forces of
            shape ``(n_atoms, 3)``, and atomic virial tensor of shape
            ``(3, 3)``.
        """

        del pairs
        energy, forces, virial = self._evaluate(positions, cell, compute_virial=True)
        if virial is None:
            msg = "virial calculation did not produce a tensor"
            raise RuntimeError(msg)
        return energy, forces, virial

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        """Return the analytic full 3x3 molecular cell-strain virial tensor.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Orthorhombic periodic cell.
            pairs: Accepted for interface uniformity and ignored. Defaults to
                ``None``.
            masses: Optional per-particle masses, validated for shape
                consistency. Defaults to ``None``.
            molecule_ids: Optional contiguous per-atom molecule identifiers for
                rigid-molecule strain. Defaults to ``None``.

        Returns:
            Full ``(3, 3)`` configurational virial tensor.

        Raises:
            ValueError: If ``cell`` is not orthorhombic or ``masses`` has an
                invalid shape.
        """

        del pairs
        if not cell.is_orthorhombic:
            msg = "analytic diagonal strain virial requires an orthorhombic cell"
            raise ValueError(msg)
        coords = self._validate_positions(positions)
        if masses is not None and as_mx_array(masses).shape != (self.n_atoms,):
            msg = "masses must have shape (n_particles,)"
            raise ValueError(msg)
        _, forces, atomic_virial = self.energy_forces_virial(coords, cell=cell)
        virial = atomic_virial
        ids = normalize_molecule_ids(molecule_ids, particle_count=self.n_atoms)
        if not np.array_equal(ids, np.arange(self.n_atoms, dtype=np.int32)):
            reduction = _MoleculeReduction.from_ids(ids, dtype=coords.dtype)
            centers = reduction.centers_by_atom(coords)
            delta = centers - coords
            virial = virial + mx.sum(delta[:, :, None] * forces[:, None, :], axis=0)
        if (
            self.lj_cutoff is not None
            and not self.lj_shift
            and self.switch_distance is None
            and (
                self._tables.le_regular is not None
                or self._tables.ll_regular_lj is not None
            )
        ):
            virial = virial + mx.diag(
                _lj_cutoff_finite_strain_correction_diagonal(
                    coords,
                    cell=cell,
                    tables=self._tables,
                    cutoff=self.lj_cutoff,
                    lambda_lj=self.state.lambda_lj,
                    softcore_alpha=self.softcore_alpha,
                    masses=masses,
                    molecule_ids=ids,
                )
            )
        return virial


def build_alchemical_force_terms(
    force_terms: ForceTerm | Sequence[ForceTerm],
    *,
    alchemical_atoms: Sequence[int],
    state: AlchemicalState,
    softcore_alpha: float = 0.5,
    annihilate_electrostatics: bool = False,
    annihilate_sterics: bool = False,
) -> list[ForceTerm]:
    """Rewrite a force-term list for split-term alchemical PME evaluation.

    Locates the single PME `NonbondedPotential` in ``force_terms`` and replaces
    it in place with ``[modified_nonbonded, alchemical_ligand_term]``. All
    other force terms (bonded, angle, torsion, restraint terms) are preserved
    in their original order.

    Args:
        force_terms: Existing force term or sequence of force terms containing
            exactly one unscaled PME `NonbondedPotential`.
        alchemical_atoms: Non-empty unique integer indices of the ligand atoms
            in ``[0, n_atoms)``.
        state: Target `AlchemicalState` specifying ``lambda_electrostatics``
            and ``lambda_lj``.
        softcore_alpha: Non-negative Beutler soft-core ``alpha`` parameter.
            Defaults to ``0.5``.
        annihilate_electrostatics: If ``True``, annihilate intra-ligand
            electrostatics at ``lambda_electrostatics**2``. If ``False``,
            decouple only ligand-environment electrostatics while restoring
            full intra-ligand Coulomb interactions. Defaults to ``False``.
        annihilate_sterics: If ``True``, apply Beutler soft-core LJ scaling to
            intra-ligand sterics as well as ligand-environment sterics. If
            ``False``, keep intra-ligand LJ interactions unscaled. Defaults to
            ``False``.

    Returns:
        New ``list[ForceTerm]`` with the base `NonbondedPotential` replaced in
        place by ``modified_nonbonded`` followed by
        `AlchemicalLigandPotential`.

    Raises:
        TypeError: If ``state`` or boolean flags have invalid types.
        ValueError: If ``force_terms`` is empty, does not contain exactly one
            unscaled PME `NonbondedPotential`, or has invalid alchemical
            indices or parameters.
    """

    terms, nb_index, base_nonbonded = _locate_base_nonbonded(force_terms)
    alchemical_term = AlchemicalLigandPotential(
        base_nonbonded,
        alchemical_atoms=alchemical_atoms,
        state=state,
        softcore_alpha=softcore_alpha,
        annihilate_electrostatics=annihilate_electrostatics,
        annihilate_sterics=annihilate_sterics,
    )
    modified_nonbonded = _build_modified_nonbonded(
        base_nonbonded,
        alchemical_atoms=alchemical_term.alchemical_atoms,
        lambda_electrostatics=state.lambda_electrostatics,
    )

    result: list[ForceTerm] = []
    for idx, term in enumerate(terms):
        if idx == nb_index:
            result.append(modified_nonbonded)
            result.append(alchemical_term)
        else:
            result.append(term)
    return result


def evaluate_alchemical_u_kn(
    frames_positions: np.ndarray | mx.array,
    frames_cells: Cell | Sequence[Cell] | np.ndarray,
    *,
    base_force_terms: ForceTerm | Sequence[ForceTerm],
    alchemical_atoms: Sequence[int],
    states: Sequence[AlchemicalState],
    restraint: COMRestraintPotential | BoreschRestraintPotential | None = None,
    kbt: float,
    softcore_alpha: float = 0.5,
    annihilate_electrostatics: bool = False,
    annihilate_sterics: bool = False,
    ewald_reciprocal_tolerance: float = 1e-8,
) -> np.ndarray:
    """Evaluate zero-cancellation FP64 reduced alchemical energies ``u_kn``.

    Computes only the ``lambda``-dependent ligand-environment, intra-ligand,
    neutralizing-plasma, dispersion-tail, and optional restraint contributions
    in FP64 for every state ``k`` and frame ``n``, returning
    ``u_kn[k, n] = Delta U_k(x_n) / kbt`` without ever subtracting large FP32
    full-box PME totals. Supports both orthorhombic and triclinic periodic
    cells.

    PME mesh accuracy: the exact FP64 Ewald reciprocal sum assumes a
    well-converged PME mesh (for example ``assignment_order >= 4``) when
    reweighting PME MD trajectories.

    Coinciding atoms: two atoms at the same place, also through a periodic copy,
    are refused if their energy is infinite in any of the ``states``. This
    concerns charges and Lennard-Jones spheres without a soft core, also inside
    a ligand that keeps its internal interactions. Energies that stay finite are
    returned, such as soft-core overlaps, inactive interactions and pairs whose
    Coulomb interaction is excluded.

    Args:
        frames_positions: Coordinate trajectory of shape
            ``(n_frames, n_atoms, 3)``.
        frames_cells: Periodic box specification: a single `Cell`, a sequence
            of ``n_frames`` `Cell` instances, or a numeric array of shape
            ``(3,)``, ``(3, 3)``, ``(n_frames, 3)``, or ``(n_frames, 3, 3)``.
            When ``n_frames == 3``, a raw ``(3, 3)`` array is rejected as
            ambiguous and callers must pass a `Cell`, a ``Sequence[Cell]``, or
            an explicit ``(3, 3, 3)`` array.
        base_force_terms: Unscaled force term or sequence of terms containing
            exactly one unscaled PME `NonbondedPotential`. Lambda-independent
            bonded terms are ignored.
        alchemical_atoms: Non-empty unique integer indices of the ligand atoms
            in ``[0, n_atoms)``.
        states: Non-empty sequence of ``K`` `AlchemicalState` targets.
        restraint: Optional `COMRestraintPotential` or
            `BoreschRestraintPotential` scaled by each state's
            ``lambda_restraints``. Defaults to ``None``.
        kbt: Thermal energy ``k_B * T`` in the active energy unit. Must be
            finite and strictly positive.
        softcore_alpha: Non-negative Beutler soft-core ``alpha`` parameter.
            Defaults to ``0.5``.
        annihilate_electrostatics: If ``True``, annihilate intra-ligand
            electrostatics at ``lambda_electrostatics**2``. If ``False``,
            restore full vacuum intra-ligand Coulomb interactions for
            decoupling. Defaults to ``False``.
        annihilate_sterics: If ``True``, scale intra-ligand LJ sterics with
            Beutler soft-core ``lambda_lj``. If ``False``, keep intra-ligand LJ
            unscaled. Defaults to ``False``.
        ewald_reciprocal_tolerance: Reciprocal-space Ewald truncation tolerance
            strictly in ``(0, 1)``, setting
            ``k_cut = 2 * alpha * sqrt(-ln(tol))``. Defaults to ``1e-8``.

    Returns:
        FP64 NumPy array of shape ``(K, n_frames)`` containing reduced
        ``lambda``-dependent potentials ``Delta U_k(x_n) / kbt``.

    Raises:
        TypeError: If ``states``, ``restraint``, or boolean flags have invalid
            types.
        ValueError: If any input shape, cell matrix, atom index, force term, or
            scalar parameter is invalid, or if a frame has an infinite energy
            in one of the states or one that float64 cannot represent.
        MemoryError: If shared compute admission refuses the workspace.
    """

    _, _, base_nonbonded = _locate_base_nonbonded(base_force_terms)
    _validate_base_nonbonded(base_nonbonded)
    n_atoms = int(base_nonbonded.sigma.shape[0])
    lig_tuple = _validate_alchemical_atoms(alchemical_atoms, n_atoms=n_atoms)

    if isinstance(states, (str, bytes)):
        msg = "states must be a non-empty sequence of AlchemicalState instances"
        raise TypeError(msg)
    try:
        state_tuple = tuple(states)
    except TypeError as exc:
        msg = "states must be a non-empty sequence of AlchemicalState instances"
        raise TypeError(msg) from exc
    if not state_tuple:
        msg = "states must not be empty"
        raise ValueError(msg)
    for item in state_tuple:
        if not isinstance(item, AlchemicalState):
            msg = "every entry in states must be an AlchemicalState instance"
            raise TypeError(msg)

    return _evaluate_alchemical_u_kn_impl(
        frames_positions,
        frames_cells,
        base_nonbonded=base_nonbonded,
        lig_tuple=lig_tuple,
        states=state_tuple,
        restraint=restraint,
        kbt=kbt,
        softcore_alpha=softcore_alpha,
        annihilate_electrostatics=annihilate_electrostatics,
        annihilate_sterics=annihilate_sterics,
        ewald_reciprocal_tolerance=ewald_reciprocal_tolerance,
    )


_COUPLINGS = ("lambda_electrostatics", "lambda_lj", "lambda_restraints")


def evaluate_alchemical_derivatives(
    frames_positions: np.ndarray | mx.array,
    frames_cells: Cell | Sequence[Cell] | np.ndarray,
    *,
    base_force_terms: ForceTerm | Sequence[ForceTerm],
    alchemical_atoms: Sequence[int],
    state: AlchemicalState,
    couplings: Sequence[str] = _COUPLINGS,
    restraint: COMRestraintPotential | BoreschRestraintPotential | None = None,
    kbt: float,
    softcore_alpha: float = 0.5,
    annihilate_electrostatics: bool = False,
    annihilate_sterics: bool = False,
    ewald_reciprocal_tolerance: float = 1e-8,
) -> np.ndarray:
    """Evaluate derivatives of the reduced energy with respect to the couplings.

    Row ``i`` holds ``(dU / d couplings[i]) / kbt`` for each frame, where ``U / kbt``
    is the energy that `evaluate_alchemical_u_kn` returns for ``state``. Multiply by
    ``kbt`` for the derivative of the energy. The derivatives are analytic and take
    one pass over the pairs of each frame.

    Each value is a partial derivative at fixed positions, cell, cutoffs and other
    couplings. The average over frames sampled at ``state`` is the slope of the
    reduced free energy along that coupling. Derivatives for a path that changes
    several couplings add up with the rates of the path.

    A derivative can be finite where the energy is zero, for example at zero
    coupling. For that reason a requested coupling is always evaluated in full, also
    if the state switches it off. The derivative at an end of the range is
    one-sided. The derivative with respect to ``lambda_restraints`` is the energy of
    the restraint at full strength, or zero without a restraint.

    Only terms that depend on a requested coupling are evaluated and checked. Two
    atoms at the same place are refused if they make one of these derivatives
    infinite. Charges on them do this at any ``lambda_electrostatics``, also at zero.
    Lennard-Jones spheres do it where the soft core vanishes, at ``lambda_lj == 1``
    or with ``softcore_alpha == 0``. A leg that changes only the spheres can leave
    out the charges, which also saves the reciprocal sum.

    Args:
        frames_positions: As for `evaluate_alchemical_u_kn`.
        frames_cells: As for `evaluate_alchemical_u_kn`.
        base_force_terms: As for `evaluate_alchemical_u_kn`.
        alchemical_atoms: As for `evaluate_alchemical_u_kn`.
        state: The one `AlchemicalState` at which the derivatives are taken.
        couplings: Distinct names of `AlchemicalState` fields. They give the order of
            the rows. Defaults to all three.
        restraint: As for `evaluate_alchemical_u_kn`.
        kbt: Thermal energy in the active energy unit.
        softcore_alpha: As for `evaluate_alchemical_u_kn`.
        annihilate_electrostatics: As for `evaluate_alchemical_u_kn`.
        annihilate_sterics: As for `evaluate_alchemical_u_kn`.
        ewald_reciprocal_tolerance: As for `evaluate_alchemical_u_kn`.

    Returns:
        FP64 NumPy array of shape ``(len(couplings), n_frames)``.

    Raises:
        TypeError: If ``state``, ``couplings``, ``restraint``, or a flag has an
            invalid type.
        ValueError: If any other input is invalid, or if a requested derivative of a
            frame is infinite or float64 cannot represent it.
        MemoryError: If shared compute admission refuses the workspace.
    """

    _, _, base_nonbonded = _locate_base_nonbonded(base_force_terms)
    _validate_base_nonbonded(base_nonbonded)
    lig_tuple = _validate_alchemical_atoms(
        alchemical_atoms, n_atoms=int(base_nonbonded.sigma.shape[0])
    )
    if not isinstance(state, AlchemicalState):
        msg = "state must be an AlchemicalState instance"
        raise TypeError(msg)
    if isinstance(couplings, (str, bytes)) or not isinstance(couplings, Sequence):
        msg = "couplings must be a sequence of AlchemicalState field names"
        raise TypeError(msg)
    names = tuple(couplings)
    if not names or len(set(names)) != len(names) or not set(names) <= set(_COUPLINGS):
        msg = f"couplings must be distinct names out of {_COUPLINGS}, got {names}"
        raise ValueError(msg)
    return _evaluate_alchemical_u_kn_impl(
        frames_positions,
        frames_cells,
        base_nonbonded=base_nonbonded,
        lig_tuple=lig_tuple,
        states=(state,),
        restraint=restraint,
        kbt=kbt,
        softcore_alpha=softcore_alpha,
        annihilate_electrostatics=annihilate_electrostatics,
        annihilate_sterics=annihilate_sterics,
        ewald_reciprocal_tolerance=ewald_reciprocal_tolerance,
        couplings=names,
    )


@dataclass(frozen=True)
class ABFECycleResult:
    """Assembled absolute binding free energy cycle from MBAR legs.

    All energy quantities are expressed in the units of ``kbt`` (kJ/mol in
    standard `mlx_atomistic` MD units). Stage arrays are stored as read-only
    FP64 NumPy arrays of shape ``(K - 1,)`` reporting adjacent window steps
    ``k -> k + 1``.

    Attributes:
        delta_g_bind: Standard binding free energy
            ``delta_g_solvent - delta_g_complex - delta_g_restraint_off`` plus
            ``symmetry_correction_kj_mol``.
        uncertainty: Propagated 1-sigma uncertainty
            ``sqrt(se_complex**2 + se_solvent**2)``.
        delta_g_complex: Complex-leg free energy ``kbt * (f_c[-1] - f_c[0])``.
        se_complex: Complex-leg 1-sigma MBAR standard error.
        delta_g_solvent: Solvent-leg free energy ``kbt * (f_s[-1] - f_s[0])``.
        se_solvent: Solvent-leg 1-sigma MBAR standard error.
        delta_g_restraint_off: Standard-state restraint release free energy
            passed to `assemble_abfe_cycle` (negative for a tight restraint).
        symmetry_correction_kj_mol: Additive symmetry correction included in
            ``delta_g_bind``.
        complex_mbar: Converged `MBARResult` for the complex leg.
        solvent_mbar: Converged `MBARResult` for the solvent leg.
        complex_stage_delta_g: Read-only FP64 array of adjacent complex-leg
            free energy steps, shape ``(K_c - 1,)``.
        complex_stage_se: Read-only FP64 array of adjacent complex-leg step
            uncertainties from full MBAR covariance, shape ``(K_c - 1,)``.
        solvent_stage_delta_g: Read-only FP64 array of adjacent solvent-leg
            free energy steps, shape ``(K_s - 1,)``.
        solvent_stage_se: Read-only FP64 array of adjacent solvent-leg step
            uncertainties from full MBAR covariance, shape ``(K_s - 1,)``.
        complex_min_adjacent_overlap: Minimum adjacent entry
            ``min_k min(O[k, k + 1], O[k + 1, k])`` of
            ``complex_mbar.overlap_matrix``.
        solvent_min_adjacent_overlap: Minimum adjacent entry
            ``min_k min(O[k, k + 1], O[k + 1, k])`` of
            ``solvent_mbar.overlap_matrix``.
    """

    delta_g_bind: float
    uncertainty: float
    delta_g_complex: float
    se_complex: float
    delta_g_solvent: float
    se_solvent: float
    delta_g_restraint_off: float
    symmetry_correction_kj_mol: float
    complex_mbar: MBARResult
    solvent_mbar: MBARResult
    complex_stage_delta_g: np.ndarray
    complex_stage_se: np.ndarray
    solvent_stage_delta_g: np.ndarray
    solvent_stage_se: np.ndarray
    complex_min_adjacent_overlap: float
    solvent_min_adjacent_overlap: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "complex_stage_delta_g",
            _freeze_array(self.complex_stage_delta_g, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "complex_stage_se",
            _freeze_array(self.complex_stage_se, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "solvent_stage_delta_g",
            _freeze_array(self.solvent_stage_delta_g, dtype=np.float64),
        )
        object.__setattr__(
            self,
            "solvent_stage_se",
            _freeze_array(self.solvent_stage_se, dtype=np.float64),
        )


def assemble_abfe_cycle(
    complex_u_kn: np.ndarray,
    complex_n_k: np.ndarray,
    solvent_u_kn: np.ndarray,
    solvent_n_k: np.ndarray,
    *,
    restraint_correction_kj_mol: float,
    kbt: float,
    complex_g_k: float | np.ndarray | None = None,
    solvent_g_k: float | np.ndarray | None = None,
    symmetry_correction_kj_mol: float = 0.0,
) -> ABFECycleResult:
    """Solve complex and solvent MBAR legs and assemble standard ``Delta G_bind``.

    Expects state ``0`` to be the coupled physical state and state ``K - 1`` to
    be the decoupled end state in both legs, and expects
    ``restraint_correction_kj_mol`` to follow the release convention
    ``Delta G_rest_off < 0`` returned by
    `COMRestraintPotential.standard_state_correction` and
    `BoreschRestraintPotential.standard_state_correction`:

        Delta G_bind = Delta G_solvent - Delta G_complex
                       - Delta G_rest_off + symmetry_correction_kj_mol

    Symmetry accounting: do not double-count rotational symmetry by setting
    both ``symmetry_number > 1`` in
    `BoreschRestraintPotential.standard_state_correction` and a nonzero
    ``symmetry_correction_kj_mol`` here. Apply the symmetry factor in only one
    place.

    Args:
        complex_u_kn: Complex-leg reduced potential matrix of shape
            ``(K_c, N_c)`` with ``K_c >= 2``.
        complex_n_k: Complex-leg sample counts per state of shape ``(K_c,)``.
        solvent_u_kn: Solvent-leg reduced potential matrix of shape
            ``(K_s, N_s)`` with ``K_s >= 2``.
        solvent_n_k: Solvent-leg sample counts per state of shape ``(K_s,)``.
        restraint_correction_kj_mol: Standard-state restraint release free
            energy ``Delta G_rest_off`` in the energy units of ``kbt``
            (negative for a tight restraint).
        kbt: Thermal energy ``k_B * T`` (positive finite scalar).
        complex_g_k: Optional scalar or per-window statistical inefficiencies
            ``g_k >= 1`` for the complex leg. Defaults to ``None``.
        solvent_g_k: Optional scalar or per-window statistical inefficiencies
            ``g_k >= 1`` for the solvent leg. Defaults to ``None``.
        symmetry_correction_kj_mol: Optional additive symmetry correction in
            the energy units of ``kbt``. Defaults to ``0.0``.

    Returns:
        `ABFECycleResult` with assembled binding free energy, propagated
        uncertainty, per-leg MBAR solutions, per-stage step profiles, and
        adjacent overlap diagnostics.

    Raises:
        ValueError: If either leg has fewer than 2 states, ``kbt <= 0``, any
            scalar or MBAR input is invalid, or either leg fails MBAR
            convergence or sampled-overlap identification under the Woodbury
            null cutoff.
    """

    kbt_val = _validate_positive_float(kbt, name="kbt")
    rest_corr = _validate_real_float(
        restraint_correction_kj_mol,
        name="restraint_correction_kj_mol",
    )
    sym_corr = _validate_real_float(
        symmetry_correction_kj_mol,
        name="symmetry_correction_kj_mol",
    )

    complex_mbar = solve_mbar(
        complex_u_kn,
        complex_n_k,
        statistical_inefficiencies=complex_g_k,
    )
    solvent_mbar = solve_mbar(
        solvent_u_kn,
        solvent_n_k,
        statistical_inefficiencies=solvent_g_k,
    )

    dg_c, se_c, stage_dg_c, stage_se_c, min_ov_c = _summarize_mbar_leg(
        complex_mbar,
        kbt=kbt_val,
        leg_name="complex",
    )
    dg_s, se_s, stage_dg_s, stage_se_s, min_ov_s = _summarize_mbar_leg(
        solvent_mbar,
        kbt=kbt_val,
        leg_name="solvent",
    )

    dg_bind = float(dg_s - dg_c - rest_corr + sym_corr)
    uncertainty = float(math.hypot(se_c, se_s))
    return ABFECycleResult(
        delta_g_bind=dg_bind,
        uncertainty=uncertainty,
        delta_g_complex=dg_c,
        se_complex=se_c,
        delta_g_solvent=dg_s,
        se_solvent=se_s,
        delta_g_restraint_off=rest_corr,
        symmetry_correction_kj_mol=sym_corr,
        complex_mbar=complex_mbar,
        solvent_mbar=solvent_mbar,
        complex_stage_delta_g=stage_dg_c,
        complex_stage_se=stage_se_c,
        solvent_stage_delta_g=stage_dg_s,
        solvent_stage_se=stage_se_s,
        complex_min_adjacent_overlap=min_ov_c,
        solvent_min_adjacent_overlap=min_ov_s,
    )
