"""Split-term ligand-scoped alchemical PME electrostatics and Beutler soft-core LJ.

This module decouples or annihilates a ligand atom subset while keeping the
environment-environment path on the unmodified production `NonbondedPotential`
and Metal PME kernels. An auxiliary `AlchemicalLigandPotential` restores
ligand-environment soft-core Lennard-Jones, intra-ligand Lennard-Jones and
electrostatics, and the missing long-range Lennard-Jones dispersion tail.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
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
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.nonbonded import _MoleculeReduction, normalize_molecule_ids

__all__ = [
    "AlchemicalState",
    "AlchemicalLigandPotential",
    "build_alchemical_force_terms",
]


def _validate_unit_interval_float(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a real scalar in [0, 1]"
        raise ValueError(msg)
    scalar = float(value)
    if not math.isfinite(scalar) or not 0.0 <= scalar <= 1.0:
        msg = f"{name} must be finite and in [0, 1], got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_non_negative_float(value: object, *, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = f"{name} must be a finite non-negative real scalar"
        raise ValueError(msg)
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        msg = f"{name} must be finite and non-negative, got {value!r}"
        raise ValueError(msg)
    return scalar


def _validate_bool_flag(value: object, *, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        msg = f"{name} must be a bool"
        raise TypeError(msg)
    return bool(value)


def _validate_alchemical_atoms(
    alchemical_atoms: Iterable[int],
    *,
    n_atoms: int,
) -> tuple[int, ...]:
    if isinstance(alchemical_atoms, (str, bytes)):
        msg = "alchemical_atoms must be a non-empty sequence of integer atom indices"
        raise TypeError(msg)
    if isinstance(alchemical_atoms, (np.ndarray, mx.array)):
        raw_np = np.asarray(alchemical_atoms)
        if raw_np.ndim != 1:
            msg = "alchemical_atoms array must be 1D"
            raise ValueError(msg)
        if raw_np.dtype == np.bool_ or not np.issubdtype(raw_np.dtype, np.integer):
            msg = "alchemical_atoms must contain non-boolean integer indices"
            raise ValueError(msg)
        raw_items: list[object] = raw_np.tolist()
    else:
        try:
            raw_items = list(alchemical_atoms)
        except TypeError as exc:
            msg = "alchemical_atoms must be an iterable of integer atom indices"
            raise TypeError(msg) from exc

    if not raw_items:
        msg = "alchemical_atoms must not be empty"
        raise ValueError(msg)

    seen: set[int] = set()
    validated: list[int] = []
    for item in raw_items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            msg = f"alchemical_atoms entries must be non-boolean integers, got {item!r}"
            raise ValueError(msg)
        index = int(item)
        if index < 0 or index >= n_atoms:
            msg = f"alchemical atom index {index} is outside [0, {n_atoms})"
            raise ValueError(msg)
        if index in seen:
            msg = f"alchemical_atoms contains duplicate atom index {index}"
            raise ValueError(msg)
        seen.add(index)
        validated.append(index)

    validated.sort()
    return tuple(validated)


def _validate_base_nonbonded(nonbonded: NonbondedPotential) -> None:
    if not isinstance(nonbonded, NonbondedPotential):
        msg = "nonbonded must be a NonbondedPotential instance"
        raise TypeError(msg)
    if nonbonded.electrostatics != "pme" or nonbonded.pme_config is None:
        msg = "alchemical PME decomposition requires NonbondedPotential with electrostatics='pme'"
        raise ValueError(msg)
    if float(nonbonded.lambda_lj) != 1.0 or float(nonbonded.lambda_electrostatics) != 1.0:
        msg = (
            "base NonbondedPotential must be unscaled "
            "(lambda_lj=1.0 and lambda_electrostatics=1.0)"
        )
        raise ValueError(msg)
    if nonbonded.has_nbfix:
        msg = "alchemical PME decomposition does not support NBFIX overrides"
        raise ValueError(msg)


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
        """Return the analytic diagonal molecular cell-strain virial tensor.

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
            Diagonal ``(3, 3)`` configurational virial tensor.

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
        diagonal = mx.diag(atomic_virial)
        ids = normalize_molecule_ids(molecule_ids, particle_count=self.n_atoms)
        if not np.array_equal(ids, np.arange(self.n_atoms, dtype=np.int32)):
            reduction = _MoleculeReduction.from_ids(ids, dtype=coords.dtype)
            centers = reduction.centers_by_atom(coords)
            diagonal = diagonal + mx.sum(forces * (centers - coords), axis=0)
        if (
            self.lj_cutoff is not None
            and not self.lj_shift
            and self.switch_distance is None
            and (
                self._tables.le_regular is not None
                or self._tables.ll_regular_lj is not None
            )
        ):
            diagonal = diagonal + _lj_cutoff_finite_strain_correction_diagonal(
                coords,
                cell=cell,
                tables=self._tables,
                cutoff=self.lj_cutoff,
                lambda_lj=self.state.lambda_lj,
                softcore_alpha=self.softcore_alpha,
                masses=masses,
                molecule_ids=ids,
            )
        return mx.diag(diagonal)


def _build_modified_nonbonded(
    base: NonbondedPotential,
    *,
    alchemical_atoms: tuple[int, ...],
    state: AlchemicalState,
) -> NonbondedPotential:
    lig_arr = np.asarray(alchemical_atoms, dtype=np.int64)
    lig_set = frozenset(alchemical_atoms)
    lam_e = state.lambda_electrostatics

    eps_mod = np.asarray(base.epsilon, dtype=np.float32).copy()
    eps_mod[lig_arr] = 0.0

    charges_f64 = np.asarray(base.charges, dtype=np.float64)
    charges_mod_f64 = charges_f64.copy()
    charges_mod_f64[lig_arr] = lam_e * charges_f64[lig_arr]
    charges_mod = charges_mod_f64.astype(np.float32)

    exc_pairs_np = np.asarray(base.exception_pairs, dtype=np.int32)
    exc_q_mod = np.asarray(base.exception_charge_products, dtype=np.float64).copy()
    exc_eps_mod = np.asarray(base.exception_epsilon, dtype=np.float32).copy()
    for idx in range(exc_pairs_np.shape[0]):
        in_i = int(exc_pairs_np[idx, 0]) in lig_set
        in_j = int(exc_pairs_np[idx, 1]) in lig_set
        if in_i and in_j:
            exc_eps_mod[idx] = 0.0
            exc_q_mod[idx] *= lam_e * lam_e
        elif in_i or in_j:
            exc_eps_mod[idx] = 0.0
            exc_q_mod[idx] *= lam_e

    pme_config = base.pme_config
    pme_plan = base.pme_plan
    if pme_config is None:
        msg = "alchemical PME decomposition requires pme_config"
        raise ValueError(msg)
    sum_f64 = float(np.sum(charges_mod.astype(np.float64), dtype=np.float64))
    sum_f32_np = float(np.sum(charges_mod, dtype=np.float32))
    sum_f32_mx = float(np.asarray(mx.sum(mx.array(charges_mod, dtype=mx.float32))))
    if (
        max(abs(sum_f64), abs(sum_f32_np), abs(sum_f32_mx)) > pme_config.charge_tolerance
        and pme_config.background_policy != "uniform_neutralizing_plasma"
    ):
        pme_config = replace(
            pme_config,
            background_policy="uniform_neutralizing_plasma",
        )
        if pme_plan is not None:
            pme_plan = pme_plan.rebuild(config=pme_config)

    return replace(
        base,
        epsilon=eps_mod,
        charges=charges_mod,
        exception_charge_products=exc_q_mod.astype(np.float32),
        exception_epsilon=exc_eps_mod,
        pme_config=pme_config,
        pme_plan=pme_plan,
    )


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

    terms = _as_force_terms(force_terms)
    nonbonded_indices = [
        idx for idx, term in enumerate(terms) if isinstance(term, NonbondedPotential)
    ]
    if len(nonbonded_indices) == 0:
        msg = "force_terms must contain a NonbondedPotential"
        raise ValueError(msg)
    if len(nonbonded_indices) > 1:
        msg = "force_terms must contain exactly one NonbondedPotential"
        raise ValueError(msg)

    nb_index = nonbonded_indices[0]
    base_nonbonded = terms[nb_index]
    assert isinstance(base_nonbonded, NonbondedPotential)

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
        state=state,
    )

    result: list[ForceTerm] = []
    for idx, term in enumerate(terms):
        if idx == nb_index:
            result.append(modified_nonbonded)
            result.append(alchemical_term)
        else:
            result.append(term)
    return result
