"""Receptor-ligand COM and Boresch restraints with exact standard-state corrections."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.enhanced_sampling._restraints_helpers import (
    _analytic_restraint_virial_tensor,
    _boresch_analytical_log_integral,
    _boresch_evaluate_mx,
    _boresch_quadrature_log_integral,
    _com_radial_partition_function,
    _freeze_array,
    _prepare_restraint_batch,
    _unscaled_boresch_energy_fp64,
    _unscaled_com_energy_fp64,
    _validate_bool_flag,
    _validate_boresch_anchors,
    _validate_non_negative_float,
    _validate_positive_float,
    _validate_positive_int,
    _validate_real_float,
    _validate_restraint_masses,
    _validate_unit_interval_float,
)
from mlx_atomistic.enhanced_sampling.cv import (
    _SAFE_DISTANCE_EPS,
    _group_com,
    _validate_atom_group,
    _validate_positions_single,
    wrap_periodic_angle,
)

_MIN_BORESCH_SIN_THETA = 0.15

__all__ = [
    "COMRestraintPotential",
    "BoreschRestraintPotential",
]


@dataclass(frozen=True)
class COMRestraintPotential:
    """Receptor-ligand center-of-mass harmonic or flat-bottom restraint potential.

    Evaluates ``U(x) = lambda_restraints * 0.5 * k * max(0, |r - r0| - r_fb)^2``
    where ``r`` is the minimum-image distance between the mass-weighted centers
    of mass of ``receptor_atoms`` and ``ligand_atoms``.

    When ``cell`` is supplied, each atom group is unwrapped relative to its
    first atom via ``cell.minimum_image`` prior to mass-weighted averaging. This
    anchor-based unwrapping requires every atom in each group to lie within
    half the shortest periodic box length (``< L / 2``) of the group's first
    atom.

    Args:
        receptor_atoms: Non-empty 1D sequence of unique non-negative integer
            receptor atom indices.
        ligand_atoms: Non-empty 1D sequence of unique non-negative integer
            ligand atom indices disjoint from ``receptor_atoms``.
        masses: 1D array of finite non-negative atomic masses with length
            strictly greater than the maximum referenced atom index and
            strictly positive values on ``receptor_atoms`` and ``ligand_atoms``.
        r0: Equilibrium COM separation distance (``>= 0``). Defaults to ``0.0``.
        spring_constant: Non-negative harmonic spring constant ``k``.
        flat_bottom_radius: Non-negative flat-bottom half-width ``r_fb``.
            Defaults to ``0.0``.
        lambda_restraints: Dimensionless coupling scale in ``[0, 1]``. Defaults
            to ``1.0``.
        name: Diagnostic force-term name. Defaults to ``"com_restraint"``.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True
    supports_virial: ClassVar[bool] = True
    analytic_virial_supported: ClassVar[bool] = True

    receptor_atoms: object
    ligand_atoms: object
    masses: object
    r0: float = field(default=0.0, kw_only=True)
    spring_constant: float = field(kw_only=True)
    flat_bottom_radius: float = field(default=0.0, kw_only=True)
    lambda_restraints: float = field(default=1.0, kw_only=True)
    name: str = field(default="com_restraint", kw_only=True)

    _receptor_atoms_np: np.ndarray = field(init=False, repr=False, compare=False)
    _ligand_atoms_np: np.ndarray = field(init=False, repr=False, compare=False)
    _weights_rec_np: np.ndarray = field(init=False, repr=False, compare=False)
    _weights_lig_np: np.ndarray = field(init=False, repr=False, compare=False)
    _weights_rec: mx.array = field(init=False, repr=False, compare=False)
    _weights_lig: mx.array = field(init=False, repr=False, compare=False)
    _active_atoms_np: np.ndarray = field(init=False, repr=False, compare=False)
    _term_indices_mx: mx.array = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        rec_np = _validate_atom_group(self.receptor_atoms, name="receptor_atoms")
        lig_np = _validate_atom_group(self.ligand_atoms, name="ligand_atoms")
        if set(rec_np.tolist()) & set(lig_np.tolist()):
            msg = "receptor_atoms and ligand_atoms must be disjoint"
            raise ValueError(msg)
        masses_np, w_rec_np, w_lig_np = _validate_restraint_masses(
            self.masses,
            receptor_atoms=rec_np,
            ligand_atoms=lig_np,
        )
        r0_val = _validate_non_negative_float(self.r0, name="r0")
        k_val = _validate_non_negative_float(self.spring_constant, name="spring_constant")
        fb_val = _validate_non_negative_float(self.flat_bottom_radius, name="flat_bottom_radius")
        lam_val = _validate_unit_interval_float(self.lambda_restraints, name="lambda_restraints")

        active_np = np.asarray(
            sorted(set(rec_np.tolist()) | set(lig_np.tolist())),
            dtype=np.int32,
        )
        object.__setattr__(self, "receptor_atoms", mx.array(rec_np, dtype=mx.int32))
        object.__setattr__(self, "ligand_atoms", mx.array(lig_np, dtype=mx.int32))
        object.__setattr__(self, "masses", as_mx_array(masses_np.astype(np.float32)))
        object.__setattr__(self, "r0", r0_val)
        object.__setattr__(self, "spring_constant", k_val)
        object.__setattr__(self, "flat_bottom_radius", fb_val)
        object.__setattr__(self, "lambda_restraints", lam_val)
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "_receptor_atoms_np", _freeze_array(rec_np, dtype=np.int32))
        object.__setattr__(self, "_ligand_atoms_np", _freeze_array(lig_np, dtype=np.int32))
        object.__setattr__(self, "_weights_rec_np", _freeze_array(w_rec_np, dtype=np.float64))
        object.__setattr__(self, "_weights_lig_np", _freeze_array(w_lig_np, dtype=np.float64))
        object.__setattr__(self, "_weights_rec", as_mx_array(w_rec_np.astype(np.float32)))
        object.__setattr__(self, "_weights_lig", as_mx_array(w_lig_np.astype(np.float32)))
        object.__setattr__(self, "_active_atoms_np", _freeze_array(active_np, dtype=np.int32))
        object.__setattr__(self, "_term_indices_mx", mx.array(active_np[None, :], dtype=mx.int32))
        object.__setattr__(self, "_max_atom_index", int(active_np[-1]))

    def _evaluate(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        coords = _validate_positions_single(positions, max_atom_index=self._max_atom_index)
        com_rec = _group_com(coords, self.receptor_atoms, self._weights_rec, cell)
        com_lig = _group_com(coords, self.ligand_atoms, self._weights_lig, cell)
        dr = com_lig - com_rec
        if cell is not None:
            dr = cell.minimum_image(dr)
        dist = mx.sqrt(mx.sum(dr * dr) + _SAFE_DISTANCE_EPS)
        delta = dist - mx.array(self.r0, dtype=coords.dtype)
        r_fb = mx.array(self.flat_bottom_radius, dtype=coords.dtype)
        zero = mx.array(0.0, dtype=coords.dtype)
        signed_excess = mx.where(
            delta > r_fb,
            delta - r_fb,
            mx.where(delta < -r_fb, delta + r_fb, zero),
        )
        k_eff = mx.array(self.lambda_restraints * self.spring_constant, dtype=coords.dtype)
        energy = 0.5 * k_eff * signed_excess * signed_excess
        d_energy_d_r = k_eff * signed_excess
        f_com_lig = (-d_energy_d_r / dist) * dr
        forces = (
            mx.zeros_like(coords)
            .at[self.ligand_atoms]
            .add(self._weights_lig[:, None] * f_com_lig[None, :])
            .at[self.receptor_atoms]
            .add(self._weights_rec[:, None] * (-f_com_lig)[None, :])
        )
        virial = dr[:, None] * f_com_lig[None, :]
        return energy, forces, virial

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the scalar scaled COM restraint potential energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for anchor-unwrapped COM and
                minimum-image separation. Defaults to ``None``.

        Returns:
            Scalar restraint energy in active energy units.
        """

        energy, _, _ = self._evaluate(positions, cell)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return scalar COM restraint energy and analytic per-atom forces.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for anchor-unwrapped COM and
                minimum-image separation. Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces)`` with scalar energy and forces of shape
            ``(n_atoms, 3)``.
        """

        del pairs
        energy, forces, _ = self._evaluate(positions, cell)
        return energy, forces

    def energy_forces_virial(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return scalar energy, forces, and the full ``(3, 3)`` atomic virial.

        The virial tensor satisfies ``W[a, b] = -dU / d(strain[a, b])`` under
        homogeneous deformation ``positions -> positions @ (I + strain)`` and
        ``cell.matrix -> cell.matrix @ (I + strain)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for anchor-unwrapped COM and
                minimum-image separation. Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces, virial)`` with scalar energy, per-atom
            forces of shape ``(n_atoms, 3)``, and virial tensor of shape
            ``(3, 3)``.
        """

        del pairs
        return self._evaluate(positions, cell)

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        """Return the PBC-safe analytic configurational virial tensor.

        When ``molecule_ids`` places all receptor and ligand atoms inside a
        single molecule, returns an exact zero ``(3, 3)`` tensor. Otherwise
        subtracts anchor-unwrapped intramolecular virials for every active
        molecule. Returns a diagonal ``(3, 3)`` tensor for orthorhombic cells
        and the full ``(3, 3)`` tensor for triclinic cells.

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
            ``(3, 3)`` configurational virial tensor.

        Raises:
            ValueError: If ``positions``, ``masses``, or ``molecule_ids`` have
                invalid shapes or out-of-range atom indices.
        """

        del pairs
        return _analytic_restraint_virial_tensor(
            positions,
            cell=cell,
            masses=masses,
            molecule_ids=molecule_ids,
            max_atom_index=self._max_atom_index,
            term_indices_mx=self._term_indices_mx,
            active_atoms_np=self._active_atoms_np,
            evaluate_fn=self._evaluate,
        )

    def unscaled_energy_fp64(
        self,
        positions_batch: np.ndarray | mx.array,
        cells: Cell | Sequence[Cell] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate unscaled (``lambda_restraints = 1``) COM energies in FP64.

        Supports both orthorhombic and triclinic periodic cells via exact FP64
        minimum-image unwrapping and separation.

        Args:
            positions_batch: Coordinates of shape ``(n_frames, n_atoms, 3)`` or
                a single frame of shape ``(n_atoms, 3)``.
            cells: Optional periodic box specification: ``None``, a single
                `Cell`, a sequence of ``n_frames`` `Cell` instances, or a
                numeric array of shape ``(3,)``, ``(3, 3)``, ``(n_frames, 3)``,
                or ``(n_frames, 3, 3)``. When ``n_frames == 3``, a raw
                ``(3, 3)`` array is rejected as ambiguous and callers must pass
                a `Cell`, a ``Sequence[Cell]``, or an explicit ``(3, 3, 3)``
                array. Defaults to ``None``.

        Returns:
            FP64 NumPy array of unscaled restraint energies with shape
            ``(n_frames,)`` (or ``(1,)`` for a single 2D frame).

        Raises:
            TypeError: If ``cells`` has an unsupported container type.
            ValueError: If coordinate shapes, atom counts, or cell matrices are
                invalid or non-finite.
            MemoryError: If shared compute admission refuses the workspace.
        """

        coords, cell_mats = _prepare_restraint_batch(
            positions_batch,
            cells,
            max_atom_index=self._max_atom_index,
            n_selected=max(len(self._receptor_atoms_np), len(self._ligand_atoms_np)),
        )
        return self._prepared_energy_fp64(coords, cell_mats)

    def _prepared_energy_fp64(
        self, coords: np.ndarray, cell_mats: np.ndarray | None
    ) -> np.ndarray:
        return _unscaled_com_energy_fp64(
            coords,
            cell_mats,
            receptor_atoms_np=self._receptor_atoms_np,
            ligand_atoms_np=self._ligand_atoms_np,
            weights_rec_np=self._weights_rec_np,
            weights_lig_np=self._weights_lig_np,
            r0=self.r0,
            flat_bottom_radius=self.flat_bottom_radius,
            spring_constant=self.spring_constant,
        )

    def standard_state_correction(
        self,
        kbt: float,
        standard_volume_angstrom3: float = 1660.539067,
    ) -> float:
        """Compute the exact standard-state restraint release free energy.

        Evaluates ``Z_r = integral_0^inf 4 * pi * r^2 * exp(-U_unscaled(r) / kbt) dr``
        in FP64 using exact flat-bottom shell volume plus adaptive quadrature
        around the harmonic peak, and returns:

            DeltaG_rest_off = -kbt * ln(V0 / Z_r)

        Releasing the decoupled ligand into the standard volume ``V0`` gives
        a negative free energy for a tight restraint (``Z_r < V0``) and a
        positive one when ``Z_r > V0``. Pass this value unchanged as
        ``restraint_correction_kj_mol`` to `assemble_abfe_cycle`, which
        subtracts it when computing the binding free energy.

        Args:
            kbt: Thermal energy ``k_B * T`` in the same energy units as
                ``spring_constant``. Must be finite and strictly positive.
            standard_volume_angstrom3: Standard volume ``V0`` in Å³ per molecule.
                Defaults to ``1660.539067`` for 1 M.

        Returns:
            Release free energy ``DeltaG_rest_off`` in the units of ``kbt``.

        Raises:
            ValueError: If ``kbt <= 0``, ``standard_volume_angstrom3 <= 0``,
                any parameter is non-finite or boolean, or
                ``spring_constant == 0.0``.
        """

        kbt_val = _validate_positive_float(kbt, name="kbt")
        v0_val = _validate_positive_float(
            standard_volume_angstrom3,
            name="standard_volume_angstrom3",
        )
        if self.spring_constant <= 0.0:
            msg = "standard_state_correction requires spring_constant > 0"
            raise ValueError(msg)
        z_r = _com_radial_partition_function(
            self.r0,
            self.flat_bottom_radius,
            self.spring_constant,
            kbt_val,
        )
        return float(-kbt_val * math.log(v0_val / z_r))


@dataclass(frozen=True)
class BoreschRestraintPotential:
    """Six-DOF Boresch et al. (2003) receptor-ligand orientational restraint.

    Restrains one bond distance ``r = d(P3, L1)``, two bond angles
    ``theta_A = angle(P2, P3, L1)`` and ``theta_B = angle(P3, L1, L2)``, and
    three wrapped IUPAC/OpenMM dihedrals ``phi_A = dihedral(P1, P2, P3, L1)``,
    ``phi_B = dihedral(P2, P3, L1, L2)``, and
    ``phi_C = dihedral(P3, L1, L2, L3)`` using six distinct anchor atoms
    ``(P1, P2, P3, L1, L2, L3)``.

    Args:
        anchor_atoms: Six distinct non-negative integer atom indices
            ``(P1, P2, P3, L1, L2, L3)``.
        r0: Equilibrium distance ``d(P3, L1)`` in Angstrom (strictly positive).
        theta_a0: Equilibrium angle ``angle(P2, P3, L1)`` in radians, with
            ``0 < theta_a0 < pi`` and collinearity guard ``sin(theta_a0) > 0.15``.
        theta_b0: Equilibrium angle ``angle(P3, L1, L2)`` in radians, with
            ``0 < theta_b0 < pi`` and collinearity guard ``sin(theta_b0) > 0.15``.
        phi_a0: Equilibrium dihedral ``phi_A`` in radians (wrapped to ``[-pi, pi)``).
        phi_b0: Equilibrium dihedral ``phi_B`` in radians (wrapped to ``[-pi, pi)``).
        phi_c0: Equilibrium dihedral ``phi_C`` in radians (wrapped to ``[-pi, pi)``).
        k_r: Non-negative distance spring constant.
        k_theta_a: Non-negative angle spring constant for ``theta_A``.
        k_theta_b: Non-negative angle spring constant for ``theta_B``.
        k_phi_a: Non-negative torsion spring constant for ``phi_A``.
        k_phi_b: Non-negative torsion spring constant for ``phi_B``.
        k_phi_c: Non-negative torsion spring constant for ``phi_C``.
        lambda_restraints: Dimensionless coupling scale in ``[0, 1]``. Defaults
            to ``1.0``.
        name: Diagnostic force-term name. Defaults to ``"boresch_restraint"``.
    """

    uses_neighbor_list: ClassVar[bool] = False
    _neighbor_tile_diagnostic_policy: ClassVar[str] = "ignore"
    supports_compile: ClassVar[bool] = True
    supports_virial: ClassVar[bool] = True
    analytic_virial_supported: ClassVar[bool] = True

    anchor_atoms: tuple[int, int, int, int, int, int]
    r0: float = field(kw_only=True)
    theta_a0: float = field(kw_only=True)
    theta_b0: float = field(kw_only=True)
    phi_a0: float = field(kw_only=True)
    phi_b0: float = field(kw_only=True)
    phi_c0: float = field(kw_only=True)
    k_r: float = field(kw_only=True)
    k_theta_a: float = field(kw_only=True)
    k_theta_b: float = field(kw_only=True)
    k_phi_a: float = field(kw_only=True)
    k_phi_b: float = field(kw_only=True)
    k_phi_c: float = field(kw_only=True)
    lambda_restraints: float = field(default=1.0, kw_only=True)
    name: str = field(default="boresch_restraint", kw_only=True)

    _active_atoms_np: np.ndarray = field(init=False, repr=False, compare=False)
    _term_indices_mx: mx.array = field(init=False, repr=False, compare=False)
    _dihedral_atoms_mx: mx.array = field(init=False, repr=False, compare=False)
    _phi0_mx: mx.array = field(init=False, repr=False, compare=False)
    _k_phi_mx: mx.array = field(init=False, repr=False, compare=False)
    _max_atom_index: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        anchors = _validate_boresch_anchors(self.anchor_atoms)
        r0_val = _validate_positive_float(self.r0, name="r0")
        theta_a0_val = _validate_real_float(self.theta_a0, name="theta_a0")
        theta_b0_val = _validate_real_float(self.theta_b0, name="theta_b0")
        for angle_name, angle_val in (
            ("theta_a0", theta_a0_val),
            ("theta_b0", theta_b0_val),
        ):
            if not (0.0 < angle_val < math.pi):
                msg = f"{angle_name} must lie strictly in (0, pi), got {angle_val!r}"
                raise ValueError(msg)
            if math.sin(angle_val) <= _MIN_BORESCH_SIN_THETA:
                msg = (
                    f"{angle_name} violates collinearity guard: "
                    f"sin({angle_name}) must be > {_MIN_BORESCH_SIN_THETA}, "
                    f"got {math.sin(angle_val):.6f}"
                )
                raise ValueError(msg)

        phi_a0_val = float(wrap_periodic_angle(_validate_real_float(self.phi_a0, name="phi_a0")))
        phi_b0_val = float(wrap_periodic_angle(_validate_real_float(self.phi_b0, name="phi_b0")))
        phi_c0_val = float(wrap_periodic_angle(_validate_real_float(self.phi_c0, name="phi_c0")))

        k_r_val = _validate_non_negative_float(self.k_r, name="k_r")
        k_tha_val = _validate_non_negative_float(self.k_theta_a, name="k_theta_a")
        k_thb_val = _validate_non_negative_float(self.k_theta_b, name="k_theta_b")
        k_pha_val = _validate_non_negative_float(self.k_phi_a, name="k_phi_a")
        k_phb_val = _validate_non_negative_float(self.k_phi_b, name="k_phi_b")
        k_phc_val = _validate_non_negative_float(self.k_phi_c, name="k_phi_c")
        lam_val = _validate_unit_interval_float(self.lambda_restraints, name="lambda_restraints")

        p1, p2, p3, l1, l2, l3 = anchors
        active_np = np.asarray(sorted(anchors), dtype=np.int32)
        dihedral_atoms_np = np.asarray(
            [
                [p1, p2, p3, l1],
                [p2, p3, l1, l2],
                [p3, l1, l2, l3],
            ],
            dtype=np.int32,
        )

        object.__setattr__(self, "anchor_atoms", anchors)
        object.__setattr__(self, "r0", r0_val)
        object.__setattr__(self, "theta_a0", theta_a0_val)
        object.__setattr__(self, "theta_b0", theta_b0_val)
        object.__setattr__(self, "phi_a0", phi_a0_val)
        object.__setattr__(self, "phi_b0", phi_b0_val)
        object.__setattr__(self, "phi_c0", phi_c0_val)
        object.__setattr__(self, "k_r", k_r_val)
        object.__setattr__(self, "k_theta_a", k_tha_val)
        object.__setattr__(self, "k_theta_b", k_thb_val)
        object.__setattr__(self, "k_phi_a", k_pha_val)
        object.__setattr__(self, "k_phi_b", k_phb_val)
        object.__setattr__(self, "k_phi_c", k_phc_val)
        object.__setattr__(self, "lambda_restraints", lam_val)
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "_active_atoms_np", _freeze_array(active_np, dtype=np.int32))
        object.__setattr__(self, "_term_indices_mx", mx.array([list(anchors)], dtype=mx.int32))
        object.__setattr__(self, "_dihedral_atoms_mx", mx.array(dihedral_atoms_np, dtype=mx.int32))
        object.__setattr__(
            self,
            "_phi0_mx",
            mx.array([phi_a0_val, phi_b0_val, phi_c0_val], dtype=mx.float32),
        )
        object.__setattr__(
            self,
            "_k_phi_mx",
            mx.array([k_pha_val, k_phb_val, k_phc_val], dtype=mx.float32),
        )
        object.__setattr__(self, "_max_atom_index", int(active_np[-1]))

    def _evaluate(
        self,
        positions: mx.array,
        cell: Cell | None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        coords = _validate_positions_single(positions, max_atom_index=self._max_atom_index)
        return _boresch_evaluate_mx(
            coords,
            cell,
            anchor_atoms=self.anchor_atoms,
            dihedral_atoms_mx=self._dihedral_atoms_mx,
            phi0_mx=self._phi0_mx,
            k_phi_mx=self._k_phi_mx,
            r0=self.r0,
            theta_a0=self.theta_a0,
            theta_b0=self.theta_b0,
            k_r=self.k_r,
            k_theta_a=self.k_theta_a,
            k_theta_b=self.k_theta_b,
            lambda_restraints=self.lambda_restraints,
            safe_distance_eps=_SAFE_DISTANCE_EPS,
        )

    def potential_energy(
        self,
        positions: mx.array,
        cell: Cell | None = None,
    ) -> mx.array:
        """Return the scalar scaled 6-DOF Boresch restraint potential energy.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image bond, angle, and
                torsion displacements. Defaults to ``None``.

        Returns:
            Scalar restraint energy in active energy units.
        """

        energy, _, _ = self._evaluate(positions, cell)
        return energy

    def energy_forces(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return scalar Boresch restraint energy and analytic per-atom forces.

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
        energy, forces, _ = self._evaluate(positions, cell)
        return energy, forces

    def energy_forces_virial(
        self,
        positions: mx.array,
        cell: Cell | None = None,
        pairs: object | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Return scalar energy, forces, and the full ``(3, 3)`` atomic virial.

        The virial tensor satisfies ``W[a, b] = -dU / d(strain[a, b])`` under
        homogeneous deformation ``positions -> positions @ (I + strain)`` and
        ``cell.matrix -> cell.matrix @ (I + strain)``.

        Args:
            positions: Atomic coordinates, shape ``(n_atoms, 3)``.
            cell: Optional periodic cell for minimum-image displacements.
                Defaults to ``None``.
            pairs: Ignored. Accepted for ``ForceTerm`` interface uniformity.
                Defaults to ``None``.

        Returns:
            Tuple ``(energy, forces, virial)`` with scalar energy, per-atom
            forces of shape ``(n_atoms, 3)``, and atomic virial tensor of shape
            ``(3, 3)``.
        """

        del pairs
        return self._evaluate(positions, cell)

    def analytic_virial_tensor(
        self,
        positions: mx.array,
        *,
        cell: Cell,
        pairs: object | None = None,
        masses: mx.array | None = None,
        molecule_ids: object | None = None,
    ) -> mx.array:
        """Return the PBC-safe analytic configurational virial tensor.

        When ``molecule_ids`` places all six anchor atoms inside a single
        molecule, returns an exact zero ``(3, 3)`` tensor. Otherwise subtracts
        anchor-unwrapped intramolecular virials for every active molecule.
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
            ``(3, 3)`` configurational virial tensor.

        Raises:
            ValueError: If ``positions``, ``masses``, or ``molecule_ids`` have
                invalid shapes or out-of-range atom indices.
        """

        del pairs
        return _analytic_restraint_virial_tensor(
            positions,
            cell=cell,
            masses=masses,
            molecule_ids=molecule_ids,
            max_atom_index=self._max_atom_index,
            term_indices_mx=self._term_indices_mx,
            active_atoms_np=self._active_atoms_np,
            evaluate_fn=self._evaluate,
        )

    def unscaled_energy_fp64(
        self,
        positions_batch: np.ndarray | mx.array,
        cells: Cell | Sequence[Cell] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate unscaled (``lambda_restraints = 1``) Boresch energies in FP64.

        Supports both orthorhombic and triclinic periodic cells via exact FP64
        minimum-image displacements.

        Args:
            positions_batch: Coordinates of shape ``(n_frames, n_atoms, 3)`` or
                a single frame of shape ``(n_atoms, 3)``.
            cells: Optional periodic box specification: ``None``, a single
                `Cell`, a sequence of ``n_frames`` `Cell` instances, or a
                numeric array of shape ``(3,)``, ``(3, 3)``, ``(n_frames, 3)``,
                or ``(n_frames, 3, 3)``. When ``n_frames == 3``, a raw
                ``(3, 3)`` array is rejected as ambiguous and callers must pass
                a `Cell`, a ``Sequence[Cell]``, or an explicit ``(3, 3, 3)``
                array. Defaults to ``None``.

        Returns:
            FP64 NumPy array of unscaled restraint energies with shape
            ``(n_frames,)`` (or ``(1,)`` for a single 2D frame).

        Raises:
            TypeError: If ``cells`` has an unsupported container type.
            ValueError: If coordinate shapes, atom counts, or cell matrices are
                invalid or non-finite.
            MemoryError: If shared compute admission refuses the workspace.
        """

        coords, cell_mats = _prepare_restraint_batch(
            positions_batch,
            cells,
            max_atom_index=self._max_atom_index,
            n_selected=len(self.anchor_atoms),
        )
        return self._prepared_energy_fp64(coords, cell_mats)

    def _prepared_energy_fp64(
        self, coords: np.ndarray, cell_mats: np.ndarray | None
    ) -> np.ndarray:
        return _unscaled_boresch_energy_fp64(
            coords,
            cell_mats,
            anchor_atoms=self.anchor_atoms,
            r0=self.r0,
            theta_a0=self.theta_a0,
            theta_b0=self.theta_b0,
            phi_a0=self.phi_a0,
            phi_b0=self.phi_b0,
            phi_c0=self.phi_c0,
            k_r=self.k_r,
            k_theta_a=self.k_theta_a,
            k_theta_b=self.k_theta_b,
            k_phi_a=self.k_phi_a,
            k_phi_b=self.k_phi_b,
            k_phi_c=self.k_phi_c,
        )

    def standard_state_correction(
        self,
        kbt: float,
        standard_volume_angstrom3: float = 1660.539067,
        symmetry_number: int = 1,
        analytical: bool = False,
    ) -> float:
        """Compute the standard-state Boresch restraint release free energy.

        By default (``analytical=False``), evaluates the exact 6D configuration
        integral ``I_6 = I_r * I_theta_A * I_theta_B * I_phi_A * I_phi_B * I_phi_C``
        via adaptive FP64 1D quadrature with peak-centered breakpoints. When
        ``analytical=True``, uses the stiff-spring harmonic approximation of
        Boresch et al. (2003) Eq. (32). Returns:

            DeltaG_rest_off = -kbt * ln((8 * pi^2 * V0) / (symmetry_number * I_6))

        Release gives the decoupled ligand the standard volume ``V0`` and
        the full ``8 * pi^2`` orientational space. The free energy is negative
        for a tight restraint and can be positive for a loose one. Pass it
        unchanged as ``restraint_correction_kj_mol`` to `assemble_abfe_cycle`,
        which subtracts it when computing the binding free energy.

        Use ``symmetry_number=1`` if all equivalent orientations contributed.
        If the restrained calculation included only one of ``n`` equivalent,
        nonoverlapping poses, use ``symmetry_number=n`` to lower the binding
        free energy by ``RT ln(n)``. Apply this correction only once. The
        rotational symmetry number in a free molecule's partition function
        cannot tell you which poses contributed.

        Args:
            kbt: Thermal energy ``k_B * T`` in the same energy units as the
                spring constants. Must be finite and strictly positive.
            standard_volume_angstrom3: Standard volume ``V0`` in Å³ per molecule.
                Defaults to ``1660.539067`` for 1 M.
            symmetry_number: Positive integer multiplier for equivalent
                orientations omitted from the restrained calculation.
                Defaults to ``1``.
            analytical: If ``True``, use Boresch et al. (2003) Eq. (32)
                instead of exact 1D numerical quadrature. Requires all six
                force constants to be strictly positive. Defaults to ``False``.

        Returns:
            Release free energy ``DeltaG_rest_off`` in the units of ``kbt``.

        Raises:
            TypeError: If ``analytical`` is not a boolean.
            ValueError: If ``kbt <= 0``, ``standard_volume_angstrom3 <= 0``,
                ``symmetry_number < 1``, ``k_r == 0.0``, or (when
                ``analytical=True``) any angular or torsion spring constant is
                zero.
        """

        kbt_val = _validate_positive_float(kbt, name="kbt")
        v0_val = _validate_positive_float(
            standard_volume_angstrom3,
            name="standard_volume_angstrom3",
        )
        sigma_val = _validate_positive_int(symmetry_number, name="symmetry_number")
        use_analytical = _validate_bool_flag(analytical, name="analytical")
        if self.k_r <= 0.0:
            msg = "standard_state_correction requires k_r > 0"
            raise ValueError(msg)

        if use_analytical:
            log_i6 = _boresch_analytical_log_integral(
                r0=self.r0,
                theta_a0=self.theta_a0,
                theta_b0=self.theta_b0,
                k_r=self.k_r,
                k_theta_a=self.k_theta_a,
                k_theta_b=self.k_theta_b,
                k_phi_a=self.k_phi_a,
                k_phi_b=self.k_phi_b,
                k_phi_c=self.k_phi_c,
                kbt=kbt_val,
            )
        else:
            log_i6 = _boresch_quadrature_log_integral(
                r0=self.r0,
                theta_a0=self.theta_a0,
                theta_b0=self.theta_b0,
                k_r=self.k_r,
                k_theta_a=self.k_theta_a,
                k_theta_b=self.k_theta_b,
                k_phi_a=self.k_phi_a,
                k_phi_b=self.k_phi_b,
                k_phi_c=self.k_phi_c,
                kbt=kbt_val,
            )

        log_standard = math.log(8.0 * math.pi * math.pi * v0_val) - math.log(float(sigma_val))
        return float(-kbt_val * (log_standard - log_i6))
