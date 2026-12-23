"""Periodic torsion umbrella restraints and window execution helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Literal

import mlx.core as mx
import numpy as np

from mlx_atomistic._dihedral_geometry import (
    _signed_dihedral_angle_iupac,
    dihedral_forces_from_d_energy_d_theta,
    dihedral_geometry,
    wrap_iupac_angle_mx,
)
from mlx_atomistic.constraints import DistanceConstraints
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.enhanced_sampling.cv import DihedralCV, wrap_periodic_angle
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms
from mlx_atomistic.forcefields import _explicit_intramolecular_zero_virial
from mlx_atomistic.md import (
    NVTResult,
    RuntimeReporter,
    SimulationConfig,
    Thermostat,
    simulate_nvt,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import diagonal_strain_virial

BiasForm = Literal["cosine", "harmonic"]


def _validate_vector(value: object, *, count: int, name: str, non_negative: bool) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full((count,), float(array), dtype=np.float64)
    if array.shape != (count,):
        msg = f"{name} must be scalar or have shape ({count},)"
        raise ValueError(msg)
    if not np.all(np.isfinite(array)):
        msg = f"{name} values must be finite"
        raise ValueError(msg)
    if non_negative and np.any(array < 0.0):
        msg = f"{name} values must be non-negative"
        raise ValueError(msg)
    return array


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


def evaluate_umbrella_bias_matrix(
    cv_samples: np.ndarray,
    restraints: Sequence[PeriodicTorsionBiasPotential],
    kbt: float,
) -> np.ndarray:
    """Build the reduced bias matrix ``u_kn = U_k(theta_n) / kbt`` in FP64.

    Args:
        cv_samples: Sampled CV angles in radians, shape ``(n_samples, dim)``
            or ``(n_samples,)`` when ``dim == 1``.
        restraints: Sequence of ``K`` umbrella restraints sharing the same CV
            dimension.
        kbt: Thermal energy ``k_B * T`` in the same units as the restraint
            force constants. Must be positive and finite.

    Returns:
        FP64 NumPy array of shape ``(K, n_samples)``.

    Raises:
        ValueError: If inputs are empty, non-finite, non-positive ``kbt``, or
            have mismatched dimensions.
    """

    kbt_val = float(kbt)
    if not np.isfinite(kbt_val) or kbt_val <= 0.0:
        msg = "kbt must be finite and positive"
        raise ValueError(msg)
    restraint_tuple = tuple(restraints)
    if not restraint_tuple:
        msg = "restraints must not be empty"
        raise ValueError(msg)
    for item in restraint_tuple:
        if not isinstance(item, PeriodicTorsionBiasPotential):
            msg = "every restraint must be a PeriodicTorsionBiasPotential"
            raise TypeError(msg)
    dim = restraint_tuple[0].cv.dim
    if any(item.cv.dim != dim for item in restraint_tuple):
        msg = "all restraints must share the same CV dimension"
        raise ValueError(msg)

    samples = np.asarray(cv_samples, dtype=np.float64)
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
    restraint: PeriodicTorsionBiasPotential
    cv_trajectory: np.ndarray
    bias_energy: np.ndarray
    sampled_steps: np.ndarray
    sampled_time: np.ndarray


def run_umbrella_window(
    positions: object,
    velocities: object,
    *,
    base_force_terms: ForceTerm | Sequence[ForceTerm],
    restraint: PeriodicTorsionBiasPotential,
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
        restraint: Torsion umbrella restraint added to ``base_force_terms``.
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
    """

    if not isinstance(restraint, PeriodicTorsionBiasPotential):
        msg = "restraint must be a PeriodicTorsionBiasPotential"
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
    cv_trajectory = restraint.cv.evaluate_trajectory(nvt_result.sampled_positions, cell=cell)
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
    "PeriodicTorsionBiasPotential",
    "UmbrellaWindowResult",
    "evaluate_umbrella_bias_matrix",
    "run_umbrella_window",
]
