"""Harmonic vibrations, torsional inertia and external rotation of a free molecule."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = [
    "HarmonicModes",
    "NumericalHessian",
    "RigidRotorThermal",
    "compute_harmonic_modes",
    "compute_numerical_hessian",
    "compute_rigid_rotor_thermal",
    "compute_torsional_inertia",
]

# The same values as in the periodic phonons, which this module does not import.
_ELECTRON_MASSES_PER_U = 1822.888486209
_WAVENUMBER_PER_HARTREE = 219474.6313632
# Wavenumber in 1/cm of a curvature of 1 hartree/(bohr**2 u).
_WAVENUMBER_CM1 = _WAVENUMBER_PER_HARTREE / math.sqrt(_ELECTRON_MASSES_PER_U)
# hbar**2 / (2 kB) for a moment of inertia in Da Angstrom**2, in K. One mole of daltons has a
# mass of 1 g, as elsewhere in this package.
_KELVIN_DA_ANGSTROM2 = (
    0.5e20 * (6.62607015e-34 / (2.0 * math.pi) * 6.02214076e23) ** 2 / BOLTZMANN_CONSTANT_KJ_MOL_K
)

# Largest accepted difference between the two halves of a Hessian, relative to its largest
# element. Differences of gradients reach about 1e-6.
_MAX_ASYMMETRY = 1e-4
# A molecule counts as linear if its smallest moment of inertia is at most this fraction of the
# largest. The atoms are then within about 1e-4 of the length of the molecule from the axis.
_LINEAR_MOMENT = 1e-8
# Largest accepted rounding error of a displacement, relative to the step. The derivatives have
# the same relative error.
_MAX_STEP_ERROR = 1e-6
# A tangent holds internal motion if more than this fraction of its length remains without the
# rigid motion. The projection leaves up to about 2e-12 for a molecule that is barely not linear.
_MIN_INTERNAL = 1e-11
# The same fraction for rounded coordinates, per distance from the origin in units of the size of
# the molecule. Rounding leaves up to about one epsilon, and more if the molecule is narrow.
_COORDINATE_ROUNDING = 8.0 * np.finfo(np.float64).eps
# NumPy reads a transposed matrix through a buffer of up to 64 KiB.
_SMALL_ARRAYS = 98_304


@dataclass(frozen=True)
class _ModeSource:
    """Immutable source identity and masses bound to a computed `HarmonicModes`."""

    symbols: tuple[str, ...]
    positions_bohr: np.ndarray
    charge: int
    spin: int
    masses_u: np.ndarray


@dataclass(frozen=True)
class HarmonicModes:
    """Harmonic vibrations of a free molecule. All arrays are read-only and use float64.

    Attributes:
        wavenumbers_cm1: Wavenumbers in 1/cm in ascending order, with shape
            ``(n_modes,)``. A negative value ``-w`` stands for the imaginary
            wavenumber ``i w`` of a direction in which the energy curves down.
        modes: Cartesian displacements with shape ``(n_modes, n_atoms, 3)`` in
            ``u**-0.5``. They are orthonormal in the metric of the masses:
            ``sum(masses_u[:, None] * modes[p] * modes[q])`` is 1 for ``p == q``
            and 0 otherwise. The sign of a mode is arbitrary, and so is the choice
            of modes that share a wavenumber.
        rigid_directions: Number of removed directions: three translations and
            three rotations, two for a linear molecule or none for an atom.
        rigid_residual_cm1: Largest force response of the Hessian to a removed
            direction, as a wavenumber. It vanishes for the exact Hessian of a
            free molecule at a stationary point. Differences of gradients leave a
            few 1/cm, and a larger value shows what the projection has hidden.
        hessian_asymmetry: Largest element of ``abs(H - H.T)`` in hartree/bohr**2,
            before the two halves were averaged.
    """

    wavenumbers_cm1: np.ndarray
    modes: np.ndarray
    rigid_directions: int
    rigid_residual_cm1: float
    hessian_asymmetry: float
    _source: _ModeSource | None = field(default=None, init=False, repr=False, compare=False)

    def tangent_weights(self, system: MolecularSystem, tangent: np.ndarray) -> np.ndarray:
        """Project one Cartesian tangent onto the harmonic modes at their geometry.

        With ``M`` the diagonal mass matrix from `compute_harmonic_modes`, this method
        removes whole-molecule translations and rotations from ``sqrt(M) tangent``,
        normalizes the remaining internal direction ``q``, and returns the squared
        projection ``(sum(sqrt(M) * mode * q))**2`` for each mode in the original
        wavenumber order, including soft and imaginary modes.

        Compose with `rotate_to_dihedral` at the returned geometry::

            turned, tangent = rotate_to_dihedral(peroxide, (0, 1, 2, 3), [3], math.radians(120.0))
            modes = compute_harmonic_modes(
                turned,
                masses_u=[1.00782503, 15.99491462, 15.99491462, 1.00782503],
                hessian=hessian,
            )
            weights = modes.tangent_weights(turned, tangent)

        **What it describes.** Projection measures the alignment of one proposed motion
        with the harmonic eigenvectors at a single geometry. It cannot assign a hindered
        rotor or correct vibrational entropy. Never infer a rotational barrier, a
        mode-replacement threshold or a conformer population from these weights.

        Args:
            system: Molecule matching the geometry, atom order, charge and spin used to
                compute these modes.
            tangent: Real finite Cartesian derivative of shape ``(n_atoms, 3)`` in bohr
                per unit coordinate, paired with the geometry and atom order of
                ``system``.

        Returns:
            Read-only float64 array of shape ``(n_modes,)`` with the squared projections
            in the original wavenumber order. Weights are not renormalized after
            projection.

        Raises:
            TypeError: If ``system`` is not a `MolecularSystem`, ``tangent`` is not a
                real NumPy array, or ``tangent`` contains non-numeric or boolean values.
            ValueError: If this `HarmonicModes` was not returned by
                `compute_harmonic_modes`, ``system`` does not match the source molecule,
                the molecule is a single atom, ``tangent`` has the wrong shape, contains
                non-finite values, overflows float64, or has no resolved internal motion.
            MemoryError: If the shared memory budget refuses the workspace before
                converting ``tangent``.
        """

        _require_molecule(system)
        if not isinstance(tangent, np.ndarray):
            raise TypeError("tangent must be a NumPy array")
        source = self._source
        if source is None:
            raise ValueError(
                "tangent_weights requires a HarmonicModes returned by compute_harmonic_modes"
            )
        if (
            system.symbols != source.symbols
            or system.charge != source.charge
            or system.spin != source.spin
            or not np.array_equal(system.positions_bohr, source.positions_bohr)
        ):
            raise ValueError(
                "system must match the geometry, atom order, charge and spin used to compute "
                "the modes"
            )
        n_atoms = system.n_atoms
        if tangent.shape != (n_atoms, 3):
            raise ValueError(f"tangent must have shape {(n_atoms, 3)}, got {tangent.shape}")
        n_modes = self.modes.shape[0]
        if n_atoms < 2 or n_modes == 0:
            raise ValueError(
                "system must have at least two atoms, because one atom has no internal motion"
            )
        # The rigid directions, their parts, the weighted tangent and the output weights.
        _admission.admit(additional_bytes=640 * n_atoms + 16 * n_modes + _SMALL_ARRAYS)
        velocity = _real_array(tangent, (n_atoms, 3), "tangent")

        internal, rest, _ = _internal_tangent(
            system.positions_bohr,
            velocity,
            source.masses_u,
            allow_linear=True,
            overflow_message="the mass-weighted tangent exceeds the range of float64",
        )
        with np.errstate(over="ignore", invalid="ignore"):
            internal /= rest
            scaled_view = internal.reshape(n_atoms, 3)
            scaled_view *= np.sqrt(source.masses_u)[:, None]
            weights = self.modes.reshape(n_modes, 3 * n_atoms) @ internal
            weights *= weights
        if not (np.isfinite(np.min(weights)) and np.isfinite(np.max(weights))):
            raise ValueError("the tangent weights exceed the range of float64")
        weights.setflags(write=False)
        return weights


@dataclass(frozen=True)
class NumericalHessian:
    """Second derivatives from differences of gradients.

    Attributes:
        hessian: Read-only float64 array with shape ``(3 n_atoms, 3 n_atoms)`` in
            hartree/bohr**2. Row ``3 i + a`` is the change of the gradient when
            atom ``i`` moves along axis ``a``. The two halves are not averaged.
        asymmetry: Largest element of ``abs(hessian - hessian.T)``. It estimates
            the error of the differences.
        energy: Energy of the undisplaced molecule in hartree.
        gradient_max: Largest absolute component of its gradient in hartree/bohr.
            The harmonic picture needs a stationary point, where it vanishes.
        step_bohr: Displacement to either side in bohr.
    """

    hessian: np.ndarray
    asymmetry: float
    energy: float
    gradient_max: float
    step_bohr: float


@dataclass(frozen=True)
class RigidRotorThermal:
    """Classical rotation of a free molecule at one temperature.

    Attributes:
        temperature_k: Absolute temperature in K.
        symmetry_number: Symmetry number that the caller supplied.
        rotational_temperatures_k: ``hbar**2 / (2 I kB)`` in K for each principal axis
            with a moment of inertia ``I``, from the largest to the smallest. There are
            three, or two for a linear molecule.
        log_partition_function: Natural logarithm of the partition function.
        internal_energy_kj_mol: Rotational energy U.
        helmholtz_energy_kj_mol: Free energy F = U - T S.
        entropy_kj_mol_k: Rotational entropy S in kJ/(mol K).
        heat_capacity_kj_mol_k: Heat capacity at constant volume in kJ/(mol K).
    """

    temperature_k: float
    symmetry_number: int
    rotational_temperatures_k: tuple[float, ...]
    log_partition_function: float
    internal_energy_kj_mol: float
    helmholtz_energy_kj_mol: float
    entropy_kj_mol_k: float
    heat_capacity_kj_mol_k: float


def _require_molecule(system: MolecularSystem) -> None:
    if not isinstance(system, MolecularSystem):
        raise TypeError(f"system must be a MolecularSystem, got {type(system).__name__}")


def _real_array(value: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    """Return finite real values in float64, without a copy if they already are."""

    raw = np.asarray(value)
    # NumPy turns a truth value among numbers into 0 or 1.
    has_flags = not hasattr(value, "dtype") and any(
        isinstance(item, (bool, np.bool_)) for item in np.asarray(value, dtype=object).flat
    )
    if raw.dtype.kind not in "iuf" or has_flags:
        raise TypeError(f"{name} must contain real numbers")
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    values = np.asarray(raw, dtype=np.float64)
    if not (np.isfinite(np.min(values)) and np.isfinite(np.max(values))):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _real_masses(masses_u: object, n_atoms: int) -> np.ndarray:
    masses = _real_array(masses_u, (n_atoms,), "masses_u")
    if not np.min(masses) > 0.0:
        raise ValueError("masses_u must be positive")
    return masses


def _asymmetry(matrix: np.ndarray) -> float:
    # The difference changes sign when transposed, so its maximum is its largest magnitude.
    return float(np.max(matrix - matrix.T))


def _principal_axes(
    positions: np.ndarray, masses: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mass-weighted positions around the center of mass, moments of inertia and axes.

    The moments ascend, and each row of the last array is the axis of one of them. The rotation
    of a linear molecule about its own axis has no moment and is left out.
    """

    arms = positions - positions[0]
    arms -= masses @ arms / np.sum(masses)
    weighted = np.sqrt(masses)[:, None] * arms
    moments, axes = np.linalg.eigh(np.sum(weighted**2) * np.eye(3) - weighted.T @ weighted)
    active = moments > _LINEAR_MOMENT * moments[-1]
    return weighted, moments[active], axes.T[active]


def _rigid_directions(positions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return orthonormal translations and rotations in mass-weighted coordinates as columns.

    Rotations about the principal axes through the center of mass are orthogonal to each other
    and to the translations. The squared length of each is its moment of inertia.
    """

    roots = np.sqrt(masses)
    weighted, _, axes = _principal_axes(positions, masses)
    directions = [np.outer(roots, axis) / np.linalg.norm(roots) for axis in np.eye(3)]
    for axis in axes:
        rotation = np.cross(axis, weighted)
        directions.append(rotation / np.linalg.norm(rotation))
    return np.stack(directions).reshape(len(directions), -1).T


def _internal_tangent(
    positions: np.ndarray,
    velocity: np.ndarray,
    masses: np.ndarray,
    *,
    allow_linear: bool,
    overflow_message: str,
) -> tuple[np.ndarray, float, float]:
    """Remove rigid motion from a mass-weighted tangent and check that internal motion remains.

    Returns the scaled internal mass-weighted vector, its Euclidean norm and the exact
    power-of-two scale factor dividing ``sqrt(masses)[:, None] * velocity``.
    """

    rigid = _rigid_directions(positions, masses)
    if not allow_linear and rigid.shape[1] < 6:
        raise ValueError("system must not be linear, because no torsion is defined on a line")
    with np.errstate(over="ignore", invalid="ignore"):
        weighted = (np.sqrt(masses)[:, None] * velocity).reshape(-1)
        peak = float(np.max(np.abs(weighted)))
    if not math.isfinite(peak):
        raise ValueError(overflow_message)
    if peak == 0.0:
        raise ValueError(
            "tangent must change the shape of the molecule, but it only moves or turns the "
            "molecule as a whole"
        )
    scale = math.ldexp(1.0, max(-1022, min(1023, math.frexp(peak)[1] - 1)))
    with np.errstate(over="ignore", invalid="ignore"):
        weighted /= scale
        internal = weighted - rigid @ (rigid.T @ weighted)
        length = float(np.linalg.norm(weighted))
        rest = float(np.linalg.norm(internal))
    if not (math.isfinite(length) and math.isfinite(rest)):
        raise ValueError(overflow_message)
    distance = np.max(np.abs(positions)) / np.max(np.abs(positions - positions[0]))
    rounding = max(_MIN_INTERNAL, _COORDINATE_ROUNDING * distance)
    if not (rest > 0.0 and rest > rounding * length):
        raise ValueError(
            "tangent must change the shape of the molecule, but it only moves or turns the "
            "molecule as a whole"
        )
    return internal, rest, scale


def compute_harmonic_modes(
    system: MolecularSystem,
    *,
    masses_u: Sequence[float] | np.ndarray,
    hessian: np.ndarray,
) -> HarmonicModes:
    """Calculate the harmonic wavenumbers and modes of a free molecule.

    The translations and rotations are built from the geometry and the masses and
    projected out of the mass-weighted Hessian. What remains are ``3 n - 6`` modes,
    or ``3 n - 5`` for a linear molecule. No mode is dropped because its wavenumber
    is small, and negative curvature is kept.

    The result describes the supplied Hessian. It has a physical meaning only at a
    stationary point of a molecule without external field, fixed atoms or
    constraints. The function returns the spectrum and does not decide whether the
    point is a minimum. A wavenumber near zero can have either sign because of the
    errors in the Hessian.

    Args:
        system: Molecule at the geometry of the Hessian. Only its positions enter the
            modes, while its geometry, atom order, charge and spin are retained for
            `HarmonicModes.tangent_weights`.
        masses_u: Mass of each atom in unified atomic mass units, in the order of
            the atoms. Choose isotopes explicitly, there is no default.
        hessian: Second derivatives of the energy in hartree/bohr**2 as an array of
            shape ``(3 n_atoms, 3 n_atoms)``. Row and column ``3 i + a`` belong to
            axis ``a`` of atom ``i``. The array is not weighted by the masses. Its
            two halves are averaged if they differ by at most 1e-4 of the largest
            element.

    Returns:
        A `HarmonicModes` with the spectrum and the residuals of both corrections.

    Raises:
        TypeError: If an input has the wrong type or is not real.
        ValueError: If a shape does not fit, a value is not finite, a mass is not
            positive or the Hessian is not symmetric.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    _require_molecule(system)
    n_atoms = system.n_atoms
    size = 3 * n_atoms
    if not isinstance(hessian, np.ndarray):
        raise TypeError("hessian must be a NumPy array")
    if hessian.shape != (size, size):
        raise ValueError(
            f"hessian must have shape {(size, size)} with the three axes of each atom side by "
            f"side, got {hessian.shape}"
        )
    masses = _real_masses(masses_u, n_atoms)
    # The copy, the weighted matrix, the basis, its projection, and the vectors of the
    # eigensolver with its workspace take at most ten matrices.
    _admission.admit(additional_bytes=80 * size * size + 512 * size + _SMALL_ARRAYS)

    with np.errstate(over="ignore", invalid="ignore"):
        values = _real_array(hessian, (size, size), "hessian")
        asymmetry = _asymmetry(values)
        largest = max(float(np.max(values)), -float(np.min(values)))
        if not asymmetry <= _MAX_ASYMMETRY * largest:
            raise ValueError(
                f"hessian must be symmetric, but its halves differ by {asymmetry:.3g} with a "
                f"largest element of {largest:.3g}"
            )
        roots = np.repeat(np.sqrt(masses), 3)
        weighted = values + values.T
        weighted *= 0.5
        weighted /= roots[:, None]
        weighted /= roots

        rigid = _rigid_directions(system.positions_bohr, masses)
        n_rigid = rigid.shape[1]
        residual = float(np.linalg.norm(weighted @ rigid, 2))
        # The remaining columns of the full basis span everything but the rigid motion.
        internal = np.linalg.qr(rigid, mode="complete")[0][:, n_rigid:]
        projected = internal.T @ weighted @ internal
        del weighted
        if not (math.isfinite(residual) and np.all(np.isfinite(projected))):
            raise ValueError("the mass-weighted hessian exceeds the range of float64")
    curvatures, vectors = np.linalg.eigh(projected)
    wavenumbers = np.sign(curvatures) * np.sqrt(np.abs(curvatures)) * _WAVENUMBER_CM1
    modes = (internal @ vectors).T
    modes /= roots
    modes = modes.reshape(-1, n_atoms, 3)
    stored_masses = np.array(masses, dtype=np.float64, copy=True)
    for array in (wavenumbers, modes, stored_masses):
        array.setflags(write=False)
    result = HarmonicModes(
        wavenumbers_cm1=wavenumbers,
        modes=modes,
        rigid_directions=n_rigid,
        rigid_residual_cm1=math.sqrt(residual) * _WAVENUMBER_CM1,
        hessian_asymmetry=asymmetry,
    )
    object.__setattr__(
        result,
        "_source",
        _ModeSource(
            symbols=system.symbols,
            positions_bohr=system.positions_bohr,
            charge=system.charge,
            spin=system.spin,
            masses_u=stored_masses,
        ),
    )
    return result


def _evaluate(
    energy_gradient: Callable[[MolecularSystem], tuple[float, np.ndarray]],
    system: MolecularSystem,
    place: str,
) -> tuple[float, np.ndarray]:
    """Call the function once and return its checked energy and flat gradient."""

    returned = energy_gradient(system)
    if not isinstance(returned, tuple) or len(returned) != 2:
        raise TypeError(
            f"energy_gradient must return (energy, gradient), got {type(returned).__name__}"
        )
    energy = _real_array(returned[0], (), f"the energy {place}")
    gradient = _real_array(returned[1], (system.n_atoms, 3), f"the gradient {place}")
    return float(energy), gradient.reshape(-1)


def compute_numerical_hessian(
    system: MolecularSystem,
    energy_gradient: Callable[[MolecularSystem], tuple[float, np.ndarray]],
    *,
    step_bohr: float = 1e-3,
) -> NumericalHessian:
    """Calculate a Hessian from central differences of an analytical gradient.

    The function is called once for the given geometry and then twice for each of
    the ``3 n_atoms`` coordinates, one call after the other. The result can be
    passed on to `compute_harmonic_modes`::

        def energy_gradient(molecule):
            result = run_rhf_gradient(molecule, "sto-3g")
            return result.total_energy, result.gradient

        second = compute_numerical_hessian(molecule, energy_gradient)
        modes = compute_harmonic_modes(
            molecule, masses_u=[15.99491462, 1.00782503, 1.00782503], hessian=second.hessian
        )

    All calls must describe the same electronic state with settings that do not
    change. A jump to another state gives a wrong Hessian, often with a large
    ``asymmetry``.

    Choose the step for the noise of the gradient. The error of the differences
    falls with the square of the step until that noise divided by the step takes
    over, so two steps show which one dominates. Between 1e-3 and 1e-2 bohr is
    usual. The step must also be large against the rounding of the coordinates.
    A molecule far from the origin is refused if they cannot hold the step.

    Args:
        system: Molecule to displace. It is not changed, and each displaced molecule
            keeps its atoms, charge and spin.
        energy_gradient: Function that returns the energy in hartree and its gradient
            of shape ``(n_atoms, 3)`` in hartree/bohr, as for `relax_at_dihedral`. It
            may reuse the array of the gradient. Its exceptions are passed on, and
            nothing is tried again.
        step_bohr: Displacement to either side in bohr.

    Returns:
        A `NumericalHessian` with the matrix, its asymmetry and the gradient at the
        given geometry.

    Raises:
        TypeError: If an input or a returned value has the wrong type or is not real.
        ValueError: If the step is not positive, the coordinates cannot hold it, or a
            returned value has the wrong shape or is not finite.
        MemoryError: If the shared memory budget refuses the Hessian, before the
            first call. ``energy_gradient`` has to reserve its own memory.
    """

    _require_molecule(system)
    if not callable(energy_gradient):
        raise TypeError("energy_gradient must be callable")
    step = float(_real_array(step_bohr, (), "step_bohr"))
    if not step > 0.0:
        raise ValueError(f"step_bohr must be positive, got {step:g}")
    start = system.positions_bohr
    for moved in ((start + step) - start, start - (start - step)):
        if not np.max(np.abs(moved - step)) <= _MAX_STEP_ERROR * step:
            raise ValueError(
                f"step_bohr is {step:g}, but rounding of the coordinates changes it by more than "
                f"a fraction of {_MAX_STEP_ERROR:g}. Move the molecule to the origin or use a "
                "larger step"
            )
    size = 3 * system.n_atoms
    # The Hessian and its difference from the transpose. Each displaced molecule also lists
    # its pairs of atoms with 64 bytes per pair and direction.
    _admission.admit(additional_bytes=16 * size * size + 64 * system.n_atoms**2 + _SMALL_ARRAYS)

    energy, gradient = _evaluate(energy_gradient, system, "of the given geometry")
    gradient_max = float(np.max(np.abs(gradient)))
    hessian = np.empty((size, size))
    for coordinate in range(size):
        atom, axis = divmod(coordinate, 3)
        for sign in (1.0, -1.0):
            positions = start.copy()
            positions[atom, axis] += sign * step
            place = f"with atom {atom} moved by {sign * step:g} bohr along {'xyz'[axis]}"
            gradient = _evaluate(energy_gradient, replace(system, positions_bohr=positions), place)[
                1
            ]
            # The first gradient is copied, so the function may reuse its array.
            if sign > 0.0:
                hessian[coordinate] = gradient
            else:
                hessian[coordinate] -= gradient
    with np.errstate(over="ignore", invalid="ignore"):
        hessian /= 2.0 * step
        asymmetry = _asymmetry(hessian)
    if not math.isfinite(asymmetry):
        raise ValueError("the differences of the gradients exceed the range of float64")
    hessian.setflags(write=False)
    return NumericalHessian(
        hessian=hessian,
        asymmetry=asymmetry,
        energy=energy,
        gradient_max=gradient_max,
        step_bohr=step,
    )


def compute_torsional_inertia(
    system: MolecularSystem,
    tangent: np.ndarray,
    *,
    masses_u: Sequence[float] | np.ndarray,
) -> float:
    """Calculate the moment of inertia of a torsion in a freely rotating molecule.

    When one side of a molecule turns and the other side is held, the center of mass moves
    and the molecule as a whole turns. A free molecule makes no such motion. This function
    removes every translation and rotation from the tangent in the metric of the masses. The
    inertia is ``sum(masses_u[:, None] * rest**2)`` for the part that is left. It can be
    passed on to `compute_hindered_rotor_thermal`::

        turned, tangent = rotate_to_dihedral(peroxide, (0, 1, 2, 3), [3], math.radians(120.0))
        inertia = compute_torsional_inertia(
            turned, tangent, masses_u=[1.00782503, 15.99491462, 15.99491462, 1.00782503]
        )
        thermal = compute_hindered_rotor_thermal(
            inertia, 298.15, max_angular_momentum=40, cosine_kj_mol=[12.4, 7.9, 0.6]
        )

    The result does not depend on which side moves, on the place and orientation of the
    molecule or on a common velocity and rotation in the tangent. It grows with the square
    of the tangent, so the tangent and the potential must use the same angle in radians.

    **What it describes.** The inertia is local. It belongs to this geometry and this
    tangent. A rigid rotation and a relaxed path have different tangents at the same
    geometry, and the inertia changes along both. Using one value for the full turn,
    ignoring other torsions and choosing the vibrational mode that the torsion replaces are
    choices of the caller. Leave that mode out of the harmonic sum instead of adding both
    terms. A potential that fits measured levels with this inertia does not show that either
    of them is accurate.

    Args:
        system: Molecule at the geometry of the tangent, for example the one that
            `rotate_to_dihedral` returns. Only its positions are used. They must not lie on
            one line.
        tangent: Derivative of the positions with respect to the angle in bohr/radian, as an
            array of shape ``(n_atoms, 3)``.
        masses_u: Mass of each atom in unified atomic mass units, in the order of the atoms.
            Choose isotopes explicitly, there is no default.

    Returns:
        The moment of inertia in Da Angstrom**2.

    Raises:
        TypeError: If an input has the wrong type or is not real.
        ValueError: If a shape does not fit, a value is not finite, a mass is not positive,
            the molecule is linear, or the tangent has no internal motion that exceeds its
            rounding.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    _require_molecule(system)
    n_atoms = system.n_atoms
    if not isinstance(tangent, np.ndarray):
        raise TypeError("tangent must be a NumPy array")
    if tangent.shape != (n_atoms, 3):
        raise ValueError(f"tangent must have shape {(n_atoms, 3)}, got {tangent.shape}")
    # The rigid directions, their parts and the weighted tangent.
    _admission.admit(additional_bytes=640 * n_atoms + _SMALL_ARRAYS)
    masses = _real_masses(masses_u, n_atoms)
    velocity = _real_array(tangent, (n_atoms, 3), "tangent")

    _, rest, scale = _internal_tangent(
        system.positions_bohr,
        velocity,
        masses,
        allow_linear=False,
        overflow_message="the inertia of the tangent exceeds the range of float64",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        unscaled = BOHR_TO_ANGSTROM * (rest * scale)
        inertia = unscaled * unscaled
    if not math.isfinite(inertia):
        raise ValueError("the inertia of the tangent exceeds the range of float64")
    if not inertia > 0.0:
        raise ValueError(
            "tangent must change the shape of the molecule, but it only moves or turns the "
            "molecule as a whole"
        )
    return inertia


def compute_rigid_rotor_thermal(
    system: MolecularSystem,
    *,
    masses_u: Sequence[float] | np.ndarray,
    symmetry_number: int,
    temperature_k: float,
) -> RigidRotorThermal:
    """Calculate the thermal quantities of the rotation of a whole molecule.

    The molecule is a rigid body at the supplied geometry, isolated and free to rotate. With
    the rotational temperatures ``theta = hbar**2 / (2 I kB)`` of its principal axes, the
    partition function is ``sqrt(pi) * prod(sqrt(T / theta)) / symmetry_number``. A linear
    molecule has two such axes and no factor ``sqrt(pi)``. For water at room temperature::

        rotation = compute_rigid_rotor_thermal(
            water,
            masses_u=[15.99491462, 1.00782503, 1.00782503],
            symmetry_number=2,
            temperature_k=298.15,
        )
        largest = rotation.rotational_temperatures_k[0]

    **High temperature only.** This is the classical limit. It needs a temperature far above
    every rotational temperature, so compare it with the largest one. The function neither
    checks this nor switches to quantum levels. Near and below the rotational temperatures the
    result is wrong, and the entropy can become negative.

    **Symmetry number.** Count the proper rotations that turn the molecule into itself,
    including the one that does nothing. Reflections and the inversion do not count. The
    number is 2 for water, 1 for HDO, 12 for methane and 2 for a homonuclear diatomic
    molecule. It depends on the isotopes and is never derived from the geometry.

    It does not count conformers. Trans and gauche n-butane both have the number 2. That
    there are two gauche wells, which are mirror images, is a separate factor of 2 in their
    population. A torsional potential over the full turn already holds both wells.

    **What is missing.** Translation, vibration, internal rotation, electronic states, nuclear
    spin, centrifugal stretching and the coupling between rotation and vibration are not
    included. A molecule in a liquid or a crystal does not rotate freely.

    Args:
        system: Molecule with at least two atoms. Only its positions are used.
        masses_u: Mass of each atom in unified atomic mass units, in the order of the atoms.
            Choose isotopes explicitly, there is no default.
        symmetry_number: Number of proper rotations of the molecule with these isotopes, at
            least 1.
        temperature_k: Absolute temperature in K, larger than zero.

    Returns:
        The rotational temperatures, the logarithm of the partition function, and U, F, S and
        the heat capacity.

    Raises:
        TypeError: If an input has the wrong type or is not real.
        ValueError: If a shape does not fit, a value is not finite, a mass, the temperature or
            the symmetry number is not positive, the molecule is a single atom, or a result
            exceeds the range of float64.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    _require_molecule(system)
    if isinstance(symmetry_number, (bool, np.bool_)) or not isinstance(
        symmetry_number, (int, np.integer)
    ):
        raise TypeError("symmetry_number must be an integer")
    if symmetry_number < 1:
        raise ValueError(f"symmetry_number must be at least 1, got {symmetry_number}")
    if isinstance(temperature_k, (bool, np.bool_)) or not isinstance(
        temperature_k, (int, float, np.integer, np.floating)
    ):
        raise TypeError("temperature_k must be a real number")
    temperature = float(temperature_k)
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature_k must be finite and positive, got {temperature:g}")
    n_atoms = system.n_atoms
    if n_atoms < 2:
        raise ValueError("system must have at least two atoms, because one atom does not rotate")
    # The masses and the positions around the center of mass with their squares.
    _admission.admit(additional_bytes=160 * n_atoms + _SMALL_ARRAYS)
    masses = _real_masses(masses_u, n_atoms)

    moments = _principal_axes(system.positions_bohr, masses)[1] * BOHR_TO_ANGSTROM**2
    temperatures = tuple(_KELVIN_DA_ANGSTROM2 / moment for moment in moments.tolist())
    if not all(0.0 < theta < math.inf for theta in temperatures):
        raise ValueError("the rotational temperatures exceed the range of float64")
    half = 0.5 * len(temperatures)
    log_partition = sum(0.5 * (math.log(temperature) - math.log(theta)) for theta in temperatures)
    log_partition -= math.log(symmetry_number)
    if len(temperatures) == 3:
        log_partition += 0.5 * math.log(math.pi)
    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    if not (thermal > 0.0 and math.isfinite(thermal * log_partition)):
        raise ValueError("the thermal quantities exceed the range of float64")
    return RigidRotorThermal(
        temperature_k=temperature,
        symmetry_number=int(symmetry_number),
        rotational_temperatures_k=temperatures,
        log_partition_function=log_partition,
        internal_energy_kj_mol=half * thermal,
        helmholtz_energy_kj_mol=-thermal * log_partition,
        entropy_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * (half + log_partition),
        heat_capacity_kj_mol_k=BOLTZMANN_CONSTANT_KJ_MOL_K * half,
    )
