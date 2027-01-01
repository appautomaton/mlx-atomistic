"""Starting guesses for independent molecular SCF solves, from a nearby state or from atoms."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Protocol

import numpy as np
import scipy.linalg

from mlx_atomistic import _admission
from mlx_atomistic.qc._supplied_results import validate_supplied_density
from mlx_atomistic.qc._validation import (
    _scf_overlap_mask,
    _SCFConvergenceError,
    compute_geometry_basis_fingerprint,
    validate_integrals_identity,
    validate_scf_identity,
)
from mlx_atomistic.qc.basis import BasisSet, BasisShell, _read_basis_data
from mlx_atomistic.qc.integrals import (
    RIIntegrals,
    _validate_basis_matches_system,
    compute_overlap,
)
from mlx_atomistic.qc.mol_ks import RKSResult, UKSResult
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.rhf import RHFResult
from mlx_atomistic.qc.rohf import ROHFResult
from mlx_atomistic.qc.state_tracking import (
    _cross_ao_overlap,
    _cross_overlap_bytes,
    compute_cross_ao_overlap,
)
from mlx_atomistic.qc.uhf import UHFResult, _require_nonneg_float

__all__ = ["SCFGuess", "minao_scf_guess", "project_scf_guess"]

type _Result = RHFResult | RKSResult | UHFResult | UKSResult | ROHFResult
type _Density = np.ndarray | tuple[np.ndarray, np.ndarray]
_ORTHO_TOL = 1e-8


@dataclass(frozen=True, eq=False)
class SCFGuess:
    """Read-only inputs for a fresh molecular solve at one target geometry.

    Attributes:
        occupied_coefficients: One restricted frame or two spin frames.
            Empty for ROHF, which uses the full spatial orbital frame. With
            ``is_atomic`` it is one factor ``C`` whose product ``C @ C.T`` is the
            density of either spin. Its columns are not orthonormal.
        initial_mo_coefficients: Full closed, open and virtual spatial orbital
            frame for ROHF, otherwise None.
        min_projected_weight: Smallest fraction of squared norm retained among
            all normalized combinations of occupied orbitals in either spin. With
            ``is_atomic`` it is the smallest fraction among the atomic functions.
        geometry_basis_fingerprint: Target geometry and orbital basis identity.
        charge: Net molecular charge in units of the elementary charge.
        spin: Alpha minus beta electron count to use in the target solve.
        n_electrons: Number of electrons in the target molecule.
        lindep_ao: Overlap eigenvalue cutoff used for this projection.
        is_atomic: Whether the guess is a sum of neutral atomic densities from
            `minao_scf_guess` instead of the orbitals of a converged state.
    """

    occupied_coefficients: tuple[np.ndarray, ...]
    initial_mo_coefficients: np.ndarray | None
    min_projected_weight: float
    geometry_basis_fingerprint: str
    charge: int
    spin: int
    n_electrons: int
    lindep_ao: float
    is_atomic: bool = False
    # Set by a force term that discards an unconverged run from this guess. See `_is_tentative`
    # in mol_ks.py.
    _is_tentative: bool = field(default=False, repr=False)

    @property
    def initial_density(self) -> _Density | None:
        """Build a read-only density on demand. Prefer passing the guess to the solver."""
        if not self.occupied_coefficients:
            return None
        n = self.occupied_coefficients[0].shape[0]
        _admission.admit(additional_bytes=8 * (len(self.occupied_coefficients) + 2) * n**2)
        matrices = self._densities()
        return matrices[0] if len(matrices) == 1 else (matrices[0], matrices[1])

    def _densities(self) -> tuple[np.ndarray, ...]:
        matrices = []
        for c in self.occupied_coefficients:
            p = c @ c.T
            p = p + p.T
            if len(self.occupied_coefficients) == 2:
                p *= 0.5
            p.setflags(write=False)
            matrices.append(p)
        return tuple(matrices)

    def _start(self, channels: int) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Return the densities and exchange factors for a solver with one or two channels."""
        densities, factors = self._densities(), self.occupied_coefficients
        if channels == len(factors):
            return densities, factors
        # Neutral atoms hold the same density in both spins.
        half = 0.5 * densities[0]
        half.setflags(write=False)
        return (half, half), (factors[0], factors[0])

    def occupied_overlap(self, result: _Result) -> float:
        """Measure how much of the guess survived a fresh SCF calculation.

        Args:
            result: Converged result at the target geometry with matching
                occupations and the same restricted or unrestricted layout.

        Returns:
            Smallest squared principal overlap with the guess in either
            occupied space, in [0, 1]. A zero indicates a lost direction.
            A high value alone cannot establish stability.

        Raises:
            ValueError: For incompatible targets or inconsistent orbitals, or for
                a sum of atomic densities, which has no occupied orbitals.
        """
        if self.is_atomic:
            raise ValueError("a sum of atomic densities has no occupied orbitals to compare")
        if not isinstance(result, (RHFResult, RKSResult, ROHFResult, UHFResult, UKSResult)):
            raise ValueError("expected a molecular SCF result")
        if (
            not isinstance(result.converged, (bool, np.bool_))
            or not result.converged
            or result.geometry_basis_fingerprint != self.geometry_basis_fingerprint
        ):
            raise ValueError("expected a converged result for the target geometry and basis")
        alpha, beta = _occupations(result)
        if alpha + beta != self.n_electrons or alpha - beta != self.spin:
            raise ValueError("target occupations do not match the guess")
        s = result.overlap_matrix
        _admission.admit(additional_bytes=8 * 8 * s.shape[0] ** 2)
        occupied = _source_channels(result, s.shape[0])
        orbitals = self.initial_mo_coefficients
        if isinstance(result, ROHFResult) and orbitals is not None:
            # Check the closed span as well as the full alpha span.
            weights = [
                _minimum_weight(orbitals[:, :k], s, occupied[0][:, :k])
                for k in (beta, alpha) if k
            ]
        elif (
            not isinstance(result, ROHFResult)
            and len(occupied) == len(self.occupied_coefficients)
        ):
            weights = [
                _minimum_weight(old, s, new)
                for old, new in zip(self.occupied_coefficients, occupied, strict=True)
                if new.shape[1]
            ]
        else:
            raise ValueError("orbital layout does not match the guess")
        return min(weights, default=1.0)


def _minimum_weight(old: np.ndarray, s: np.ndarray, new: np.ndarray) -> float:
    if old.shape != new.shape:
        raise ValueError("incompatible occupied-space dimensions")
    singular = scipy.linalg.svdvals(old.T @ s @ new)
    # The Gram error is bounded entrywise for each input frame.
    if not np.all(np.isfinite(singular)) or singular[0] > 1 + 2 * old.shape[1] * _ORTHO_TOL:
        raise ValueError("invalid occupied-space overlap")
    return min(1.0, float(singular[-1]) ** 2)


def _occupations(result: _Result) -> tuple[int, int]:
    if isinstance(result, (RHFResult, RKSResult)):
        return result.n_occ, result.n_occ
    return result.n_alpha, result.n_beta


def _check_inputs(
    result: _Result,
    source_system: MolecularSystem,
    source_basis: BasisSet,
    target_system: MolecularSystem,
    target_basis: BasisSet,
) -> None:
    _validate_basis_matches_system(source_system, source_basis, "source_basis")
    _validate_basis_matches_system(target_system, target_basis, "target_basis")
    if not isinstance(result, (RHFResult, RKSResult, UHFResult, UKSResult, ROHFResult)):
        raise ValueError("result must be a molecular HF or Kohn-Sham result")
    if not isinstance(result.converged, (bool, np.bool_)) or not result.converged:
        raise ValueError("SCF projection requires a converged source result")
    if isinstance(result, ROHFResult) and result.stability == "unstable":
        raise ValueError("cannot transfer a known unstable ROHF state")
    if isinstance(result, UKSResult) and result.charge_transfer_suspected:
        raise ValueError("cannot transfer a UKS state with suspected charge transfer")
    if not result.geometry_basis_fingerprint and not (
        result.geometry_fingerprint and result.basis_fingerprint
    ):
        raise ValueError("source geometry and basis fingerprints are required")
    validate_scf_identity(result, system=source_system, basis=source_basis, check_embedding=False)
    if (
        source_system.atomic_numbers != target_system.atomic_numbers
        or source_system.charge != target_system.charge
        or source_system.spin != target_system.spin
    ):
        raise ValueError("SCF projection requires the same ordered elements, charge and spin")
    alpha, beta = _occupations(result)
    if alpha + beta != source_system.n_electrons or alpha - beta != source_system.spin:
        raise ValueError("source occupations disagree with the molecular charge or spin")

    # Shell names alone cannot tell whether a custom contraction changed.
    if (
        source_basis.role != "orbital"
        or target_basis.role != "orbital"
        or source_basis.spherical != target_basis.spherical
        or len(source_basis.shells) != len(target_basis.shells)
        or any(
            a.atom_index != b.atom_index
            or a.angular_momentum != b.angular_momentum
            or not np.array_equal(a.exponents, b.exponents)
            or not np.array_equal(a.coefficients, b.coefficients)
            for a, b in zip(source_basis.shells, target_basis.shells, strict=True)
        )
    ):
        raise ValueError("SCF projection requires identical orbital basis definitions")


def _occupied(
    coefficients: np.ndarray,
    count: int,
    density: np.ndarray,
    overlap: np.ndarray,
    occupation: int = 1,
) -> np.ndarray:
    if (
        coefficients.ndim != 2
        or coefficients.shape[0] != overlap.shape[0]
        or not isinstance(count, (int, np.integer))
        or isinstance(count, bool)
        or not 0 <= count <= coefficients.shape[1]
        or np.iscomplexobj(coefficients)
    ):
        raise ValueError("invalid source orbital coefficients or occupations")
    occupied = coefficients[:, :count]
    _check_orthonormal(occupied, overlap)
    validate_supplied_density(occupation * (occupied @ occupied.T), density, "source")
    return occupied


def _check_orthonormal(coefficients: np.ndarray, overlap: np.ndarray) -> None:
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("occupied orbitals must be finite")
    gram = coefficients.T @ overlap @ coefficients
    if not np.allclose(gram, np.eye(gram.shape[0]), atol=_ORTHO_TOL, rtol=0):
        raise ValueError("occupied orbitals must be finite and S-orthonormal")


def _source_channels(result: _Result, n: int) -> tuple[np.ndarray, ...]:
    s = result.overlap_matrix
    if s.shape != (n, n) or np.iscomplexobj(s):
        raise ValueError("invalid source overlap matrix")
    if isinstance(result, (RHFResult, RKSResult)):
        return (_occupied(result.mo_coefficients, result.n_occ, result.density_matrix, s, 2),)
    if isinstance(result, ROHFResult):
        _occupied(result.mo_coefficients, result.n_beta, result.density_beta, s)
        return (_occupied(result.mo_coefficients, result.n_alpha, result.density_alpha, s),)
    return (
        _occupied(result.mo_coefficients_alpha, result.n_alpha, result.density_matrix_alpha, s),
        _occupied(result.mo_coefficients_beta, result.n_beta, result.density_matrix_beta, s),
    )


def _project_channel(
    occupied: np.ndarray,
    x: np.ndarray,
    cross: np.ndarray,
    overlap: np.ndarray,
    threshold: float,
    *,
    shared_orbitals: bool,
    overlap_cond_sqrt: float,
) -> tuple[np.ndarray, float]:
    # X.T S X = I. Work in that orthonormal frame to solve the least-squares
    # problem without an explicit inverse of the target overlap matrix.
    projected = x.T @ (cross @ occupied)
    if shared_orbitals:
        # Unpivoted QR keeps the closed span first and the full alpha span
        # second. Its orthogonal complement supplies the ROHF virtual space.
        singular = scipy.linalg.svdvals(projected)
        frame, _ = scipy.linalg.qr(projected, mode="full")
    else:
        # Rotations within a single occupied space leave its density unchanged.
        frame, singular, _ = scipy.linalg.svd(projected, full_matrices=False)
    weight = 1.0
    if singular.size:
        rounding = overlap.shape[0] * np.finfo(float).eps
        proj_noise = rounding * overlap_cond_sqrt
        rank_floor = max(rounding, 16.0 * proj_noise)
        norm_tol = max(_ORTHO_TOL, occupied.shape[1] * _ORTHO_TOL, 16.0 * proj_noise)
        if (
            not np.all(np.isfinite(singular))
            or float(singular[0]) > 1.0 + norm_tol
            or float(singular[-1]) <= rank_floor
        ):
            raise ValueError("occupied projection has invalid norm or lost rank")
        weight = min(1.0, float(singular[-1]) ** 2)
        if weight + min(1e-6, 8.0 * proj_noise) < threshold:
            raise ValueError(f"minimum projected weight {weight:.8g} is below {threshold:.8g}")
    if shared_orbitals:
        if not np.all(np.isfinite(frame)):
            raise ValueError("projected orbital frame must be finite")
        gram = frame.T @ frame
        gram[np.diag_indices_from(gram)] -= 1.0
        if float(np.max(np.abs(gram), initial=0.0)) > _ORTHO_TOL:
            raise ValueError("projected orbital frame is not orthonormal")
        del gram
    c = x @ frame
    del frame
    if shared_orbitals:
        if not np.all(np.isfinite(c)):
            raise ValueError("projected orbitals must be finite")
        _check_orthonormal(c[:, : occupied.shape[1]], overlap)
    else:
        _check_orthonormal(c, overlap)
    return c, weight


def _check_target_integrals(
    integrals: RIIntegrals | None,
    system: MolecularSystem,
    basis: BasisSet,
    target_id: str,
    name: str,
) -> None:
    if integrals is None:
        return
    if (
        not isinstance(integrals, RIIntegrals)
        or integrals.geometry_basis_fingerprint != target_id
        or integrals.n_electrons != system.n_electrons
        or integrals.n_ao != basis.n_ao
    ):
        raise ValueError(f"{name} must match the target geometry, basis and charge")
    validate_integrals_identity(integrals, system=system, basis=basis, check_embedding=False)


def _orthonormal_frame(
    basis: BasisSet, integrals: RIIntegrals | None, lindep: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the overlap, the retained orthonormal frame and the root of its condition number."""
    if integrals is None:
        overlap = compute_overlap(basis)
    else:
        raw_overlap = integrals.overlap
        overlap = (
            raw_overlap
            if np.array_equal(raw_overlap, raw_overlap.T)
            else np.ascontiguousarray(0.5 * raw_overlap + 0.5 * raw_overlap.T)
        )
    values, vectors = scipy.linalg.eigh(overlap, check_finite=False)
    if not np.all(np.isfinite(values)) or float(values[0]) < -1e-10 or float(values[-1]) <= 0.0:
        raise ValueError(
            "target overlap must be positive semidefinite with positive maximum eigenvalue, "
            f"got eigenvalue range [{float(values[0]):.3e}, {float(values[-1]):.3e}]"
        )
    keep = _scf_overlap_mask(values, lindep)
    kept_values = values[keep]
    cond_sqrt = math.sqrt(float(kept_values[-1]) / float(kept_values[0])) if keep.any() else 1.0
    return overlap, vectors[:, keep] / np.sqrt(kept_values), cond_sqrt


def project_scf_guess(
    result: _Result,
    *,
    source_system: MolecularSystem,
    source_basis: BasisSet,
    target_system: MolecularSystem,
    target_basis: BasisSet,
    target_integrals: RIIntegrals | None = None,
    lindep_ao: float = 1e-10,
    min_projected_weight: float = 0.9,
) -> SCFGuess:
    """Project a converged molecular state onto a nearby geometry on the CPU.

    The two geometries must use the same atom order and Cartesian frame.
    Pass the result as `initial_guess` to `run_rhf`, `run_rks`, `run_uhf`,
    `run_uks` or `run_rohf`. Set spin explicitly for open shells. A UKS
    projection keeps the automatic charge-transfer check and recovery.
    A new calculation must still establish convergence and electronic identity.
    No source energy, Fock matrix, stability verdict or iteration history transfers.

    Args:
        result: Converged RHF, RKS, UHF, UKS or ROHF result for the source.
        source_system: Original molecule with its charge and spin.
        source_basis: Orbital basis centered on the original geometry.
        target_system: Molecule with the same ordered elements, charge and spin.
        target_basis: Same orbital shells centered on the target geometry.
        target_integrals: Optional prebuilt integrals for the target. Reuse
            their overlap matrix after checking geometry, basis and charge.
        lindep_ao: Target solver cutoff for overlap eigenvalues.
        min_projected_weight: Required squared norm in the retained target space
            for every normalized occupied combination, in [0, 1]. Rank loss
            always fails, even with a zero cutoff.

    Returns:
        A starting guess with read-only float64 arrays and the target identity.

    Raises:
        ValueError: If the source or basis is incompatible, the target loses
            occupied directions, or the projected weight is insufficient.
        MemoryError: If admission refuses the overlap or projection workspace.
    """
    lindep = _require_nonneg_float(lindep_ao, "lindep_ao")
    threshold = _require_nonneg_float(min_projected_weight, "min_projected_weight")
    if threshold > 1:
        raise ValueError("min_projected_weight cannot exceed 1")
    _check_inputs(result, source_system, source_basis, target_system, target_basis)
    n = target_basis.n_ao
    target_id = compute_geometry_basis_fingerprint(target_system, target_basis)
    _check_target_integrals(
        target_integrals, target_system, target_basis, target_id, "target_integrals"
    )
    # Include primitive-pair overlap scratch upfront and run cross overlap
    # before target overlap, eigh and projection so its internal admission
    # reuses this grant without charging on top of live matrices.
    cross_bytes = _cross_overlap_bytes(target_basis, source_basis)
    dense_bytes = 8 * (9 + int(target_integrals is None)) * n**2
    _admission.admit(additional_bytes=max(cross_bytes + 3 * 8 * n**2, dense_bytes))
    channels = _source_channels(result, n)

    cross = compute_cross_ao_overlap(target_basis, source_basis)
    overlap, x, overlap_cond_sqrt = _orthonormal_frame(target_basis, target_integrals, lindep)
    if x.shape[1] < channels[0].shape[1]:
        raise ValueError("target overlap rank is too small for the occupied space")
    weight = 1.0
    frames: list[np.ndarray] = []
    orbitals = None
    shared = isinstance(result, ROHFResult)
    for occupied in channels:
        c, retained = _project_channel(
            occupied,
            x,
            cross,
            overlap,
            threshold,
            shared_orbitals=shared,
            overlap_cond_sqrt=overlap_cond_sqrt,
        )
        weight = min(weight, retained)
        c.setflags(write=False)
        if shared:
            orbitals = c
        else:
            frames.append(c)
    return SCFGuess(
        occupied_coefficients=tuple(frames),
        initial_mo_coefficients=orbitals,
        min_projected_weight=weight,
        geometry_basis_fingerprint=target_id,
        charge=target_system.charge,
        spin=target_system.spin,
        n_electrons=target_system.n_electrons,
        lindep_ao=lindep,
    )


class _GradientWithSCF(Protocol):
    @property
    def scf_result(self) -> _Result | None: ...


@dataclass(frozen=True, eq=False)
class _PreviousSCF:
    """The state that a force term keeps for the start of its next SCF.

    It holds AO matrices and the basis, but no integrals, RI factors or grid.
    ``settings`` are the options of the term that define its SCF. Point charges are not among
    them, because they move at every step of a QM/MM run.
    """

    result: _Result
    system: MolecularSystem
    basis: BasisSet
    settings: tuple[object, ...]


def _run_from_previous[GradientT: _GradientWithSCF](
    previous: _PreviousSCF | None,
    run: Callable[[SCFGuess | None], GradientT],
    *,
    system: MolecularSystem,
    basis: BasisSet,
    lindep_ao: float,
    settings: tuple[object, ...],
) -> tuple[GradientT, _PreviousSCF]:
    """Run a gradient from the previous state, or from the default start if that is unusable.

    Args:
        previous: State of the last geometry, if there is one.
        run: Calculates the gradient at ``system`` from a guess, or from the default start for
            ``None``. Its result must contain the SCF state.
        system: Molecule at the new geometry.
        basis: Orbital basis at the new geometry.
        lindep_ao: Overlap cutoff of the SCF.
        settings: Current options of the term. A state from other options is not used.

    Returns:
        The gradient and the state to keep. The caller stores it after its own work succeeded.
    """

    guess = None
    if previous is not None and previous.settings == settings:
        # A refused projection or a refusal of its memory only means that there is no guess.
        # A failed allocation is an ordinary MemoryError and is not hidden.
        with suppress(ValueError, _admission._Denied):
            guess = project_scf_guess(
                previous.result,
                source_system=previous.system,
                source_basis=previous.basis,
                target_system=system,
                target_basis=basis,
                lindep_ao=lindep_ao,
            )
            guess = replace(guess, _is_tentative=True)
    gradient = None
    if guess is not None:
        with suppress(_SCFConvergenceError):
            gradient = run(guess)
    if gradient is None:
        # The error of a failed run is gone here, and its integrals with it.
        gradient = run(None)
    assert gradient.scf_result is not None
    return gradient, _PreviousSCF(gradient.scf_result, system, basis, settings)


@lru_cache(maxsize=1)
def _neutral_atoms() -> dict[str, list]:
    """Read the occupied ANO-RCC shells and their electrons for each atomic number."""
    data = _read_basis_data("ano_rcc_occupied.json.gz", "mlx_atomistic.qc.ano_rcc_occupied.v1")
    elements = data["elements"]
    assert isinstance(elements, dict)
    return elements


def _place_neutral_atoms(system: MolecularSystem) -> tuple[BasisSet, np.ndarray]:
    """Center the occupied atomic functions and return the electrons that each one holds."""
    atoms = _neutral_atoms()
    shells: list[BasisShell] = []
    electrons: list[float] = []
    for index, z in enumerate(system.atomic_numbers):
        if str(z) not in atoms:
            raise ValueError(f"the MINAO guess covers all-electron atoms with Z = 1..36, got Z={z}")
        for ang, count, rows in atoms[str(z)]:
            table = np.asarray(rows, dtype=np.float64)
            shells.append(
                BasisShell.from_raw(
                    atom_index=index,
                    center_bohr=system.positions_bohr[index],
                    angular_momentum=ang,
                    exponents=table[:, 0],
                    raw_coefficients=table[:, 1:],
                    # A d shell holds five functions, whatever the target basis uses.
                    spherical=True,
                )
            )
            # Fill the inner shells and spread the remaining electrons over the last one.
            width = 2 * ang + 1
            for _ in range(table.shape[1] - 1):
                held = min(count, 2 * width)
                electrons.extend([held / width] * width)
                count -= held
    basis = BasisSet(
        name="ano-rcc-occupied",
        role="orbital",
        spherical=True,
        shells=tuple(shells),
        n_ao=len(electrons),
        max_l=max(shell.angular_momentum for shell in shells),
    )
    return basis, np.array(electrons)


def minao_scf_guess(
    system: MolecularSystem,
    basis: BasisSet,
    *,
    integrals: RIIntegrals | None = None,
    lindep_ao: float = 1e-10,
) -> SCFGuess:
    """Superpose neutral atomic densities as a starting guess, on the CPU in float64.

    Each atom contributes its occupied ANO-RCC functions with spherically
    averaged occupations. The sum is projected into the orbital basis. This is
    the guess that other programs call MINAO. Pass the result as
    `initial_guess` to `run_rhf`, `run_rks`, `run_uhf` or `run_uks`. Both spins
    of an open shell start from half of the same density.

    The density belongs to neutral atoms, so for an ion its electron count
    differs from that of the molecule until the first diagonalization. It is a
    general starting point and not a chosen state. A UKS calculation keeps its
    automatic charge-transfer check and recovery.

    Args:
        system: Molecule with atomic numbers from 1 to 36 and all its electrons.
        basis: Orbital basis centered on the molecule.
        integrals: Optional prebuilt integrals for the molecule. Reuse their
            overlap matrix after checking geometry, basis and charge.
        lindep_ao: Solver cutoff for overlap eigenvalues.

    Returns:
        A starting guess for the given molecule. `min_projected_weight` tells how
        well the orbital basis represents the atomic functions.

    Raises:
        ValueError: If the inputs do not match, an element is not covered, or the
            basis has fewer functions than the atoms occupy.
        MemoryError: If admission refuses the overlap or projection workspace.
    """
    lindep = _require_nonneg_float(lindep_ao, "lindep_ao")
    _validate_basis_matches_system(system, basis, "basis")
    if basis.role != "orbital":
        raise ValueError(f"basis must be an orbital basis, got role {basis.role!r}")
    target_id = compute_geometry_basis_fingerprint(system, basis)
    _check_target_integrals(integrals, system, basis, target_id, "integrals")
    atoms, electrons = _place_neutral_atoms(system)
    n, m = basis.n_ao, atoms.n_ao
    if m > n:
        raise ValueError(f"basis has {n} functions, but the neutral atoms occupy {m}")
    # The cross overlap comes first, so its primitive scratch is gone before the
    # dense matrices exist.
    dense_bytes = 8 * ((5 + int(integrals is None)) * n**2 + 4 * n * m)
    _admission.admit(additional_bytes=max(_cross_overlap_bytes(basis, atoms), dense_bytes))
    cross = _cross_ao_overlap(basis, atoms)
    _, x, _ = _orthonormal_frame(basis, integrals, lindep)
    projected = x.T @ cross
    del cross
    weight = min(1.0, float(np.min(np.sum(projected**2, axis=0))))
    projected *= np.sqrt(0.5 * electrons)
    factor = np.ascontiguousarray(x @ projected)
    factor.setflags(write=False)
    return SCFGuess(
        occupied_coefficients=(factor,),
        initial_mo_coefficients=None,
        min_projected_weight=weight,
        geometry_basis_fingerprint=target_id,
        charge=system.charge,
        spin=system.spin,
        n_electrons=system.n_electrons,
        lindep_ao=lindep,
        is_atomic=True,
    )
