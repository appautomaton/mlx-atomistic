"""Static, cell-periodic perturbations of a spin-paired GTH/PBE insulator."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic

import mlx.core as mx
import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.dft._gth_response import (
    local_force_response,
    local_perturbation,
    nonlocal_force_response,
    nonlocal_perturbation,
)
from mlx_atomistic.dft._memory import _compact_projector_bytes
from mlx_atomistic.dft._periodic_davidson import solve_periodic_eigenproblem
from mlx_atomistic.dft._periodic_hamiltonian import PeriodicKohnShamOperator
from mlx_atomistic.dft._periodic_models import (
    PeriodicDavidsonConfig,
    PeriodicDFTSystem,
    PeriodicSCFResult,
)
from mlx_atomistic.dft._periodic_pseudopotential import _local_workspace_bytes
from mlx_atomistic.dft._periodic_spin_validation import (
    _validate_real_density_metadata,
    _validated_real_density_array,
)
from mlx_atomistic.dft._sternheimer import _density_response, _OccupiedBlock, _solve
from mlx_atomistic.dft.gga import ProductionPBEExchangeCorrelation
from mlx_atomistic.dft.periodic_electrostatics import _ewald_force_response, _ewald_response_bytes
from mlx_atomistic.dft.periodic_forces import _validated_periodic_force_metadata
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _gth_local_potential_grid_cached,
    _ProjectorCache,
)
from mlx_atomistic.dft.potentials import hartree_potential
from mlx_atomistic.dft.pseudopotentials import PseudopotentialFormat


@dataclass(frozen=True, eq=False)
class PeriodicLinearResponse:
    """First derivatives with respect to a dimensionless perturbation amplitude.

    All arrays are read-only CPU snapshots. The force derivative includes
    local, nonlocal and ion-ion changes at fixed cell. Its negative for a unit
    Cartesian displacement in bohr is a raw force-constant column.

    Attributes:
        density_derivative: Signed density change in electrons per cubic bohr.
        orbital_derivatives: Compact complex coefficients in explicit k-point
            order, each shaped (occupied bands, active plane waves). Parallel
            transport fixes their projection onto the whole occupied space to zero.
        induced_potential: Hartree and PBE potential derivative in Hartree.
        force_derivative: Cartesian force change in Hartree per bohr.
        screened: Whether Hartree and exchange-correlation feedback was included.
        iterations: Number of coupled conjugate-gradient steps.
        relative_residual: Recomputed weighted projected residual divided by
            the right-hand side norm, or zero for the exact null perturbation.
        sampled_gap_hartree: Lowest empty minus highest occupied energy over the mesh.
        ground_residual: Largest rechecked occupied eigenpair residual in Hartree.
        electron_count_derivative: Integrated signed density change.
        occupied_overlap: Largest absolute occupied component of an orbital change.
        system_fingerprint: Identity of the unperturbed cell and ions.
    """

    density_derivative: np.ndarray
    orbital_derivatives: tuple[np.ndarray, ...]
    induced_potential: np.ndarray
    force_derivative: np.ndarray
    screened: bool
    iterations: int
    relative_residual: float
    sampled_gap_hartree: float
    ground_residual: float
    electron_count_derivative: float
    occupied_overlap: float
    system_fingerprint: str


def _validate_ground_state(system: PeriodicDFTSystem, result: PeriodicSCFResult) -> int:
    if not isinstance(system, PeriodicDFTSystem) or not isinstance(result, PeriodicSCFResult):
        raise TypeError("response requires a periodic system and its SCF result")
    if mx.default_device().type != mx.DeviceType.cpu:
        raise ValueError("periodic linear response requires the MLX CPU device")
    if (
        result.status != "converged"
        or result.numerical_status != "converged"
        or not np.isfinite(result.density_residual)
        or not 0 <= result.density_residual <= 1e-4
    ):
        raise ValueError("response requires a converged ground state within 1e-4 density residual")
    if (
        result.spin_channels
        or result._spin_mode is not None
        or result.smearing_width_hartree is not None
        or result._xc_functional_name != ProductionPBEExchangeCorrelation().name
        or result._hpsi_precision != "standard"
        or any(p.format != PseudopotentialFormat.GTH for p in system.pseudopotentials)
    ):
        raise ValueError("response requires spin-paired standard GTH/PBE with fixed occupations")
    _validated_periodic_force_metadata(system, result)
    n = int(system.electron_count / 2)
    if not result.kpoints or n < 1 or system.electron_count != 2 * n:
        raise ValueError("expected occupied k points with two electrons per band")
    ownership = result.time_reversal_ownership
    if ownership is None or len(ownership.entries) != len(result.kpoints):
        raise ValueError("response requires the original explicit k-point mesh")
    weight = 0.0
    cell = np.asarray(system.grid.cell.matrix, dtype=np.float64)
    grid_id = result.kpoints[0].basis.reciprocal_grid.fingerprint
    for index, point in enumerate(result.kpoints):
        basis = point.basis
        entry = ownership.entries[index]
        if (
            not point.eigen.converged
            or point.eigen._basis is not basis
            or point.eigen.eigenvalues.shape != (n,)
            or point.occupations != (2.0,) * n
            or point.explicit_index != index
            or point.reduced_kpoint != entry.reduced_kpoint
            or point.weight != entry.original_weight
            or not np.isfinite(point.weight)
            or point.weight <= 0
        ):
            raise ValueError("invalid occupied states, occupations or explicit k-point order")
        # Occupation metadata alone cannot detect a transplanted basis
        # and eigenstate from a different point on the same mesh.
        reduced = cell @ np.asarray(basis.kpoint_cartesian) / (2.0 * np.pi)
        if not np.allclose(reduced, point.reduced_kpoint, rtol=0.0, atol=1e-6):
            raise ValueError("SCF basis belongs to a different k point")
        if (
            basis.grid.shape != system.grid.shape
            or basis.reciprocal_grid.fingerprint != grid_id
            or not np.array_equal(basis.grid.cell.matrix, system.grid.cell.matrix)
            or basis.cutoff_hartree != result.kpoints[0].basis.cutoff_hartree
            or basis.active_count <= n
        ):
            raise ValueError("incompatible basis or no room for an empty band")
        weight += point.weight
    if not np.isclose(weight, 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("explicit k-point weights must sum to one")
    return n


def _workspace_bytes(system, result, n, moving):
    # Live orbitals per explicit k, compact Krylov vectors, FFTs, XC Hessian
    # and one set of complex128 derivative projectors. Davidson admits its
    # own one-k transient storage separately.
    counts = tuple(point.basis.active_count for point in result.kpoints)
    sites = system.grid.size
    projected = _compact_projector_bytes(
        system.pseudopotentials, counts, _ProjectorCache.DEFAULT_BUDGET_BYTES
    )
    krylov = 16 * n * (16 * sum(counts) + (len(counts) + 8) * sites)
    ionic = _ewald_response_bytes(system.grid.cell, system.ion_count) if moving else 0
    local = _local_workspace_bytes(system.grid, system.pseudopotentials)
    return 1024 * sites + krylov + 12 * projected + ionic + local


def _prepare_blocks(system, result, density, n, cache):
    """Validate the actual occupied states and measure the indirect sampled gap."""
    grid = system.grid
    basis = result.kpoints[0].basis
    local = _gth_local_potential_grid_cached(system.pseudopotentials, basis, system.positions)
    xc = ProductionPBEExchangeCorrelation().evaluate(density, grid)
    potential = local + hartree_potential(density, grid) + xc.potential
    mx.eval(potential)
    blocks = []
    highest, lowest, residual = -np.inf, np.inf, 0.0
    config = PeriodicDavidsonConfig(max_iterations=80, max_subspace_size=max(64, 3 * (n + 1)))
    for point in result.kpoints:
        basis = point.basis
        projectors = PeriodicGTHNonlocalOperator(
            system.pseudopotentials, basis, system.positions, cache=cache
        )
        operator = PeriodicKohnShamOperator._from_shared_potential(basis, potential, projectors)
        # Fixed occupations in the SCF driver retain no empty states. Solve
        # for one extra band at this density without changing the SCF result.
        check = solve_periodic_eigenproblem(operator, n_bands=n + 1, config=config)
        if not check.converged:
            raise RuntimeError("could not verify the insulating gap")
        levels = check._eigenvalues_f64
        highest = max(highest, levels[n - 1])
        lowest = min(lowest, levels[n])
        energies = point.eigen._eigenvalues_f64
        if not np.allclose(energies, levels[:n], atol=1e-4, rtol=0):
            raise ValueError("SCF levels do not match the occupied space of the final Hamiltonian")
        state, _ = basis._state_from_full(point.eigen.coefficients)
        occupied = np.array(state.values, dtype=np.complex128)
        overlap = occupied @ occupied.conj().T
        if not np.allclose(overlap, np.eye(n), atol=1e-5, rtol=0):
            raise ValueError("SCF orbitals are not orthonormal")
        # Remove storage roundoff before repeatedly applying Q = I - P.
        occupied = np.linalg.solve(np.linalg.cholesky(overlap), occupied)
        normalized = basis._state_from_compact(mx.array(occupied, dtype=mx.complex64))
        real = np.asarray(basis._to_real_compact(normalized), dtype=np.complex128)
        block = _OccupiedBlock(operator, energies, occupied, real, point.weight)
        defect = block.apply(occupied) - energies[:, None] * occupied
        error = float(np.max(np.linalg.norm(defect, axis=1)))
        if not np.isfinite(error) or error > 1e-4:
            raise ValueError("occupied residual exceeds 1e-4 Ha at the returned density")
        residual = max(residual, error)
        blocks.append(block)
    gap = float(lowest - highest)
    if not np.isfinite(gap) or gap <= max(2e-4, 10 * residual):
        raise ValueError("the sampled insulating gap is not resolved")
    reconstructed = _density_response(blocks, [b.occupied for b in blocks]) * 0.5
    if not np.allclose(reconstructed, np.asarray(density), rtol=1e-4, atol=1e-6):
        raise ValueError("SCF density and weighted occupied states disagree")
    return blocks, gap, residual


def periodic_linear_response(
    system: PeriodicDFTSystem,
    result: PeriodicSCFResult,
    *,
    local_potential: mx.array | np.ndarray | None = None,
    displacements: mx.array | np.ndarray | None = None,
    screened: bool = True,
    tolerance: float = 1e-5,
    max_iterations: int = 120,
) -> PeriodicLinearResponse:
    """Solve the static, projected Sternheimer equations at zero wavevector.

    This CPU implementation uses the production complex64 Hamiltonian,
    a float32 MLX PBE Jacobian action and double-precision Krylov arithmetic.
    It accepts a spin-paired, gapped, fixed-occupation GTH/PBE state on the
    full k mesh. Specify one or both derivatives for a fixed cell.

    Args:
        system: Original periodic system, with Cartesian positions in bohr.
        result: Converged ground state with all explicit k points retained.
        local_potential: Real periodic scalar perturbation on the FFT grid,
            in Hartree per unit amplitude. A constant has no effect.
        displacements: Real Cartesian displacement directions, in bohr per
            unit amplitude, with shape (number of ions, 3).
        screened: Include the induced Hartree and PBE potential. False gives
            the independent-particle response at fixed Hartree and XC fields.
        tolerance: Relative stopping tolerance for the projected equations.
        max_iterations: Positive bound on the coupled response iterations.

    Returns:
        Orbital, density and force derivatives, with convergence diagnostics.

    Raises:
        ValueError: For inconsistent inputs or an unresolved gap.
        RuntimeError: If the gap calculation or the linear solve fails.
    """
    if type(screened) is not bool or type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("expected boolean screened and a positive integer max_iterations")
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, int | float)
        or not 0.0 < tolerance < 1.0
    ):
        raise ValueError("tolerance must be finite and between zero and one")
    if local_potential is None and displacements is None:
        raise ValueError("specify a local potential or ionic displacements")
    n = _validate_ground_state(system, result)
    grid = system.grid
    for raw, shape, name in (
        (displacements, system.positions.shape, "displacements"),
        (local_potential, grid.shape, "local potential"),
    ):
        if raw is not None:
            _validate_real_density_metadata(raw, expected_shape=shape, label=name, context=name)
    _admission.admit(
        additional_bytes=_workspace_bytes(system, result, n, displacements is not None)
    )
    direction = (
        np.zeros_like(system.positions)
        if displacements is None
        else np.asarray(displacements, dtype=np.float64)
    )
    field = (
        np.zeros(grid.shape)
        if local_potential is None
        else np.array(local_potential, dtype=np.float64)
    )
    if not np.isfinite(direction).all() or not np.isfinite(field).all():
        raise ValueError("perturbations must be finite")
    # Remove the unobservable offset before adding a possibly much smaller
    # ionic potential. A large constant must not erase the displacement.
    with np.errstate(over="raise"):
        field -= field.flat[0]
    # Factor out the direction's amplitude in FP64. An arbitrarily small
    # but nonzero signal would otherwise disappear in the MLX FFTs.
    amplitude = max(float(np.max(abs(field))), float(np.max(abs(direction)))) or 1.0
    field /= amplitude
    direction = direction / amplitude
    next_check = monotonic() + 1.0

    def check_pressure():
        nonlocal next_check
        if monotonic() >= next_check:
            _admission.admit(additional_bytes=0, refresh=True)
            next_check = monotonic() + 1.0

    density, _ = _validated_real_density_array(
        result.density,
        expected_count=system.electron_count,
        dv=grid.dv,
        label="SCF density",
        count_message="invalid SCF density",
        min_density_tolerance=0.0,
    )
    if float(mx.min(density)) <= 1e-12:
        raise ValueError("density touches the PBE floor, response is undefined")
    with _ProjectorCache() as cache:
        blocks, gap, residual = _prepare_blocks(system, result, density, n, cache)
        check_pressure()
        basis = blocks[0].operator.basis
        if np.any(direction):
            field += local_perturbation(system, basis, direction)
        rhs = [
            -b.project(
                b.local_action(field)
                + nonlocal_perturbation(b.operator.nonlocal_operator, direction, b.occupied)
            )
            for b in blocks
        ]
        tangents, change, induced, steps, error = _solve(
            blocks,
            rhs,
            density=density,
            screened=screened,
            tolerance=tolerance,
            max_iterations=max_iterations,
            check_pressure=check_pressure,
        )
        check_pressure()
        forces = local_force_response(system, basis, direction, np.asarray(density), change)
        for b, dx in zip(blocks, tangents, strict=True):
            check_pressure()
            forces += b.weight * nonlocal_force_response(
                b.operator.nonlocal_operator, direction, b.occupied, dx
            )
        if np.any(direction):
            check_pressure()
            forces += _ewald_force_response(system.charges, system.positions, grid.cell, direction)

    with np.errstate(over="raise"):
        for array in (change, induced, forces, *tangents):
            array *= amplitude
    electron_change = float(change.sum() * grid.dv)
    overlap = max(
        float(np.max(np.abs(dx @ b.occupied.conj().T)))
        for b, dx in zip(blocks, tangents, strict=True)
    )
    if not all(np.isfinite(array).all() for array in (change, forces, induced, *tangents)):
        raise RuntimeError("nonfinite linear response")
    scale = max(1.0, float(np.sum(abs(change))) * grid.dv)
    if abs(electron_change) > 1e-5 * scale:
        raise RuntimeError("density response violates electron conservation")
    for array in (change, induced, forces, *tangents):
        array.setflags(write=False)
    return PeriodicLinearResponse(
        change,
        tuple(tangents),
        induced,
        forces,
        screened,
        steps,
        error,
        gap,
        residual,
        electron_change,
        overlap,
        system.fingerprint,
    )
