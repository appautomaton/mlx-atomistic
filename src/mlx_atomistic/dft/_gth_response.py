"""Directional derivatives of the local and separable GTH operators at fixed cell."""

from __future__ import annotations

import numpy as np

from mlx_atomistic.dft._periodic_models import PeriodicDFTSystem
from mlx_atomistic.dft.periodic_gth import (
    PeriodicGTHNonlocalOperator,
    _single_gth_local_coefficients,
)
from mlx_atomistic.dft.plane_wave import PlaneWaveBasis


def _local_terms(system: PeriodicDFTSystem, basis: PlaneWaveBasis, direction: np.ndarray):
    """Yield V_I(G) and its derivative, one ion at a time."""
    vectors = np.asarray(basis.reciprocal_vectors, dtype=np.float64)
    g2 = np.einsum("...a,...a->...", vectors, vectors)
    for pseudo, position, delta in zip(
        system.pseudopotentials, system.positions, direction, strict=True
    ):
        form = _single_gth_local_coefficients(pseudo, g2, basis.volume)
        potential = form * np.exp(-1j * (vectors @ position))
        yield vectors, potential, -1j * (vectors @ delta) * potential


def local_perturbation(
    system: PeriodicDFTSystem, basis: PlaneWaveBasis, direction: np.ndarray
) -> np.ndarray:
    """Compute the change of the external potential due to ionic motion."""
    delta = np.zeros(system.grid.shape, dtype=np.complex128)
    for _, _, change in _local_terms(system, basis, direction):
        delta += change
    return np.fft.ifftn(delta, norm="forward").real


def local_force_response(
    system: PeriodicDFTSystem,
    basis: PlaneWaveBasis,
    direction: np.ndarray,
    density: np.ndarray,
    delta_density: np.ndarray,
) -> np.ndarray:
    """Include both density relaxation and the explicit phase derivative."""
    rho = np.fft.fftn(np.asarray(density, dtype=np.float64)).conj()
    delta_rho = np.fft.fftn(delta_density).conj()
    forces = np.empty_like(direction)
    for i, (vectors, potential, change) in enumerate(_local_terms(system, basis, direction)):
        factor = (delta_rho * potential + rho * change).imag
        forces[i] = -system.grid.dv * (factor.ravel() @ vectors.reshape(-1, 3))
    return forces


def _projector_terms(operator: PeriodicGTHNonlocalOperator, direction: np.ndarray):
    """Differentiate the phase of each projector about its own center."""
    centers = np.repeat(np.arange(len(direction)), operator._per_ion_projector_counts)
    vectors = np.asarray(operator.basis.active_shifted_vectors, dtype=np.float64)
    beta = np.asarray(operator._projectors_compact(), dtype=np.complex128)
    dbeta = -1j * (direction[centers] @ vectors.T) * beta
    coupling = np.asarray(operator._flattened_coupling, dtype=np.float64)
    return centers, vectors, beta, dbeta, coupling


def nonlocal_perturbation(
    operator: PeriodicGTHNonlocalOperator, direction: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Apply d(B D B†) to the occupied states with both projector derivatives."""
    if not operator._projector_count or not np.any(direction):
        return np.zeros_like(coefficients)
    _, _, beta, dbeta, coupling = _projector_terms(operator, direction)
    overlap = beta.conj() @ coefficients.T
    change = dbeta.conj() @ coefficients.T
    return ((coupling @ overlap).T @ dbeta) + ((coupling @ change).T @ beta)


def nonlocal_force_response(
    operator: PeriodicGTHNonlocalOperator,
    direction: np.ndarray,
    coefficients: np.ndarray,
    tangent: np.ndarray,
) -> np.ndarray:
    """Return the unweighted two-electron-per-band force derivative for one k point."""
    forces = np.zeros_like(direction)
    if not operator._projector_count:
        return forces
    centers, vectors, beta, dbeta, coupling = _projector_terms(operator, direction)
    # A = B† C, dA = dB† C + B† dC. For each force component differentiate
    # -4 Re[(partial_R A)† D A], including the mixed second phase derivative.
    bra, dbra = beta.conj(), dbeta.conj()
    mixed = coupling @ (bra @ coefficients.T)
    dmixed = coupling @ (dbra @ coefficients.T + bra @ tangent.T)
    for axis in range(3):
        phase = 1j * vectors[:, axis, None]
        gradient = bra @ (phase * coefficients.T)
        dgradient = dbra @ (phase * coefficients.T) + bra @ (phase * tangent.T)
        product = dgradient.conj() * mixed + gradient.conj() * dmixed
        np.add.at(forces[:, axis], centers, -4.0 * product.real.sum(axis=1))
    return forces
