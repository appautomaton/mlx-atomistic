"""Second-order RI-ROHF minimization and curvature screening over orbital rotations.

`_uhf_newton` applies the same search and minimizer to UHF. Everything here runs in float64 on
the CPU.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import scipy.linalg

_HOST_BUFFER_CAP_BYTES = 128 << 20
_INITIAL_RADIUS = 0.4
_MAX_RADIUS = 1.0
_TAIL_MIN_RADIUS = 0.1
_MAX_CG_ITERATIONS = 25
_PRECONDITIONER_FLOOR_HA = 0.2
_RELATIVE_CURVATURE_TOL = 1e-10
# Rounding in the total energy hides smaller changes. The energy of one determinant scatters by
# 6e-12 Ha at 11,000 Ha. A much larger limit makes the minimizer cycle near convergence.
_ENERGY_NOISE_HA = 1e-11
_CURVATURE_TOL_HA = 1e-4
_SCREEN_RESIDUAL_HA = 1e-4
_SCREEN_DIAGONAL_FLOOR_HA = 0.1
_MAX_SCREEN_PRODUCTS = 60


@dataclass(frozen=True)
class ROHFPoint:
    """Orbitals together with everything built from them.

    Attributes:
        u_orth: Orbitals in the orthonormal AO basis ``(n_mo, n_mo)``.
        mo_coeff: The same orbitals in the AO basis ``(n_ao, n_mo)``.
        f_alpha: Alpha AO Fock matrix.
        f_beta: Beta AO Fock matrix.
        f_eff_ao: Effective AO Fock matrix.
        gradient: Antisymmetric energy derivative ``dE/dK`` for the rotation
            ``mo_coeff @ expm(K)``, of shape ``(n_mo, n_mo)``.
        max_err: Largest orthonormalized orbital-gradient entry.
        e_elec: Electronic energy in Hartree.
        e_tot: Total energy in Hartree.
        energy_error: Largest expected error of ``e_tot`` from FP32 rounding, or zero for a
            float64 build.
    """

    u_orth: np.ndarray
    mo_coeff: np.ndarray
    f_alpha: np.ndarray
    f_beta: np.ndarray
    f_eff_ao: np.ndarray
    gradient: np.ndarray
    max_err: float
    e_elec: float
    e_tot: float
    energy_error: float = 0.0


class _Point(Protocol):
    """What the minimizer reads from a set of orbitals."""

    @property
    def gradient(self) -> np.ndarray: ...
    @property
    def max_err(self) -> float: ...
    @property
    def e_tot(self) -> float: ...


@dataclass(frozen=True)
class CurvatureScreen:
    """Outcome of `screen_curvature`.

    Attributes:
        status: ``"unstable"`` if a negative curvature was found, ``"marginal"`` if the
            lowest value found is within 1e-4 Ha of zero, otherwise
            ``"no_instability_found"``.
        curvature: Lowest value found in Hartree. It is an upper bound on the lowest
            Hessian eigenvalue.
        mode: Unit rotation vector of that value when ``status`` is ``"unstable"``.
        n_products: Number of Hessian products.
    """

    status: Literal["unstable", "marginal", "no_instability_found"]
    curvature: float
    mode: np.ndarray | None
    n_products: int


def rotation_pairs(n_mo: int, n_closed: int, n_alpha: int) -> tuple[np.ndarray, np.ndarray]:
    """Return row and column indices of the rotations that can change the energy.

    These are the closed-open, closed-virtual and open-virtual pairs. A rotation between
    two orbitals of equal occupation changes nothing.
    """

    block = np.zeros(n_mo, dtype=np.int64)
    block[n_closed:n_alpha] = 1
    block[n_alpha:] = 2
    return np.nonzero(block[:, None] < block[None, :])


def rotation_matrix(x: np.ndarray, pairs: tuple[np.ndarray, np.ndarray], n_mo: int) -> np.ndarray:
    """Return the antisymmetric generator whose independent entries are ``x``."""

    generator = np.zeros((n_mo, n_mo), dtype=np.float64)
    generator[pairs] = x
    return generator - generator.T


def second_order_bytes(n_ao: int, n_dim: int, *, searches: bool, moves: bool) -> int:
    """Return the storage of a curvature search and of a minimization, without exchange panels.

    `_exchange_response` needs no larger panels than a Fock build, so a forecast that covers the
    Fock build covers them. The rest is ``n_dim``-vectors, matrices of one Hessian product, and
    the points and matrix exponentials of a minimization.
    """

    vectors = 12 + (2 * min(n_dim, _MAX_SCREEN_PRODUCTS) if searches else 0)
    matrices = 12 + (20 if moves else 0)
    return 8 * (vectors * n_dim + matrices * n_ao**2)


def _exchange_response(
    b_tensor: np.ndarray, c_occ: np.ndarray, dc_occ: np.ndarray, n_closed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return alpha and beta exchange for ``dD = dc_occ @ c_occ.T + c_occ @ dc_occ.T``.

    Besides a few AO matrices this holds two panels, at most `_HOST_BUFFER_CAP_BYTES` together
    unless a single auxiliary function needs more.
    """

    n_aux, n_ao, _ = b_tensor.shape
    n_occ = c_occ.shape[1]
    p_blk = max(1, min(n_aux, _HOST_BUFFER_CAP_BYTES // max(1, 16 * n_ao * n_occ)))
    k_closed = np.zeros((n_ao, n_ao), dtype=np.float64)
    k_open = np.zeros((n_ao, n_ao), dtype=np.float64)
    # Every block writes into the same two panels, so none outlives its block.
    storage = np.empty((2, n_occ * p_blk * n_ao), dtype=np.float64)
    for p0 in range(0, n_aux, p_blk):
        block = b_tensor[p0 : p0 + p_blk]
        bp = block.shape[0]
        flat = block.reshape(bp * n_ao, n_ao)
        for panel, c in zip(storage, (c_occ, dc_occ), strict=True):
            out = panel[: n_occ * bp * n_ao].reshape(n_occ, bp * n_ao)
            np.matmul(c.T, flat.T, out=out)
        # Order (n_occ, n_aux, n_ao), so the closed and open orbitals are contiguous.
        half, d_half = storage[:, : n_occ * bp * n_ao].reshape(2, n_occ * bp, n_ao)
        split = n_closed * bp
        k_closed += d_half[:split].T @ half[:split]
        k_open += d_half[split:].T @ half[split:]
    k_beta = k_closed + k_closed.T
    return k_beta + k_open + k_open.T, k_beta


def build_rohf_hessian_product(
    c_mo: np.ndarray,
    f_alpha: np.ndarray,
    f_beta: np.ndarray,
    gradient: np.ndarray,
    b_tensor: np.ndarray,
    n_closed: int,
    n_alpha: int,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the product with the second derivative of the energy at ``c_mo``.

    The Fock matrices and the gradient must belong to these orbitals, as in `ROHFPoint`. The
    Hessian is that of ``E(c_mo @ expm(K))`` at ``K = 0``, over `rotation_pairs`. It
    is symmetric at any orbitals. The derivative of the gradient along a rotation is
    symmetric only at a stationary point, so its antisymmetric part is removed.
    """

    n_aux, n_ao, _ = b_tensor.shape
    n_mo = c_mo.shape[1]
    b_flat = b_tensor.reshape(n_aux, n_ao * n_ao)
    c_occ = np.ascontiguousarray(c_mo[:, :n_alpha])
    pairs = rotation_pairs(n_mo, n_closed, n_alpha)
    orbitals = np.arange(n_mo)
    focks_and_weights = []
    for fock, n_occ in ((f_alpha, n_alpha), (f_beta, n_closed)):
        occ = (orbitals < n_occ).astype(np.float64)
        focks_and_weights.append((c_mo.T @ fock @ c_mo, 2.0 * (occ[None, :] - occ[:, None])))

    def product(x: np.ndarray) -> np.ndarray:
        k_mat = rotation_matrix(x, pairs, n_mo)
        dc_occ = c_mo @ k_mat[:, :n_alpha]
        d_half = dc_occ @ c_occ.T + dc_occ[:, :n_closed] @ c_occ[:, :n_closed].T
        coulomb = ((b_flat @ (d_half + d_half.T).ravel()) @ b_flat).reshape(n_ao, n_ao)
        exchange = _exchange_response(b_tensor, c_occ, dc_occ, n_closed)
        out = 0.5 * (k_mat @ gradient - gradient @ k_mat)
        for (fock_mo, weight), k_spin in zip(focks_and_weights, exchange, strict=True):
            response = c_mo.T @ (coulomb - k_spin) @ c_mo
            out += weight * (fock_mo @ k_mat - k_mat @ fock_mo + response)
        return out[pairs]

    return product


def orbital_energy_differences(
    c_mo: np.ndarray, f_alpha: np.ndarray, f_beta: np.ndarray, n_closed: int, n_alpha: int
) -> np.ndarray:
    """Return the diagonal of the Hessian without its two-electron response."""

    rows, cols = rotation_pairs(c_mo.shape[1], n_closed, n_alpha)
    out = np.zeros(rows.size, dtype=np.float64)
    for fock, n_occ in ((f_alpha, n_alpha), (f_beta, n_closed)):
        diag = np.einsum("pi,pq,qi->i", c_mo, fock, c_mo, optimize=True)
        crosses = (rows < n_occ) & (cols >= n_occ)
        out += 2.0 * (diag[cols] - diag[rows]) * crosses
    return out


def _quadratic_model(
    point: ROHFPoint, b_tensor: np.ndarray, n_closed: int, n_alpha: int
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]:
    """Return the Hessian product at ``point`` and its approximate diagonal."""

    orbitals = (point.mo_coeff, point.f_alpha, point.f_beta)
    return (
        build_rohf_hessian_product(*orbitals, point.gradient, b_tensor, n_closed, n_alpha),
        orbital_energy_differences(*orbitals, n_closed, n_alpha),
    )


def screen_curvature(
    point: ROHFPoint, b_tensor: np.ndarray, n_closed: int, n_alpha: int, *, refine_mode: bool
) -> CurvatureScreen:
    """Search briefly for a rotation along which the energy falls.

    This is a Davidson search for one root over all three rotation blocks. Its values are
    upper bounds on the lowest Hessian eigenvalue, so one value below -1e-4 Ha proves a
    saddle point. A search that ends without one proves nothing.

    Args:
        point: Stationary state to examine.
        b_tensor: RI three-center tensor ``(n_aux, n_ao, n_ao)``.
        n_closed: Number of closed orbitals.
        n_alpha: Number of closed and open orbitals.
        refine_mode: Continue after the first negative value until the residual of the mode
            is a tenth of its curvature. Use this to follow the mode.
    """

    return search_negative_curvature(
        *_quadratic_model(point, b_tensor, n_closed, n_alpha), refine_mode=refine_mode
    )


def search_negative_curvature(
    product: Callable[[np.ndarray], np.ndarray],
    diagonal: np.ndarray,
    *,
    refine_mode: bool,
    relative_residual: float = 0.0,
) -> CurvatureScreen:
    """Run the search of `screen_curvature` on a Hessian given by its product and diagonal.

    ``relative_residual`` also ends the search without an instability once the residual is this
    fraction of a positive curvature.
    """

    n_dim = diagonal.size
    if n_dim == 0:
        return CurvatureScreen("no_instability_found", math.inf, None, 0)
    limit = min(n_dim, _MAX_SCREEN_PRODUCTS)
    vectors_and_images = np.empty((2, limit, n_dim), dtype=np.float64)
    n_products = 0
    basis = images = vectors_and_images[0, :0]
    # A random start has a part along every mode. A start built from the orbitals could share
    # their symmetry and miss the modes that break it.
    trial = np.random.default_rng(0).standard_normal(n_dim)
    trial /= np.maximum(diagonal, _SCREEN_DIAGONAL_FLOOR_HA)
    curvature, mode = math.inf, trial
    while n_products < limit:
        for _ in range(2):
            trial = trial - (basis @ trial) @ basis
        norm = float(np.linalg.norm(trial))
        if norm < 1e-10:
            break
        trial = trial / norm
        vectors_and_images[0, n_products] = trial
        vectors_and_images[1, n_products] = product(trial)
        n_products += 1
        basis, images = vectors_and_images[:, :n_products]
        projected = basis @ images.T
        values, vectors = scipy.linalg.eigh(0.5 * (projected + projected.T))
        curvature = float(values[0])
        mode = vectors[:, 0] @ basis
        residual = vectors[:, 0] @ images - curvature * mode
        size = float(np.linalg.norm(residual))
        if curvature < -_CURVATURE_TOL_HA:
            if not refine_mode or size < 0.1 * abs(curvature):
                break
        elif size <= max(
            min(_SCREEN_RESIDUAL_HA, curvature + _CURVATURE_TOL_HA), relative_residual * curvature
        ):
            break
        scale = diagonal - curvature
        small = np.abs(scale) < _SCREEN_DIAGONAL_FLOOR_HA
        trial = residual / np.where(small, _SCREEN_DIAGONAL_FLOOR_HA, scale)
    if curvature < -_CURVATURE_TOL_HA:
        return CurvatureScreen("unstable", curvature, mode / np.linalg.norm(mode), n_products)
    status = "marginal" if curvature <= _CURVATURE_TOL_HA else "no_instability_found"
    return CurvatureScreen(status, curvature, None, n_products)


def _trust_region_step(
    product: Callable[[np.ndarray], np.ndarray],
    gradient: np.ndarray,
    preconditioner: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, float]:
    """Minimize the quadratic model inside ``radius`` by Steihaug conjugate gradients.

    Returns the step and the energy change that the model predicts for it.
    """

    step = np.zeros_like(gradient)
    h_step = np.zeros_like(gradient)
    residual = -gradient
    z = residual / preconditioner
    direction = z
    rz = float(residual @ z)
    g_norm = float(np.linalg.norm(gradient))
    target = min(0.1, math.sqrt(g_norm)) * g_norm
    for _ in range(_MAX_CG_ITERATIONS):
        h_dir = product(direction)
        dd = float(direction @ direction)
        curvature = float(direction @ h_dir)
        # The limit scales with the direction. A fixed one reads ordinary curvature as
        # negative near convergence, where directions are very short.
        negative = curvature <= _RELATIVE_CURVATURE_TOL * dd
        alpha = math.inf if negative else rz / curvature
        if negative or float(np.linalg.norm(step + alpha * direction)) >= radius:
            sd = float(step @ direction)
            gap = radius * radius - float(step @ step)
            alpha = (-sd + math.sqrt(max(0.0, sd * sd + dd * gap))) / dd
            step = step + alpha * direction
            h_step = h_step + alpha * h_dir
            break
        step = step + alpha * direction
        h_step = h_step + alpha * h_dir
        residual = residual - alpha * h_dir
        if float(np.linalg.norm(residual)) < target:
            break
        z = residual / preconditioner
        rz_next = float(residual @ z)
        direction = z + (rz_next / rz) * direction
        rz = rz_next
    return step, float(gradient @ step + 0.5 * (step @ h_step))


def minimize_rohf_energy(
    evaluate: Callable[[np.ndarray], ROHFPoint],
    start: ROHFPoint,
    b_tensor: np.ndarray,
    n_closed: int,
    n_alpha: int,
    *,
    grad_tol: float,
    max_evaluations: int,
) -> tuple[ROHFPoint, int]:
    """Minimize the energy from ``start`` with a trust-region Newton method.

    Args:
        evaluate: Builds the `ROHFPoint` of a set of orthonormal orbitals.
        start: Starting point, built in float64.
        b_tensor: RI three-center tensor ``(n_aux, n_ao, n_ao)``.
        n_closed: Number of closed orbitals.
        n_alpha: Number of closed and open orbitals.
        grad_tol: Limit on `ROHFPoint.max_err`.
        max_evaluations: Largest number of calls to ``evaluate``.

    Returns:
        The last accepted point and the number of calls to ``evaluate``. The point is
        stationary if its ``max_err`` is within ``grad_tol``.
    """

    n_mo = start.mo_coeff.shape[1]
    pairs = rotation_pairs(n_mo, n_closed, n_alpha)
    return minimize_over_rotations(
        start,
        gradient_of=lambda point: point.gradient[pairs],
        model_at=lambda point: _quadratic_model(point, b_tensor, n_closed, n_alpha),
        rotate=lambda point, step: evaluate(
            point.u_orth @ scipy.linalg.expm(rotation_matrix(step, pairs, n_mo))
        ),
        grad_tol=grad_tol,
        max_evaluations=max_evaluations,
    )


def minimize_over_rotations[PointT: _Point](
    start: PointT,
    *,
    gradient_of: Callable[[PointT], np.ndarray],
    model_at: Callable[[PointT], tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]],
    rotate: Callable[[PointT, np.ndarray], PointT],
    grad_tol: float,
    max_evaluations: int,
) -> tuple[PointT, int]:
    """Run the minimization of `minimize_rohf_energy` for any set of orbital rotations.

    ``gradient_of`` and ``model_at`` give the gradient vector and the Hessian product with its
    diagonal at a point. ``rotate`` builds the point that a rotation vector leads to.
    """

    point = start
    n_evaluations = 0
    radius = _INITIAL_RADIUS
    model: tuple[Callable[[np.ndarray], np.ndarray], np.ndarray] | None = None
    while point.max_err > grad_tol and n_evaluations < max_evaluations:
        gradient = gradient_of(point)
        if model is None:
            product, diagonal = model_at(point)
            model = (product, np.maximum(np.abs(diagonal), _PRECONDITIONER_FLOOR_HA))
        step, predicted = _trust_region_step(model[0], gradient, model[1], radius)
        trial = rotate(point, step)
        n_evaluations += 1
        # A rejected step can be much shorter than the radius. Shrinking the radius alone would
        # then repeat the same step.
        smaller_radius = 0.25 * float(np.linalg.norm(step))
        if abs(predicted) < _ENERGY_NOISE_HA:
            accepted = np.linalg.norm(trial.gradient) < np.linalg.norm(point.gradient)
            radius = max(radius, _TAIL_MIN_RADIUS) if accepted else smaller_radius
        else:
            ratio = (trial.e_tot - point.e_tot) / predicted
            accepted = ratio > 0.05
            if not accepted:
                radius = smaller_radius
            elif ratio < 0.25:
                radius *= 0.5
            elif ratio > 0.7:
                radius = min(_MAX_RADIUS, 2.0 * radius)
        if accepted:
            point = trial
            model = None
    return point, n_evaluations
