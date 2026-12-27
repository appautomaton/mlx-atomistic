"""Where a single excitation takes its electron from and where it puts it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission

__all__ = ["TransitionCharacter", "measure_transition_character"]

# Largest accepted error of a norm or an overlap. Single precision reaches it, and it moves a
# center by about a millionth of its distance from the origin.
_TOLERANCE = 1e-6
# Integrals in bohr are symmetric to rounding, unlike those of the momentum.
_SYMMETRY_TOLERANCE = 1e-8


@dataclass(frozen=True)
class TransitionCharacter:
    """Orbital pairs and mean positions of one single excitation.

    All arrays are read-only and use float64.

    Attributes:
        pair_weights: Squared singular values of the amplitudes in descending
            order, with shape ``(min(n_occ, n_vir),)``. Each is the share of one
            hole and particle orbital pair, and they add up to one.
        effective_pairs: Number of pairs that contribute, ``1 / sum(w**2)``. It is
            1 for a single pair and ``n`` for ``n`` equal weights.
        hole_center_bohr: Mean position of the hole with shape ``(3,)``, from the
            origin of the position integrals.
        particle_center_bohr: Mean position of the particle with shape ``(3,)``,
            from the same origin.
        displacement_bohr: Particle center minus hole center, with shape ``(3,)``.
        distance_bohr: Length of the displacement.
    """

    pair_weights: np.ndarray
    effective_pairs: float
    hole_center_bohr: np.ndarray
    particle_center_bohr: np.ndarray
    displacement_bohr: np.ndarray
    distance_bohr: float


def _workspace_bytes(arrays: dict[str, np.ndarray]) -> int:
    """Forecast the float64 copies and the largest stage of the analysis."""

    n_occ, n_vir = arrays["amplitudes"].shape
    n_ao = arrays["c_occ"].shape[0]
    n_pairs, n_most = min(n_occ, n_vir), max(n_occ, n_vir)
    # The three position matrices are converted one at a time.
    copied = sum(
        n_ao * n_ao if name == "dipole_ao" else array.size
        for name, array in arrays.items()
        if array.dtype != np.float64
    )
    symmetry = n_ao * n_ao
    metric = (n_ao + n_most) * n_most
    # The amplitudes, both sets of singular vectors, their scaled copies and LAPACK's work.
    decomposition = (3 * n_occ + 3 * n_vir + 10 * n_pairs) * n_pairs + 128 * (n_occ + n_vir)
    centers = 3 * n_ao * n_pairs + n_ao * n_ao
    # NumPy also reads a transposed matrix through a buffer of up to 64 KiB.
    return 8 * (copied + max(symmetry, metric, decomposition + centers)) + 98_304


def _as_float64(array: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    if not (np.isfinite(np.min(values)) and np.isfinite(np.max(values))):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _as_symmetric(array: np.ndarray, name: str) -> np.ndarray:
    values = _as_float64(array, name)
    # The difference changes sign when transposed, so its maximum is its largest magnitude.
    if not np.max(values - values.T) <= _SYMMETRY_TOLERANCE:
        raise ValueError(f"{name} must be symmetric within {_SYMMETRY_TOLERANCE:g}")
    return values


def _check_orthonormal(c_occ: np.ndarray, c_vir: np.ndarray, overlap: np.ndarray) -> None:
    """Refuse orbitals that are not orthonormal in the metric of the AO overlap."""

    def error(left: np.ndarray, product: np.ndarray, *, same: bool) -> float:
        gram = left.T @ product
        if same:
            gram.flat[:: len(gram) + 1] -= 1.0
        return max(float(np.max(gram)), -float(np.min(gram)))

    product = overlap @ c_occ
    errors = [error(c_occ, product, same=True), error(c_vir, product, same=False)]
    del product
    errors.append(error(c_vir, overlap @ c_vir, same=True))
    if not all(value <= _TOLERANCE for value in errors):
        raise ValueError(
            f"c_occ and c_vir must be orthonormal in ao_overlap within {_TOLERANCE:g}, got "
            f"errors of {errors[0]:.3g} (occupied), {errors[2]:.3g} (virtual) and "
            f"{errors[1]:.3g} (between them)"
        )


def measure_transition_character(
    amplitudes: np.ndarray,
    *,
    c_occ: np.ndarray,
    c_vir: np.ndarray,
    ao_overlap: np.ndarray,
    dipole_ao: np.ndarray,
) -> TransitionCharacter:
    """Measure the orbital pairs and the hole and particle centers of one excitation.

    The singular value decomposition of the amplitudes ``X`` gives pairs of one
    hole orbital and one particle orbital, known as natural transition orbitals,
    with weights ``w``. Each center is the average over all pairs with these
    weights. It equals the mean position in the hole density ``X @ X.T`` or in
    the particle density ``X.T @ X``. Two states of similar energy that move
    charge to different places differ in their centers even if both have one
    dominant pair.

    The analysis is for one root of a closed-shell CIS or TDA calculation with
    real orbitals. The position integrals can be reused for all roots::

        overlap = compute_overlap(basis)
        position = compute_dipole_integrals(basis)
        c = rhf.mo_coefficients
        for x in result.amplitudes:
            character = measure_transition_character(
                x,
                c_occ=c[:, n_frozen : rhf.n_occ],
                c_vir=c[:, rhf.n_occ :],
                ao_overlap=overlap,
                dipole_ao=position,
            )

    The centers describe the amplitudes alone, without the response of the other
    electrons. A short distance does not prove a local excitation, because
    charge that moves in opposite directions cancels in the average. Within a set
    of roots with equal energies, the result depends on the combination that the
    solver returned. Full linear response (``method="rpa"``), open shells and
    double excitations are not covered. Their arrays can pass the checks, so the
    caller has to keep them out.

    Args:
        amplitudes: Amplitudes ``X`` of one root with shape ``(n_occ, n_vir)`` and
            a sum of squares of one. Amplitudes that lost a part in a projection
            are refused and not scaled up.
        c_occ: Coefficients of the active occupied orbitals with shape
            ``(n_ao, n_occ)``, in the order of the rows of ``amplitudes``. Leave
            out the frozen orbitals.
        c_vir: Coefficients of the virtual orbitals with shape ``(n_ao, n_vir)``,
            in the order of the columns of ``amplitudes``.
        ao_overlap: Overlap of the basis functions with shape ``(n_ao, n_ao)``.
        dipole_ao: Position integrals ``<mu | r - O | nu>`` in bohr with shape
            ``(3, n_ao, n_ao)``, as from ``compute_dipole_integrals``. Both centers
            are measured from ``O``.

    Returns:
        A `TransitionCharacter` with the pair weights and the centers.

    Raises:
        TypeError: If an input is not a NumPy array of real numbers.
        ValueError: If a shape does not fit, a value is not finite, the
            amplitudes are not normalized, the orbitals are not orthonormal in
            ``ao_overlap`` or an AO matrix is not symmetric.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    arrays = {
        "amplitudes": amplitudes,
        "c_occ": c_occ,
        "c_vir": c_vir,
        "ao_overlap": ao_overlap,
        "dipole_ao": dipole_ao,
    }
    for name, array in arrays.items():
        if not isinstance(array, np.ndarray) or array.dtype.kind not in "iuf":
            raise TypeError(f"{name} must be a NumPy array of real numbers")
    if amplitudes.ndim != 2 or amplitudes.size == 0:
        raise ValueError(
            f"amplitudes must hold one root with shape (n_occ, n_vir), got {amplitudes.shape}"
        )
    n_occ, n_vir = amplitudes.shape
    n_ao = len(ao_overlap) if ao_overlap.ndim else 0
    for name, shape in (
        ("ao_overlap", (n_ao, n_ao)),
        ("c_occ", (n_ao, n_occ)),
        ("c_vir", (n_ao, n_vir)),
        ("dipole_ao", (3, n_ao, n_ao)),
    ):
        if arrays[name].shape != shape or n_ao == 0:
            raise ValueError(
                f"{name} must have shape {shape} for {n_ao} basis functions and amplitudes of "
                f"shape {(n_occ, n_vir)}, got {arrays[name].shape}"
            )
    _admission.admit(additional_bytes=_workspace_bytes(arrays))

    with np.errstate(over="ignore", invalid="ignore"):
        x = _as_float64(amplitudes, "amplitudes")
        norm = float(np.sum(np.square(x)))
        if not abs(norm - 1.0) <= _TOLERANCE:
            raise ValueError(
                f"the squares of the amplitudes must add up to 1 within {_TOLERANCE:g}, "
                f"got {norm:.9g}"
            )
        occupied, virtual = _as_float64(c_occ, "c_occ"), _as_float64(c_vir, "c_vir")
        _check_orthonormal(occupied, virtual, _as_symmetric(ao_overlap, "ao_overlap"))

        left, singular_values, right = np.linalg.svd(x, full_matrices=False)
        # Scaled by the singular values, the pairs add up to the weighted average.
        orbitals = occupied @ (left * singular_values), virtual @ (right.T * singular_values)
        centers = np.empty((2, 3))
        for axis in range(3):
            position = _as_symmetric(dipole_ao[axis], "dipole_ao")
            for row, orbital in enumerate(orbitals):
                centers[row, axis] = np.vdot(orbital, position @ orbital)
    if not np.all(np.isfinite(centers)):
        raise ValueError("the centers exceed the range of float64")

    weights = np.square(singular_values)
    displacement = centers[1] - centers[0]
    for array in (weights, centers, displacement):
        array.setflags(write=False)
    return TransitionCharacter(
        pair_weights=weights,
        effective_pairs=float(1.0 / np.sum(np.square(weights))),
        hole_center_bohr=centers[0],
        particle_center_bohr=centers[1],
        displacement_bohr=displacement,
        distance_bohr=float(np.linalg.norm(displacement)),
    )
