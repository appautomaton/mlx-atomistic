"""Match one local RI-TDA excitation between two aligned molecular calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._ks_identity import recorded_ks_model, tda_reference_fingerprint
from mlx_atomistic.qc._validation import compute_basis_fingerprint
from mlx_atomistic.qc.basis import BasisSet
from mlx_atomistic.qc.mol_ks import RKSResult
from mlx_atomistic.qc.mol_tddft import _HARTREE_TO_EV, TDDFTResult, _require_pos_int
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    _require_nonneg_float,
    _require_unit_interval_float,
    compute_cross_ao_overlap,
    project_cis_amplitudes_across_geometries,
)
from mlx_atomistic.qc.transition_character import _check_orthonormal

__all__ = ["LocalTDAMatch", "match_local_tda_state"]

_Frame = tuple[BasisSet, RKSResult, TDDFTResult]
_TOL = 1e-6


@dataclass(frozen=True)
class LocalTDAMatch:
    """Mutual match of two local transition densities in their physical overlap metric.

    Attributes:
        reference_state_index: One-based reference root.
        target_state_index: One-based matched target root.
        excitation_energy_shift_ev: Target minus reference excitation energy in eV.
        physical_overlap: Absolute overlap before normalizing either projection.
        forward_retention: Squared norm retained in the target active space.
        reverse_retention: Squared norm retained in the reference active space.
        forward_overlap: Overlap after normalizing the forward projection.
        reverse_overlap: Overlap after normalizing the reverse projection.
        max_competitor: Largest absolute overlap with another solved state on either side.
        unseen_bound: Largest bound on an overlap outside either solved window.
        margin: Physical overlap minus the larger competitor or unseen bound.
    """

    reference_state_index: int
    target_state_index: int
    excitation_energy_shift_ev: float
    physical_overlap: float
    forward_retention: float
    reverse_retention: float
    forward_overlap: float
    reverse_overlap: float
    max_competitor: float
    unseen_bound: float
    margin: float


def _check_frame(frame: _Frame, name: str) -> None:
    if not isinstance(frame, tuple) or len(frame) != 3:
        raise ValueError(f"{name} must be a (BasisSet, RKSResult, TDDFTResult) tuple")
    basis, ground, roots = frame
    if not (
        isinstance(basis, BasisSet)
        and basis.role == "orbital"
        and isinstance(ground, RKSResult)
        and isinstance(roots, TDDFTResult)
    ):
        raise ValueError(f"{name} needs an orbital basis, RKS result and TDA result")
    if not (ground.converged and roots.converged and roots.method == "tda"):
        raise ValueError(f"{name} needs converged RKS and TDA results")
    if not roots.reference_stable_in_subspace:
        raise StateTrackingError(f"{name} has an excitation at or below its reference")
    model = recorded_ks_model(ground, name)
    if (
        model is None
        or roots.scf_model != model
        or roots.response_model != model
        or roots.functional != ground.functional
        or roots.ground_energy != ground.total_energy
    ):
        raise ValueError(f"{name} TDA energy or model disagrees with its RKS reference")
    n = roots.excitation_energies.size
    if (
        n == 0
        or n > roots.n_occ_active * roots.n_virt
        or ground.mo_coefficients.shape != (basis.n_ao, ground.n_mo)
        or roots.n_occ_active != ground.n_occ - roots.n_frozen
        or roots.n_virt != ground.n_mo - ground.n_occ
        or roots.amplitudes.shape != (n, roots.n_occ_active, roots.n_virt)
        or roots.y_amplitudes.shape != roots.amplitudes.shape
        or roots.excitation_energies.shape != (n,)
        or roots.excitation_energies_ev.shape != (n,)
    ):
        raise ValueError(f"{name} has inconsistent root or orbital dimensions")
    if (
        not ground.geometry_fingerprint
        or not ground.electronic_embedding_fingerprint
        or ground.basis_fingerprint != compute_basis_fingerprint(basis)
        or roots.reference_fingerprint != tda_reference_fingerprint(ground, roots.n_frozen)
    ):
        raise ValueError(f"{name} needs the original basis, field and orbitals from run_ri_tda")


def _check_metric(frame: _Frame, name: str) -> None:
    _, ground, roots = frame
    if not np.allclose(
        roots.excitation_energies_ev,
        roots.excitation_energies * _HARTREE_TO_EV,
        atol=1e-10,
        rtol=1e-12,
    ):
        raise ValueError(f"{name} has inconsistent excitation energy units")
    if np.any(roots.y_amplitudes) or not np.array_equal(roots.x_amplitudes, roots.amplitudes):
        raise ValueError(f"{name} has inconsistent TDA amplitudes")
    c = ground.mo_coefficients
    _check_orthonormal(c[:, : ground.n_occ], c[:, ground.n_occ :], ground.overlap_matrix)
    rows = roots.amplitudes.reshape(roots.amplitudes.shape[0], -1)
    gram = rows @ rows.T
    gram.flat[:: len(gram) + 1] -= 1
    if not (gram.max() <= _TOL and gram.min() >= -_TOL):
        raise ValueError(f"{name} needs orthonormal TDA roots")


def _workspace(frame: _Frame, other: _Frame) -> int:
    """Bound FP64 scratch in one direction. The other direction reuses it."""
    basis, a, x = frame
    target, b, y = other
    na, nb = basis.n_ao, target.n_ao
    roots = len(x.excitation_energies)
    # Root Gram matrix, unit conversion, X equality and AO metric checks.
    # Comparing X to the reported amplitudes needs one boolean per element.
    checks = max(roots**2, 16 * roots, (x.amplitudes.size + 7) // 8, (na + a.n_mo) * a.n_mo)
    # Contiguous orbital slices and possibly S.T, occupied and virtual maps,
    # one half-transformed product and one projection or residual at a time.
    copies = na * a.n_mo + nb * b.n_mo + na * nb
    maps = x.n_occ_active * y.n_occ_active + x.n_virt * y.n_virt
    products = max(na * b.n_mo, y.n_occ_active * x.n_virt)
    scoring = 3 * y.n_occ_active * y.n_virt + 3 * len(y.excitation_energies)
    # A contiguous copy of the transposed overlap needs its own finite check.
    project = copies + max((na * nb + 7) // 8, maps + products + scoring)
    return 8 * max(checks, project) + 65536


def _project(
    source: _Frame, dest: _Frame, i: int, cross: np.ndarray
) -> tuple[int, float, float, float, float]:
    """Score one row in the other active space, releasing it before the reverse."""
    _, a, x = source
    _, b, y = dest
    projected = project_cis_amplitudes_across_geometries(
        x.amplitudes[i],
        c_occ_ref=a.mo_coefficients[:, x.n_frozen : a.n_occ],
        c_vir_ref=a.mo_coefficients[:, a.n_occ :],
        c_occ_target=b.mo_coefficients[:, y.n_frozen : b.n_occ],
        c_vir_target=b.mo_coefficients[:, b.n_occ :],
        ao_overlap_ref_target=cross,
    ).ravel()
    rows = y.amplitudes.reshape(len(y.excitation_energies), -1)
    scores = rows @ projected
    j = int(np.argmax(np.abs(scores)))
    retention = float(projected @ projected)
    # Subtracting any vector in the solved span leaves an upper bound
    # for every unit competitor orthogonal to that span.
    unseen = float(np.linalg.norm(projected - scores @ rows))
    score = float(scores[j])
    scores[j] = 0
    rival = float(np.max(np.abs(scores)))
    if not (0 <= retention <= 1 + _TOL and math.isfinite(unseen)):
        raise ValueError("Unphysical projection onto the other active space")
    return j, score, min(1.0, retention), rival, unseen


def _check_isolation(roots: TDDFTResult, i: int, gap: float, name: str) -> None:
    energies = roots.excitation_energies_ev
    if len(energies) < roots.n_occ_active * roots.n_virt and energies[i] >= energies.max():
        raise StateTrackingError(f"{name} state reaches the top of a truncated root window")
    if any(abs(e - energies[i]) <= gap for k, e in enumerate(energies) if k != i):
        raise StateTrackingError(f"{name} state is too close to another root")


def match_local_tda_state(
    reference: _Frame,
    target: _Frame,
    *,
    state_index: int,
    min_overlap: float = 0.7,
    min_retention: float = 0.7,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
) -> LocalTDAMatch:
    """Follow one excitation across two solved RI-TDA calculations in a common frame.

    Each input is an (orbital basis, RKS result, TDA result) tuple. Occupied,
    virtual and frozen counts can differ. The transition must be the unique
    best match in both directions. Only the chosen row and its candidate
    are projected. This CPU float64 analysis performs no electronic solve.

    The caller supplies aligned geometries and checks nesting, charge
    conventions, SCF stability and numerical convergence for the intended
    observable. To isolate a region change, keep orbital and fitting basis
    families and grid settings fixed. These choices are not checked across
    regions. A match alone cannot establish that a region is large enough.

    Args:
        reference: Original basis and the paired results from run_rks and run_ri_tda.
        target: Corresponding tuple for the second calculation.
        state_index: One-based state in the reference calculation.
        min_overlap: Positive lower bound on the absolute physical overlap.
        min_retention: Positive lower bound on each squared projected norm.
        ambiguity_margin: Required lead over solved and possible omitted competitors.
        degeneracy_tol_ev: Exclude neighbors this close or closer in eV.

    Returns:
        A scalar match with the signed target minus reference gap change.

    Raises:
        ValueError: For invalid controls, mismatched orbitals, method or spin,
            or missing solver provenance.
        StateTrackingError: If the state is ambiguous or insufficiently supported.
        MemoryError: If the shared budget refuses the overlap or projection.
    """
    i = _require_pos_int(state_index, "state_index") - 1
    overlap = _require_unit_interval_float(min_overlap, "min_overlap")
    retention = _require_unit_interval_float(min_retention, "min_retention")
    if min(overlap, retention) == 0:
        raise ValueError("min_overlap and min_retention must be positive")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    gap = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")
    _check_frame(reference, "reference")
    _check_frame(target, "target")
    ba, a, x = reference
    bb, b, y = target
    if i >= len(x.excitation_energies):
        raise ValueError("state_index exceeds the reference root count")
    if x.spin_state != y.spin_state or x.response_model.differences_from(
        y.response_model, ignore_grid=True
    ):
        raise ValueError(
            "Both calculations need the same spin channel, functional and density floor"
        )
    _check_isolation(x, i, gap, "reference")
    same_basis = a.basis_fingerprint == b.basis_fingerprint
    cross_bytes = 0 if same_basis else 8 * ba.n_ao * bb.n_ao
    _admission.admit(
        additional_bytes=cross_bytes
        + max(_workspace(reference, target), _workspace(target, reference))
    )
    _check_metric(reference, "reference")
    _check_metric(target, "target")
    cross = a.overlap_matrix if same_basis else compute_cross_ao_overlap(ba, bb)
    j, signed, forward, rival_y, outside_y = _project(reference, target, i, cross)
    if abs(signed) < overlap and outside_y >= overlap:
        raise StateTrackingError(
            f"Best target overlap {abs(signed):g} is below {overlap:g}. "
            f"An omitted root could have overlap up to {outside_y:g}. "
            "Solve for more target roots before comparing"
        )
    _check_isolation(y, j, gap, "target")
    k, reverse_signed, reverse, rival_x, outside_x = _project(target, reference, j, cross.T)
    if k != i:
        raise StateTrackingError("The best match does not return to the reference state")
    if not math.isclose(signed, reverse_signed, abs_tol=1e-9):
        raise StateTrackingError("Inconsistent physical overlap in the two directions")
    raw = min(1.0, abs(signed))
    if raw < overlap or min(forward, reverse) < retention:
        raise StateTrackingError(
            f"Insufficient physical overlap ({raw:g}) or squared retention "
            f"({forward:g}, {reverse:g})"
        )
    rival = max(rival_x, rival_y)
    unseen = max(outside_x, outside_y)
    lead = raw - max(rival, unseen)
    if lead <= margin:
        raise StateTrackingError(
            f"Ambiguous transition, margin over solved and possible omitted states is {lead:g}"
        )
    return LocalTDAMatch(
        reference_state_index=i + 1,
        target_state_index=j + 1,
        excitation_energy_shift_ev=float(y.excitation_energies_ev[j] - x.excitation_energies_ev[i]),
        physical_overlap=raw,
        forward_retention=forward,
        reverse_retention=reverse,
        forward_overlap=min(1.0, raw / math.sqrt(forward)),
        reverse_overlap=min(1.0, raw / math.sqrt(reverse)),
        max_competitor=rival,
        unseen_bound=unseen,
        margin=lead,
    )
