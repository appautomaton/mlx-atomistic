"""Fixed-geometry two-field electrostatic embedding comparison for PBE0 RI-TDA."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np

from mlx_atomistic.qc.basis import BasisSet, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.mol_grids import GridLevel, MolecularGrid, build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, RKSResult, run_rks
from mlx_atomistic.qc.mol_tda_grad import RITDAGradientResult, run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import (
    TDDFTResult,
    _require_nonneg_int,
    _require_pos_int,
    _require_spin_state,
    run_ri_tda,
)
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    StateTrackingResult,
    _require_nonneg_float,
    _require_unit_interval_float,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
)

__all__ = [
    "EmbeddingComparisonResult",
    "EmbeddingShiftGradientResult",
    "EmbeddingSubspaceComparisonResult",
    "compare_pbe0_tda_embedding_subspace",
    "compare_pbe0_tda_embeddings",
    "compute_pbe0_tda_embedding_shift_gradient",
]

_HARTREE_TO_EV: float = 27.211386245988
_HARD_DEGENERACY_TOL_HA: float = 1e-6
_CLUSTER_MIXING_WEIGHT_TOL: float = 0.2


@dataclass(frozen=True)
class EmbeddingComparisonResult:
    """Matched excited-state shift between two point-charge selections on one frame.

    Energy differences follow ``target - reference``.

    Attributes:
        reference_label: Identifier of the reference charge selection.
        target_label: Identifier of the target charge selection.
        reference_selected_indices: Zero-based MM row indices in ``reference_shell``.
        target_selected_indices: Zero-based MM row indices in ``target_shell``.
        reference_net_charge: Total selected MM charge of ``reference_shell`` in ``e``.
        target_net_charge: Total selected MM charge of ``target_shell`` in ``e``.
        reference_state_index: One-based state index selected in the reference field.
        matched_target_state_index: One-based matched state index in the target field.
        matched_overlap: Unit-normalized assignment overlap from `StateTrackingResult`.
        physical_overlap: Unrenormalized transition-density overlap in the common AO
            metric ``|<T_ref, T_target>_S|``.
        phase_sign: ``+1.0`` or ``-1.0`` aligning the matched target amplitudes to the
            projected reference amplitudes.
        reference_excitation_energy_ev: Reference vertical excitation energy in eV.
        target_excitation_energy_ev: Matched target vertical excitation energy in eV.
        excitation_energy_shift_ev: Signed vertical excitation shift in eV.
        ground_energy_shift_ha: Signed ground-state RKS total energy difference in Ha.
        excited_total_energy_shift_ha: Signed matched excited-state total energy
            difference in Ha.
        state_tracking: One-to-one `StateTrackingResult` in the target MO basis.
        reference_rks: Converged reference `RKSResult`.
        reference_tda: Converged reference `TDDFTResult`.
        target_rks: Converged target `RKSResult`.
        target_tda: Converged target `TDDFTResult`.
    """

    reference_label: str
    target_label: str
    reference_selected_indices: tuple[int, ...]
    target_selected_indices: tuple[int, ...]
    reference_net_charge: float
    target_net_charge: float
    reference_state_index: int
    matched_target_state_index: int
    matched_overlap: float
    physical_overlap: float
    phase_sign: float
    reference_excitation_energy_ev: float
    target_excitation_energy_ev: float
    excitation_energy_shift_ev: float
    ground_energy_shift_ha: float
    excited_total_energy_shift_ha: float
    state_tracking: StateTrackingResult
    reference_rks: RKSResult
    reference_tda: TDDFTResult
    target_rks: RKSResult
    target_tda: TDDFTResult


@dataclass(frozen=True)
class EmbeddingSubspaceComparisonResult:
    """Matched excited-subspace shift across two point-charge selections on one frame.

    Singular values and centroid energy differences are invariant under orbital
    gauge changes, orthogonal rotations within the matched subspace, sign flips,
    and root permutations. Energy differences follow ``target - reference``.

    Attributes:
        reference_label: Identifier of the reference charge selection.
        target_label: Identifier of the target charge selection.
        reference_selected_indices: Zero-based MM row indices in ``reference_shell``.
        target_selected_indices: Zero-based MM row indices in ``target_shell``.
        reference_net_charge: Total selected MM charge of ``reference_shell`` in ``e``.
        target_net_charge: Total selected MM charge of ``target_shell`` in ``e``.
        reference_state_indices: Sorted one-based state indices in ``reference_shell``.
        matched_target_state_indices: Sorted one-based state indices of the matched
            target subspace.
        physical_singular_values: Descending singular values of the unrenormalized
            ``k x k`` common-AO subspace overlap block.
        subspace_projection_retention: Mean squared Frobenius norm ``||P_ref||_F^2 / k``
            retained in the target active particle-hole space before root truncation.
        subspace_captured_weight: Mean squared singular value ``sum(sigma^2) / k``
            captured inside ``matched_target_state_indices``.
        outside_target_max_overlap: Largest subspace overlap norm with any solved target
            root outside ``matched_target_state_indices``.
        reference_centroid_energy_ev: Mean excitation energy of the reference cluster in
            eV.
        target_centroid_energy_ev: Mean excitation energy of the matched target subspace
            in eV.
        centroid_energy_shift_ev: Signed ``target - reference`` centroid excitation
            shift in eV.
        state_tracking: Global `StateTrackingResult` in the target MO basis.
        reference_rks: Converged reference `RKSResult`.
        reference_tda: Converged reference `TDDFTResult`.
        target_rks: Converged target `RKSResult`.
        target_tda: Converged target `TDDFTResult`.
    """

    reference_label: str
    target_label: str
    reference_selected_indices: tuple[int, ...]
    target_selected_indices: tuple[int, ...]
    reference_net_charge: float
    target_net_charge: float
    reference_state_indices: tuple[int, ...]
    matched_target_state_indices: tuple[int, ...]
    physical_singular_values: tuple[float, ...]
    subspace_projection_retention: float
    subspace_captured_weight: float
    outside_target_max_overlap: float
    reference_centroid_energy_ev: float
    target_centroid_energy_ev: float
    centroid_energy_shift_ev: float
    state_tracking: StateTrackingResult
    reference_rks: RKSResult
    reference_tda: TDDFTResult
    target_rks: RKSResult
    target_tda: TDDFTResult


@dataclass(frozen=True)
class EmbeddingShiftGradientResult:
    """Analytical QM nuclear derivative of a matched PBE0 RI-TDA excitation shift.

    Differences follow ``target - reference`` at fixed external charge
    coordinates, with ground-state RKS nuclear gradients subtracted from the
    excitation-shift derivative. Per-field atomic-unit components in
    Hartree/bohr remain on ``reference_gradient`` and ``target_gradient``.

    Attributes:
        comparison: Verified single-state `EmbeddingComparisonResult` at this frame.
        excitation_shift_gradient_ev_bohr: Read-only ``(n_atoms, 3)`` float64 array
            ``d(omega_target_ev - omega_reference_ev) / dR`` in eV/bohr.
        reference_gradient: Analytical `RITDAGradientResult` in ``reference_shell``.
        target_gradient: Analytical `RITDAGradientResult` for the matched state in
            ``target_shell``.
    """

    comparison: EmbeddingComparisonResult
    excitation_shift_gradient_ev_bohr: np.ndarray
    reference_gradient: RITDAGradientResult
    target_gradient: RITDAGradientResult


@dataclass(frozen=True)
class _TwoFieldPairSolve:
    orb_basis: BasisSet
    mol_grid: MolecularGrid
    n_frozen: int
    spin_state: Literal["singlet", "triplet"]
    ref_label: str
    tgt_label: str
    ref_indices: tuple[int, ...]
    tgt_indices: tuple[int, ...]
    ref_charge: float
    tgt_charge: float
    ao_overlap: np.ndarray
    ref_ints: RIIntegrals
    tgt_ints: RIIntegrals
    ref_rks: RKSResult
    ref_tda: TDDFTResult
    tgt_rks: RKSResult
    tgt_tda: TDDFTResult


def _validate_shell(shell: object, name: str) -> tuple[tuple[int, ...], float]:
    if not isinstance(shell, EmbeddingShell) or not isinstance(shell.field, PointChargeField):
        raise ValueError(f"{name} must be an EmbeddingShell with a PointChargeField")
    if isinstance(shell.selected_indices, (str, bytes)):
        raise ValueError(f"{name}.selected_indices must be a 1D sequence of nonnegative ints")
    raw = np.asarray(shell.selected_indices, dtype=object)
    if raw.ndim != 1 or any(isinstance(item, (bool, np.bool_)) for item in raw):
        raise ValueError(f"{name}.selected_indices must be a 1D sequence of nonnegative ints")
    try:
        indices = tuple(index(item) for item in raw)
    except TypeError as exc:
        raise ValueError(
            f"{name}.selected_indices must be a 1D sequence of nonnegative ints"
        ) from exc
    if len(indices) != shell.field.n_charges:
        raise ValueError(
            f"{name}.selected_indices length ({len(indices)}) != "
            f"{name}.field.n_charges ({shell.field.n_charges})"
        )
    if any(i < 0 for i in indices) or any(a >= b for a, b in itertools.pairwise(indices)):
        raise ValueError(f"{name}.selected_indices must be strictly increasing nonnegative ints")
    if isinstance(shell.net_charge, (bool, complex, np.complexfloating)) or not isinstance(
        shell.net_charge, (int, float, np.number)
    ):
        raise ValueError(f"{name}.net_charge must be a finite real number")
    net_charge = float(shell.net_charge)
    expected = math.fsum(shell.field.charges)
    if not math.isfinite(net_charge) or abs(net_charge - expected) > 1e-12 * max(
        1.0, abs(expected)
    ):
        raise ValueError(
            f"{name}.net_charge ({net_charge:.12f}) disagrees with charge sum ({expected:.12f})"
        )
    return indices, net_charge


def _solve_tda_window(
    rks: RKSResult,
    embedded: RIIntegrals,
    *,
    system: MolecularSystem,
    orb_basis: BasisSet,
    aux_basis: str | BasisSet | None,
    mol_grid: MolecularGrid,
    n_solve: int,
    spin_state: Literal["singlet", "triplet"],
    n_frozen: int,
    label: str,
    tol: float = 1e-7,
) -> TDDFTResult:
    tda = run_ri_tda(
        rks,
        embedded,
        system=system,
        basis=orb_basis,
        aux_basis=aux_basis,
        grid=mol_grid,
        n_roots=n_solve,
        spin_state=spin_state,
        n_frozen=n_frozen,
        tol=tol,
        backend="cpu",
        grid_backend="cpu",
    )
    if not tda.converged:
        raise ValueError(f"RI-TDA failed to converge for selection {label!r}")
    return tda


def _solve_two_field_pair(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    reference_label: str,
    target_label: str,
    top_state_index: int,
    state_param: str,
    spin_state: Literal["singlet", "triplet"],
    n_roots: int | None,
    n_frozen: int,
    aux_basis: str | BasisSet | None,
    grid: MolecularGrid | None,
    grid_level: GridLevel | None,
    tight_for_gradient: bool = False,
) -> _TwoFieldPairSolve:
    for name, val in (("reference_label", reference_label), ("target_label", target_label)):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must be a nonempty string, got {val!r}")
    ref_lbl, tgt_lbl = reference_label.strip(), target_label.strip()
    if ref_lbl == tgt_lbl:
        raise ValueError(f"reference_label and target_label must be distinct, got {ref_lbl!r}")

    ref_indices, ref_charge = _validate_shell(reference_shell, "reference_shell")
    tgt_indices, tgt_charge = _validate_shell(target_shell, "target_shell")
    if reference_shell.field.include_nuc_mm != target_shell.field.include_nuc_mm:
        raise ValueError("reference_shell and target_shell must use the same include_nuc_mm")

    if n_roots is not None:
        n_roots = _require_pos_int(n_roots, "n_roots")
        if n_roots < top_state_index:
            raise ValueError(
                f"n_roots ({n_roots}) must be at least {state_param} ({top_state_index})"
            )
    spin_norm = _require_spin_state(spin_state)
    n_frz = _require_nonneg_int(n_frozen, "n_frozen")
    if not isinstance(system, MolecularSystem):
        raise ValueError(f"system must be a MolecularSystem, got {type(system).__name__}")
    if system.spin != 0 or system.n_electrons % 2 or system.n_electrons < 2:
        raise ValueError("PBE0 RI-TDA comparison requires a closed-shell system")
    if n_frz >= system.n_electrons // 2:
        raise ValueError("n_frozen must leave at least one active occupied orbital")
    if grid is not None and grid_level is not None:
        raise ValueError("pass either grid or grid_level, not both")
    orb_basis = load_basis(system, basis) if isinstance(basis, str) else basis
    if grid is not None:
        if not isinstance(grid, MolecularGrid):
            raise ValueError(f"grid must be a MolecularGrid, got {type(grid).__name__}")
        if grid.n_grid > 0 and (
            int(np.min(grid.atom_indices)) < 0 or int(np.max(grid.atom_indices)) >= system.n_atoms
        ):
            raise ValueError("grid.atom_indices out of range for system")
        mol_grid = grid
    else:
        mol_grid = build_molecular_grid(
            system, level="medium" if grid_level is None else grid_level
        )

    vacuum = build_ri_integrals(
        system, orb_basis, aux_basis=aux_basis, eri_precision="fp64", eri_backend="cpu"
    )
    ref_ints = vacuum.with_point_charges(system, orb_basis, reference_shell.field)
    tgt_ints = vacuum.with_point_charges(system, orb_basis, target_shell.field)
    rks_cfg = (
        RKSConfig(
            functional="pbe0",
            grid_level=mol_grid.level,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
            backend="cpu",
            grid_backend="cpu",
        )
        if tight_for_gradient
        else RKSConfig(
            functional="pbe0",
            grid_level=mol_grid.level,
            backend="cpu",
            grid_backend="cpu",
        )
    )
    tda_tol = 1e-10 if tight_for_gradient else 1e-7

    def _solve_side(embedded: RIIntegrals, label: str) -> tuple[RKSResult, TDDFTResult]:
        rks = run_rks(embedded, orb_basis, mol_grid, functional="pbe0", config=rks_cfg)
        if not rks.converged:
            raise ValueError(f"RI-RKS failed to converge for selection {label!r}")
        n_dim = (rks.n_occ - n_frz) * (rks.n_mo - rks.n_occ)
        if top_state_index > n_dim:
            raise ValueError(f"{state_param} ({top_state_index}) exceeds TDA dimension ({n_dim})")
        n_solve = min(n_dim, max(top_state_index + 2, 4)) if n_roots is None else n_roots
        tda = _solve_tda_window(
            rks,
            embedded,
            system=system,
            orb_basis=orb_basis,
            aux_basis=aux_basis,
            mol_grid=mol_grid,
            n_solve=n_solve,
            spin_state=spin_norm,
            n_frozen=n_frz,
            label=label,
            tol=tda_tol,
        )
        return rks, tda

    ref_rks, ref_tda = _solve_side(ref_ints, ref_lbl)
    tgt_rks, tgt_tda = _solve_side(tgt_ints, tgt_lbl)
    return _TwoFieldPairSolve(
        orb_basis=orb_basis,
        mol_grid=mol_grid,
        n_frozen=n_frz,
        spin_state=spin_norm,
        ref_label=ref_lbl,
        tgt_label=tgt_lbl,
        ref_indices=ref_indices,
        tgt_indices=tgt_indices,
        ref_charge=ref_charge,
        tgt_charge=tgt_charge,
        ao_overlap=vacuum.overlap,
        ref_ints=ref_ints,
        tgt_ints=tgt_ints,
        ref_rks=ref_rks,
        ref_tda=ref_tda,
        tgt_rks=tgt_rks,
        tgt_tda=tgt_tda,
    )


def _project_reference_amplitudes(pair: _TwoFieldPairSolve) -> np.ndarray:
    c_ref, c_tgt = pair.ref_rks.mo_coefficients, pair.tgt_rks.mo_coefficients
    n_frz = pair.n_frozen
    projected = project_cis_amplitudes_across_geometries(
        pair.ref_tda.amplitudes,
        c_occ_ref=c_ref[:, n_frz : pair.ref_rks.n_occ],
        c_vir_ref=c_ref[:, pair.ref_rks.n_occ : pair.ref_rks.n_mo],
        c_occ_target=c_tgt[:, n_frz : pair.tgt_rks.n_occ],
        c_vir_target=c_tgt[:, pair.tgt_rks.n_occ : pair.tgt_rks.n_mo],
        ao_overlap_ref_target=pair.ao_overlap,
    )
    n_ref_roots = int(pair.ref_tda.excitation_energies.shape[0])
    proj_norms = np.linalg.norm(projected.reshape(n_ref_roots, -1), axis=1)
    if not np.all(np.isfinite(proj_norms)) or bool(np.any(proj_norms <= 1e-12)):
        raise StateTrackingError("reference excited state has zero projection in target MO space")
    return projected


def _match_single_state(
    pair: _TwoFieldPairSolve,
    *,
    state_idx: int,
    tgt_tda: TDDFTResult,
    min_ovlp: float,
    ambiguity_margin: float,
    degeneracy_tol_ev: float,
) -> EmbeddingComparisonResult:
    ref_idx = state_idx - 1
    ref_tda = pair.ref_tda
    n_ref_roots = int(ref_tda.excitation_energies.shape[0])
    ref_e_ha = float(ref_tda.excitation_energies[ref_idx])
    for other_idx in range(n_ref_roots):
        if other_idx != ref_idx and (
            abs(float(ref_tda.excitation_energies[other_idx]) - ref_e_ha)
            <= _HARD_DEGENERACY_TOL_HA
        ):
            raise StateTrackingError(
                f"reference state {state_idx} is degenerate with state {other_idx + 1}"
            )

    projected_ref = _project_reference_amplitudes(pair)
    tracking = match_excited_states(
        projected_ref,
        tgt_tda.amplitudes,
        target_energies_ev=tgt_tda.excitation_energies_ev,
        min_overlap=min_ovlp,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
    )
    matched_idx, phase_sign = resolve_tracked_root(
        ref_idx, tracking, min_overlap=min_ovlp, allow_ambiguous=False
    )
    n_tgt_roots = int(tgt_tda.excitation_energies.shape[0])
    tgt_e_ha = float(tgt_tda.excitation_energies[matched_idx])
    for other_idx in range(n_tgt_roots):
        if other_idx != matched_idx and (
            abs(float(tgt_tda.excitation_energies[other_idx]) - tgt_e_ha)
            <= _HARD_DEGENERACY_TOL_HA
        ):
            raise StateTrackingError(
                f"matched target state {matched_idx + 1} is degenerate with target state "
                f"{other_idx + 1}"
            )
    ref_e_ev = float(ref_tda.excitation_energies_ev[ref_idx])
    for other_idx in range(n_ref_roots):
        if (
            other_idx != ref_idx
            and abs(float(ref_tda.excitation_energies_ev[other_idx]) - ref_e_ev)
            <= float(degeneracy_tol_ev)
            and float(tracking.overlap_matrix[other_idx, matched_idx])
            >= _CLUSTER_MIXING_WEIGHT_TOL
        ):
            raise StateTrackingError(
                f"reference state {state_idx} mixes with near-degenerate state {other_idx + 1}"
            )

    physical_ovlp = min(
        1.0, abs(float(np.sum(projected_ref[ref_idx] * tgt_tda.amplitudes[matched_idx])))
    )
    if physical_ovlp < min_ovlp:
        raise StateTrackingError(
            f"reference state {state_idx} physical overlap {physical_ovlp:.6f} "
            f"is below min_overlap {min_ovlp:.6f}"
        )

    tgt_e_ev = float(tgt_tda.excitation_energies_ev[matched_idx])
    return EmbeddingComparisonResult(
        reference_label=pair.ref_label,
        target_label=pair.tgt_label,
        reference_selected_indices=pair.ref_indices,
        target_selected_indices=pair.tgt_indices,
        reference_net_charge=pair.ref_charge,
        target_net_charge=pair.tgt_charge,
        reference_state_index=state_idx,
        matched_target_state_index=matched_idx + 1,
        matched_overlap=float(tracking.assigned_overlaps[ref_idx]),
        physical_overlap=physical_ovlp,
        phase_sign=phase_sign,
        reference_excitation_energy_ev=ref_e_ev,
        target_excitation_energy_ev=tgt_e_ev,
        excitation_energy_shift_ev=tgt_e_ev - ref_e_ev,
        ground_energy_shift_ha=float(pair.tgt_rks.total_energy - pair.ref_rks.total_energy),
        excited_total_energy_shift_ha=float(
            tgt_tda.excited_total_energies[matched_idx] - ref_tda.excited_total_energies[ref_idx]
        ),
        state_tracking=tracking,
        reference_rks=pair.ref_rks,
        reference_tda=ref_tda,
        target_rks=pair.tgt_rks,
        target_tda=tgt_tda,
    )


def compare_pbe0_tda_embeddings(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    reference_label: str,
    target_label: str,
    state_index: int = 1,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    min_overlap: float = 0.7,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
) -> EmbeddingComparisonResult:
    """Compare one excited state across two point-charge selections at fixed geometry.

    Builds the vacuum CPU float64 RI factors once, embeds each selection with
    `RIIntegrals.with_point_charges`, solves PBE0 RI-RKS and RI-TDA separately
    on a shared quadrature grid, and matches the requested state by overlap in
    the common AO metric ``vacuum.overlap``.

    Degeneracy and competing-state checks assess only the solved root window on
    each side. When the matched target state sits at the top of that window and
    higher excitations exist in the singles space, pass a larger ``n_roots`` so
    upper neighbors are included.

    Args:
        system: Fixed closed-shell QM geometry.
        basis: Orbital basis name or `BasisSet` matching ``system``.
        reference_shell: Reference charge selection from `select_embedding_shell`.
        target_shell: Target charge selection from `select_embedding_shell`.
        reference_label: Nonempty identifier for ``reference_shell``.
        target_label: Distinct nonempty identifier for ``target_shell``.
        state_index: One-based state index in ``reference_shell`` to track.
            Defaults to ``1``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_roots: Optional root count solved per field. Defaults to
            ``max(state_index + 2, 4)`` clamped to each field's TDA dimension.
        n_frozen: Number of frozen core spatial orbitals. Defaults to ``0``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional shared `MolecularGrid`. Mutually exclusive with
            ``grid_level``.
        grid_level: Optional quadrature preset when ``grid`` is omitted.
            Defaults to ``"medium"``.
        min_overlap: Minimum required state overlap in ``(0.0, 1.0]`` for both
            normalized assignment and unrenormalized common-AO overlap.
            Defaults to ``0.7``.
        ambiguity_margin: Nonnegative overlap margin for competing assignments
            and near-tied swaps. Defaults to ``0.05``.
        degeneracy_tol_ev: Nonnegative energy window in eV defining
            near-degenerate clusters. Defaults to ``1e-3``.

    Returns:
        `EmbeddingComparisonResult` with the signed ``target - reference``
        excitation energy shift in eV, matched root provenance, and selection
        metadata.

    Raises:
        ValueError: If inputs are malformed or either RKS or RI-TDA solve fails
            to converge.
        StateTrackingError: If the requested state is degenerate, loses overlap
            below ``min_overlap``, or has an ambiguous target assignment.
    """

    state_idx = _require_pos_int(state_index, "state_index")
    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    if min_ovlp == 0.0:
        raise ValueError("min_overlap must be positive")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    deg_tol = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")

    pair = _solve_two_field_pair(
        system,
        basis,
        reference_shell,
        target_shell,
        reference_label=reference_label,
        target_label=target_label,
        top_state_index=state_idx,
        state_param="state_index",
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
    )
    return _match_single_state(
        pair,
        state_idx=state_idx,
        tgt_tda=pair.tgt_tda,
        min_ovlp=min_ovlp,
        ambiguity_margin=margin,
        degeneracy_tol_ev=deg_tol,
    )


def compare_pbe0_tda_embedding_subspace(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    reference_label: str,
    target_label: str,
    reference_state_indices: Sequence[int],
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    min_overlap: float = 0.7,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
) -> EmbeddingSubspaceComparisonResult:
    """Compare an explicit excited-state cluster across two point-charge selections.

    When individual roots rotate within a degenerate or near-degenerate cluster,
    evaluates the equidimensional ``k -> k`` subspace overlap matrix in the common
    AO metric ``vacuum.overlap`` without row renormalization. Reports the ``k``
    physical singular values, active-space retention, outside-subspace leakage,
    and the invariant subspace centroid shift in eV. Fails closed if either
    cluster reaches the top of a truncated root window.

    Args:
        system: Fixed closed-shell QM geometry.
        basis: Orbital basis name or `BasisSet` matching ``system``.
        reference_shell: Reference charge selection from `select_embedding_shell`.
        target_shell: Target charge selection from `select_embedding_shell`.
        reference_label: Nonempty identifier for ``reference_shell``.
        target_label: Distinct nonempty identifier for ``target_shell``.
        reference_state_indices: Nonempty sequence of distinct one-based state
            indices in ``reference_shell`` defining the reference cluster.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_roots: Optional root count solved per field. Defaults to
            ``max(max(reference_state_indices) + 2, 4)`` clamped to the TDA
            dimension.
        n_frozen: Number of frozen core spatial orbitals. Defaults to ``0``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional shared `MolecularGrid`. Mutually exclusive with
            ``grid_level``.
        grid_level: Optional quadrature preset when ``grid`` is omitted.
            Defaults to ``"medium"``.
        min_overlap: Minimum required value in ``(0.0, 1.0]`` for the smallest
            physical singular value of the ``k x k`` subspace overlap block.
            Defaults to ``0.7``.
        ambiguity_margin: Nonnegative margin required between the smallest matched
            singular value and ``outside_target_max_overlap``. Defaults to ``0.05``.
        degeneracy_tol_ev: Nonnegative energy window in eV defining
            near-degenerate clusters. Defaults to ``1e-3``.

    Returns:
        `EmbeddingSubspaceComparisonResult` with invariant common-AO singular
        values, projection-retention diagnostics, and the signed centroid shift.

    Raises:
        ValueError: If inputs are malformed or either RKS or RI-TDA solve fails.
        StateTrackingError: If the subspace splits a degenerate or mixed cluster,
            loses a singular value below ``min_overlap``, mixes ambiguously
            outside the matched ``k``-state cluster, or reaches the top of a
            truncated root window.
    """

    if isinstance(reference_state_indices, (str, bytes)) or not isinstance(
        reference_state_indices, (Sequence, np.ndarray)
    ):
        raise ValueError("reference_state_indices must be a sequence of positive integers")
    raw_ref = list(reference_state_indices)
    if not raw_ref:
        raise ValueError("reference_state_indices must be nonempty")
    parsed_ref = tuple(_require_pos_int(item, "reference_state_indices") for item in raw_ref)
    if len(set(parsed_ref)) != len(parsed_ref):
        raise ValueError("reference_state_indices must contain distinct state indices")
    ref_1based = tuple(sorted(parsed_ref))
    ref_cluster = tuple(idx - 1 for idx in ref_1based)
    k = len(ref_cluster)

    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    if min_ovlp == 0.0:
        raise ValueError("min_overlap must be positive")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    deg_tol = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")

    pair = _solve_two_field_pair(
        system,
        basis,
        reference_shell,
        target_shell,
        reference_label=reference_label,
        target_label=target_label,
        top_state_index=ref_1based[-1],
        state_param="reference_state_indices",
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
    )
    projected_ref = _project_reference_amplitudes(pair)
    p_all = projected_ref.reshape(int(pair.ref_tda.excitation_energies.shape[0]), -1)
    p_sub = p_all[list(ref_cluster)]
    retention = min(1.0, float(np.sum(p_sub * p_sub) / k))

    tgt_tda = pair.tgt_tda
    n_tgt_dim = tgt_tda.n_occ_active * tgt_tda.n_virt
    while True:
        n_tgt_roots = int(tgt_tda.excitation_energies.shape[0])
        if n_tgt_roots < k:
            raise StateTrackingError(
                f"target_tda solved only {n_tgt_roots} root(s), need at least {k}"
            )
        v_tgt = tgt_tda.amplitudes.reshape(n_tgt_roots, -1)
        m_full = p_sub @ v_tgt.T
        col_norms = [float(np.linalg.norm(m_full[:, j])) for j in range(n_tgt_roots)]
        ranked = sorted(range(n_tgt_roots), key=lambda j: (-col_norms[j], j))
        tgt_cluster = tuple(sorted(ranked[:k]))
        n_tgt_needed = min(n_tgt_dim, tgt_cluster[-1] + 2)
        if n_roots is None and n_tgt_roots < n_tgt_needed:
            tgt_tda = _solve_tda_window(
                pair.tgt_rks,
                pair.tgt_ints,
                system=system,
                orb_basis=pair.orb_basis,
                aux_basis=aux_basis,
                mol_grid=pair.mol_grid,
                n_solve=n_tgt_needed,
                spin_state=pair.spin_state,
                n_frozen=pair.n_frozen,
                label=pair.tgt_label,
            )
            continue
        break

    ref_tda = pair.ref_tda
    n_ref_roots = int(ref_tda.excitation_energies.shape[0])
    n_ref_dim = ref_tda.n_occ_active * ref_tda.n_virt
    max_ref_e_ha = max(float(ref_tda.excitation_energies[i]) for i in ref_cluster)
    max_tgt_e_ha = max(float(tgt_tda.excitation_energies[j]) for j in tgt_cluster)
    ref_truncated = (n_ref_roots < n_ref_dim) and (
        float(np.max(ref_tda.excitation_energies)) - max_ref_e_ha <= _HARD_DEGENERACY_TOL_HA
    )
    tgt_truncated = (n_tgt_roots < n_tgt_dim) and (
        float(np.max(tgt_tda.excitation_energies)) - max_tgt_e_ha <= _HARD_DEGENERACY_TOL_HA
    )
    if ref_truncated or tgt_truncated:
        side = "reference" if ref_truncated else "target"
        raise StateTrackingError(
            f"matched {side} subspace reaches the top of a truncated root window. "
            "Increase n_roots so at least one upper state is included"
        )

    tgt_set = set(tgt_cluster)
    ref_set = set(ref_cluster)
    m_all_tgt = p_all @ v_tgt[list(tgt_cluster)].T
    for i_in in ref_cluster:
        for i_out in range(n_ref_roots):
            if i_out in ref_set:
                continue
            gap_ha = abs(
                float(ref_tda.excitation_energies[i_in])
                - float(ref_tda.excitation_energies[i_out])
            )
            gap_ev = abs(
                float(ref_tda.excitation_energies_ev[i_in])
                - float(ref_tda.excitation_energies_ev[i_out])
            )
            row_leak = float(np.linalg.norm(m_all_tgt[i_out]))
            if gap_ha <= _HARD_DEGENERACY_TOL_HA or (
                gap_ev <= deg_tol and row_leak >= _CLUSTER_MIXING_WEIGHT_TOL
            ):
                raise StateTrackingError(
                    f"reference subspace {ref_1based} splits a degenerate or mixed cluster "
                    f"with reference state {i_out + 1}"
                )

    s_sub = m_full[:, list(tgt_cluster)]
    raw_svals = np.linalg.svd(s_sub, compute_uv=False)
    svals = tuple(min(1.0, float(val)) for val in raw_svals)
    min_sval = float(svals[-1])
    captured = min(retention, float(np.sum(raw_svals * raw_svals) / k))
    outside_max = max((col_norms[j] for j in range(n_tgt_roots) if j not in tgt_set), default=0.0)

    if min_sval < min_ovlp:
        raise StateTrackingError(
            f"subspace minimum physical singular value {min_sval:.6f} is below "
            f"min_overlap {min_ovlp:.6f}"
        )
    if min_sval - outside_max <= margin:
        raise StateTrackingError(
            f"reference subspace mixes outside the matched {k}-state target cluster "
            f"(min singular value {min_sval:.6f}, outside overlap {outside_max:.6f})"
        )
    for j_in in tgt_cluster:
        for j_out in range(n_tgt_roots):
            if j_out in tgt_set:
                continue
            gap_ha = abs(
                float(tgt_tda.excitation_energies[j_in])
                - float(tgt_tda.excitation_energies[j_out])
            )
            gap_ev = abs(
                float(tgt_tda.excitation_energies_ev[j_in])
                - float(tgt_tda.excitation_energies_ev[j_out])
            )
            if gap_ha <= _HARD_DEGENERACY_TOL_HA or (
                gap_ev <= deg_tol and col_norms[j_out] >= _CLUSTER_MIXING_WEIGHT_TOL
            ):
                raise StateTrackingError(
                    f"matched target subspace {tuple(j + 1 for j in tgt_cluster)} splits a "
                    f"degenerate or mixed cluster with target state {j_out + 1}"
                )

    tracking = match_excited_states(
        projected_ref,
        tgt_tda.amplitudes,
        target_energies_ev=tgt_tda.excitation_energies_ev,
        min_overlap=min_ovlp,
        ambiguity_margin=margin,
        degeneracy_tol_ev=deg_tol,
    )
    ref_cent_ev = float(np.mean([float(ref_tda.excitation_energies_ev[i]) for i in ref_cluster]))
    tgt_cent_ev = float(np.mean([float(tgt_tda.excitation_energies_ev[j]) for j in tgt_cluster]))
    return EmbeddingSubspaceComparisonResult(
        reference_label=pair.ref_label,
        target_label=pair.tgt_label,
        reference_selected_indices=pair.ref_indices,
        target_selected_indices=pair.tgt_indices,
        reference_net_charge=pair.ref_charge,
        target_net_charge=pair.tgt_charge,
        reference_state_indices=ref_1based,
        matched_target_state_indices=tuple(j + 1 for j in tgt_cluster),
        physical_singular_values=svals,
        subspace_projection_retention=retention,
        subspace_captured_weight=captured,
        outside_target_max_overlap=outside_max,
        reference_centroid_energy_ev=ref_cent_ev,
        target_centroid_energy_ev=tgt_cent_ev,
        centroid_energy_shift_ev=tgt_cent_ev - ref_cent_ev,
        state_tracking=tracking,
        reference_rks=pair.ref_rks,
        reference_tda=ref_tda,
        target_rks=pair.tgt_rks,
        target_tda=tgt_tda,
    )


def compute_pbe0_tda_embedding_shift_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    reference_label: str,
    target_label: str,
    state_index: int = 1,
    spin_state: Literal["singlet", "triplet"] = "singlet",
    n_roots: int | None = None,
    n_frozen: int = 0,
    aux_basis: str | BasisSet | None = None,
    grid: MolecularGrid | None = None,
    grid_level: GridLevel | None = None,
    min_overlap: float = 0.7,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
    cpks_tol: float = 1e-10,
    cpks_max_iter: int = 80,
) -> EmbeddingShiftGradientResult:
    """Compute the analytical QM nuclear gradient of a matched PBE0 RI-TDA shift.

    Evaluates ``d(omega_target_ev - omega_reference_ev) / dR`` at fixed external
    point-charge coordinates in CPU float64, reusing one vacuum RI build and the
    verified `(RKSResult, TDDFTResult)` pairs across matching and gradient
    evaluation in a single call. Fails closed if either state is unconverged,
    degenerate, ambiguous, low-overlap, or seated at the top of a truncated root
    window without an upper neighbor.

    Args:
        system: Fixed closed-shell QM geometry.
        basis: Orbital basis name or `BasisSet` matching ``system``.
        reference_shell: Reference charge selection from `select_embedding_shell`.
        target_shell: Target charge selection from `select_embedding_shell`.
        reference_label: Nonempty identifier for ``reference_shell``.
        target_label: Distinct nonempty identifier for ``target_shell``.
        state_index: One-based state index in ``reference_shell`` to differentiate.
            Defaults to ``1``.
        spin_state: Spin multiplicity channel, ``"singlet"`` or ``"triplet"``.
            Defaults to ``"singlet"``.
        n_roots: Optional root count solved per field.
        n_frozen: Number of frozen core spatial orbitals. Defaults to ``0``.
        aux_basis: Optional SCF auxiliary basis name or `BasisSet`.
        grid: Optional shared `MolecularGrid`. Mutually exclusive with
            ``grid_level``.
        grid_level: Optional quadrature preset when ``grid`` is omitted.
        min_overlap: Minimum required state overlap in ``(0.0, 1.0]``. Defaults
            to ``0.7``.
        ambiguity_margin: Nonnegative overlap margin for competing assignments.
            Defaults to ``0.05``.
        degeneracy_tol_ev: Nonnegative energy window in eV defining
            near-degenerate clusters. Defaults to ``1e-3``.
        cpks_tol: CPKS Z-vector convergence threshold. Defaults to ``1e-10``.
        cpks_max_iter: Maximum CPKS Z-vector iterations. Defaults to ``80``.

    Returns:
        `EmbeddingShiftGradientResult` containing the verified single-state
        comparison, the read-only shift gradient in eV/bohr, and per-field
        `RITDAGradientResult` objects.

    Raises:
        ValueError: If inputs are malformed or any RKS, RI-TDA, or CPKS solve
            fails to converge.
        StateTrackingError: If the state is degenerate, ambiguous, low-overlap,
            or truncated at the top of the solved root window.
    """

    state_idx = _require_pos_int(state_index, "state_index")
    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    if min_ovlp == 0.0:
        raise ValueError("min_overlap must be positive")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    deg_tol = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")
    cpks_tol_val = _require_nonneg_float(cpks_tol, "cpks_tol")
    if cpks_tol_val == 0.0:
        raise ValueError("cpks_tol must be positive")
    cpks_max_iter_val = _require_pos_int(cpks_max_iter, "cpks_max_iter")

    pair = _solve_two_field_pair(
        system,
        basis,
        reference_shell,
        target_shell,
        reference_label=reference_label,
        target_label=target_label,
        top_state_index=state_idx,
        state_param="state_index",
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        tight_for_gradient=True,
    )
    tgt_tda = pair.tgt_tda
    n_tgt_dim = tgt_tda.n_occ_active * tgt_tda.n_virt
    while True:
        comparison = _match_single_state(
            pair,
            state_idx=state_idx,
            tgt_tda=tgt_tda,
            min_ovlp=min_ovlp,
            ambiguity_margin=margin,
            degeneracy_tol_ev=deg_tol,
        )
        n_tgt_needed = min(n_tgt_dim, comparison.matched_target_state_index + 1)
        if n_roots is None and int(tgt_tda.excitation_energies.shape[0]) < n_tgt_needed:
            tgt_tda = _solve_tda_window(
                pair.tgt_rks,
                pair.tgt_ints,
                system=system,
                orb_basis=pair.orb_basis,
                aux_basis=aux_basis,
                mol_grid=pair.mol_grid,
                n_solve=n_tgt_needed,
                spin_state=pair.spin_state,
                n_frozen=pair.n_frozen,
                label=pair.tgt_label,
                tol=1e-10,
            )
            continue
        break

    for side_label, side_tda, chosen_1based in (
        ("reference", comparison.reference_tda, comparison.reference_state_index),
        ("target", comparison.target_tda, comparison.matched_target_state_index),
    ):
        n_dim = side_tda.n_occ_active * side_tda.n_virt
        n_needed = min(n_dim, chosen_1based + 1)
        if int(side_tda.excitation_energies.shape[0]) < n_needed:
            raise StateTrackingError(
                f"matched {side_label} state {chosen_1based} sits at the top of a truncated "
                f"root window ({side_tda.excitation_energies.shape[0]} solved, need at least "
                f"{n_needed} to certify upper-neighbor separation)"
            )

    ref_grad = run_ri_tda_gradient(
        system,
        pair.orb_basis,
        functional="pbe0",
        spin_state=pair.spin_state,
        state_index=comparison.reference_state_index,
        n_frozen=pair.n_frozen,
        aux_basis=aux_basis,
        grid=pair.mol_grid,
        point_charges=reference_shell.field,
        rks_result=comparison.reference_rks,
        tda_result=comparison.reference_tda,
        integrals=pair.ref_ints,
        cpks_tol=cpks_tol_val,
        cpks_max_iter=cpks_max_iter_val,
        backend="cpu",
        grid_backend="cpu",
    )
    tgt_grad = run_ri_tda_gradient(
        system,
        pair.orb_basis,
        functional="pbe0",
        spin_state=pair.spin_state,
        state_index=comparison.matched_target_state_index,
        n_frozen=pair.n_frozen,
        aux_basis=aux_basis,
        grid=pair.mol_grid,
        point_charges=target_shell.field,
        rks_result=comparison.target_rks,
        tda_result=comparison.target_tda,
        integrals=pair.tgt_ints,
        cpks_tol=cpks_tol_val,
        cpks_max_iter=cpks_max_iter_val,
        backend="cpu",
        grid_backend="cpu",
    )
    if not ref_grad.cpks_converged or not tgt_grad.cpks_converged:
        raise ValueError("CPKS Z-vector solver failed to converge for embedding shift gradient")

    shift_ev_bohr = np.array(
        (tgt_grad.tda_excitation_gradient - ref_grad.tda_excitation_gradient) * _HARTREE_TO_EV,
        dtype=np.float64,
        copy=True,
        order="C",
    )
    shift_ev_bohr.setflags(write=False)
    return EmbeddingShiftGradientResult(
        comparison=comparison,
        excitation_shift_gradient_ev_bohr=shift_ev_bohr,
        reference_gradient=ref_grad,
        target_gradient=tgt_grad,
    )
