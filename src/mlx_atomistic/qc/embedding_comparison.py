"""Fixed-geometry two-field electrostatic embedding comparison for PBE0 and CAM-B3LYP RI-TDA."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.qc._ks_identity import recorded_ks_model
from mlx_atomistic.qc._validation import compute_basis_fingerprint
from mlx_atomistic.qc.basis import BasisSet, default_aux_basis, load_basis
from mlx_atomistic.qc.embedding import PointChargeField
from mlx_atomistic.qc.embedding_selection import EmbeddingShell
from mlx_atomistic.qc.excited_grad import _FP32_CLOSEROOT_REFINEMENT_GAP_HA, _min_root_gap
from mlx_atomistic.qc.integrals import RIIntegrals, build_ri_integrals
from mlx_atomistic.qc.mol_grids import GridLevel, MolecularGrid, build_molecular_grid
from mlx_atomistic.qc.mol_ks import RKSConfig, RKSResult, build_ri_b_lr_tensor, run_rks
from mlx_atomistic.qc.mol_tda_grad import RITDAGradientResult, run_ri_tda_gradient
from mlx_atomistic.qc.mol_tddft import (
    TDDFTResult,
    _require_nonneg_int,
    _require_pos_int,
    _require_spin_state,
    _ValidatedLRTensor,
    _wrap_trusted_b_lr_tensor,
    run_ri_tda,
)
from mlx_atomistic.qc.mol_xc import FunctionalSpec, resolve_functional
from mlx_atomistic.qc.molecule import MolecularSystem
from mlx_atomistic.qc.state_tracking import (
    StateTrackingError,
    StateTrackingResult,
    _require_nonneg_float,
    _require_real_float,
    _require_unit_interval_float,
    compute_cross_ao_overlap,
    match_excited_states,
    project_cis_amplitudes_across_geometries,
    resolve_tracked_root,
)

__all__ = [
    "EmbeddingBasisComparisonResult",
    "EmbeddingBasisFieldMatch",
    "EmbeddingComparisonResult",
    "EmbeddingShiftGradientResult",
    "EmbeddingSubspaceComparisonResult",
    "compare_pbe0_tda_embedding_bases",
    "compare_pbe0_tda_embedding_subspace",
    "compare_pbe0_tda_embeddings",
    "compare_tda_embedding_bases",
    "compare_tda_embedding_subspace",
    "compare_tda_embeddings",
    "compute_pbe0_tda_embedding_shift_gradient",
    "compute_tda_embedding_shift_gradient",
]

_HARTREE_TO_EV: float = 27.211386245988
_HARD_DEGENERACY_TOL_HA: float = 1e-6
_CLUSTER_MIXING_WEIGHT_TOL: float = 0.2
# The methods whose two-field shifts and shift gradients are tested here.
_METHODS: tuple[FunctionalSpec, ...] = (
    resolve_functional("pbe0"),
    resolve_functional("cam-b3lyp"),
)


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
    """Analytical QM nuclear derivative of a matched RI-TDA excitation shift.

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
    method: FunctionalSpec
    orb_basis: BasisSet
    aux_basis: str | BasisSet | None
    lr_tensor: _ValidatedLRTensor | None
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


def _require_method(functional: str | FunctionalSpec) -> FunctionalSpec:
    """Resolve a functional and refuse all but the supported ones with their own parameters."""

    method = resolve_functional(functional)
    if method not in _METHODS:
        names = " and ".join(repr(item.name) for item in _METHODS)
        raise ValueError(
            f"two-field TDA comparison supports {names} with their canonical parameters, "
            f"got {method!r}"
        )
    return method


def _build_shared_lr_tensor(
    system: MolecularSystem,
    orb_basis: BasisSet,
    aux_basis: str | BasisSet | None,
    method: FunctionalSpec,
) -> tuple[str | BasisSet | None, _ValidatedLRTensor | None]:
    """Build the long-range exchange tensor that both fields share, if ``method`` has one.

    Point charges do not change it. The auxiliary basis is resolved as `build_ri_integrals`
    resolves it, and the solver compares its fingerprint with the one of the integrals.
    """

    if method.lr_exchange_beta == 0.0:
        return aux_basis, None
    if aux_basis is None:
        aux_basis = default_aux_basis(orb_basis.name, role="jkfit")
    if isinstance(aux_basis, str):
        aux_basis = load_basis(system, aux_basis)
    omega = method.range_sep_omega_bohr_inv
    tensor = build_ri_b_lr_tensor(orb_basis, aux_basis, omega)
    return aux_basis, _wrap_trusted_b_lr_tensor(tensor, orb_basis, aux_basis, omega)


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
    lr_tensor: _ValidatedLRTensor | None,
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
        b_lr_tensor=lr_tensor,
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
    method: FunctionalSpec,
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
        raise ValueError(f"{method.name.upper()} RI-TDA comparison requires a closed-shell system")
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
    aux_basis, lr_tensor = _build_shared_lr_tensor(system, orb_basis, aux_basis, method)
    rks_cfg = (
        RKSConfig(
            functional=method,
            grid_level=mol_grid.level,
            energy_tol=1e-12,
            density_tol=1e-10,
            grad_tol=1e-10,
            backend="cpu",
            grid_backend="cpu",
        )
        if tight_for_gradient
        else RKSConfig(
            functional=method,
            grid_level=mol_grid.level,
            backend="cpu",
            grid_backend="cpu",
        )
    )
    tda_tol = 1e-10 if tight_for_gradient else 1e-7

    def _solve_side(embedded: RIIntegrals, label: str) -> tuple[RKSResult, TDDFTResult]:
        rks = run_rks(
            embedded,
            orb_basis,
            mol_grid,
            functional=method,
            b_tensor_lr=None if lr_tensor is None else lr_tensor.tensor,
            config=rks_cfg,
        )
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
            lr_tensor=lr_tensor,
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
        method=method,
        orb_basis=orb_basis,
        aux_basis=aux_basis,
        lr_tensor=lr_tensor,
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


def compare_tda_embeddings(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    functional: str | FunctionalSpec,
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
    `RIIntegrals.with_point_charges`, solves RI-RKS and RI-TDA with one functional
    separately on a shared quadrature grid, and matches the requested state by overlap in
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
        functional: Method of both fields, ``"pbe0"`` or ``"cam-b3lyp"``, with its
            canonical parameters.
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

    method = _require_method(functional)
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
        method=method,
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


def compare_tda_embedding_subspace(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    functional: str | FunctionalSpec,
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
        functional: Method of both fields, ``"pbe0"`` or ``"cam-b3lyp"``, with its
            canonical parameters.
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

    method = _require_method(functional)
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
        method=method,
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
                aux_basis=pair.aux_basis,
                lr_tensor=pair.lr_tensor,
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


def _gradient_lr_tensor(
    pair: _TwoFieldPairSolve, tda: TDDFTResult, state_index: int
) -> np.ndarray | None:
    """Return the shared long-range tensor, or ``None`` where the gradient has to build its own.

    With another root close to the selected one, the gradient refuses a tensor that it cannot
    verify, although this one is exact.
    """

    if pair.lr_tensor is None or (
        _min_root_gap(tda.excitation_energies, state_index - 1) <= _FP32_CLOSEROOT_REFINEMENT_GAP_HA
    ):
        return None
    return pair.lr_tensor.tensor


def compute_tda_embedding_shift_gradient(
    system: MolecularSystem,
    basis: str | BasisSet,
    reference_shell: EmbeddingShell,
    target_shell: EmbeddingShell,
    *,
    functional: str | FunctionalSpec,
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
    """Compute the analytical QM nuclear gradient of a matched RI-TDA shift.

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
        functional: Method of both fields, ``"pbe0"`` or ``"cam-b3lyp"``, with its
            canonical parameters.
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

    method = _require_method(functional)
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
        method=method,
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
                aux_basis=pair.aux_basis,
                lr_tensor=pair.lr_tensor,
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
        functional=pair.method,
        spin_state=pair.spin_state,
        state_index=comparison.reference_state_index,
        n_frozen=pair.n_frozen,
        aux_basis=pair.aux_basis,
        grid=pair.mol_grid,
        point_charges=reference_shell.field,
        rks_result=comparison.reference_rks,
        tda_result=comparison.reference_tda,
        integrals=pair.ref_ints,
        b_tensor_lr=_gradient_lr_tensor(
            pair, comparison.reference_tda, comparison.reference_state_index
        ),
        cpks_tol=cpks_tol_val,
        cpks_max_iter=cpks_max_iter_val,
        backend="cpu",
        grid_backend="cpu",
    )
    tgt_grad = run_ri_tda_gradient(
        system,
        pair.orb_basis,
        functional=pair.method,
        spin_state=pair.spin_state,
        state_index=comparison.matched_target_state_index,
        n_frozen=pair.n_frozen,
        aux_basis=pair.aux_basis,
        grid=pair.mol_grid,
        point_charges=target_shell.field,
        rks_result=comparison.target_rks,
        tda_result=comparison.target_tda,
        integrals=pair.tgt_ints,
        b_tensor_lr=_gradient_lr_tensor(
            pair, comparison.target_tda, comparison.matched_target_state_index
        ),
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


@dataclass(frozen=True)
class EmbeddingBasisFieldMatch:
    """Cross-basis physical state or subspace match in one embedding field.

    Singular values and outside leakage norms are overlap amplitudes in
    ``[0.0, 1.0]``. Retentions and ``captured_weight`` are mean squared
    Frobenius weights in ``[0.0, 1.0]`` invariant under signs, root
    permutations, and real orthogonal rotations within each matched subspace.

    Attributes:
        reference_basis_state_indices: Sorted one-based state indices in the reference basis.
        target_basis_state_indices: Sorted one-based state indices in the target basis.
        physical_singular_values: Descending singular values of ``overlap_block``.
        min_singular_value: Smallest physical singular value in ``[0.0, 1.0]``.
        reference_in_target_retention: Mean squared projection weight of the reference
            selection in the target active particle-hole space.
        target_in_reference_retention: Mean squared projection weight of the target
            selection in the reference active particle-hole space.
        captured_weight: Mean squared singular value ``sum(sigma^2) / k`` inside the match.
        outside_reference_max_overlap: Max overlap norm with unselected reference-basis roots.
        outside_target_max_overlap: Max overlap norm with unselected target-basis roots.
        overlap_block: Read-only ``(k, k)`` float64 transition-density overlap block.
        reference_basis_centroid_ev: Mean excitation energy of the reference selection in eV.
        target_basis_centroid_ev: Mean excitation energy of the target selection in eV.
        centroid_difference_ev: Signed ``target_basis - reference_basis`` difference in eV.
    """

    reference_basis_state_indices: tuple[int, ...]
    target_basis_state_indices: tuple[int, ...]
    physical_singular_values: tuple[float, ...]
    min_singular_value: float
    reference_in_target_retention: float
    target_in_reference_retention: float
    captured_weight: float
    outside_reference_max_overlap: float
    outside_target_max_overlap: float
    overlap_block: np.ndarray
    reference_basis_centroid_ev: float
    target_basis_centroid_ev: float
    centroid_difference_ev: float

    def __eq__(self, other: object) -> bool:
        """Compare two `EmbeddingBasisFieldMatch` instances by exact value."""

        if not isinstance(other, EmbeddingBasisFieldMatch):
            return NotImplemented
        return all(
            np.array_equal(getattr(self, f), getattr(other, f))
            if f == "overlap_block"
            else getattr(self, f) == getattr(other, f)
            for f in self.__dataclass_fields__
        )


@dataclass(frozen=True)
class EmbeddingBasisComparisonResult:
    """Solver-free comparison of two-field RI-TDA shifts across two bases.

    Basis differences follow ``target_basis - reference_basis`` on top of each
    side's ``target_field - reference_field`` shift without assuming a meV
    acceptance threshold.

    Attributes:
        reference_basis_name: Name of ``reference_basis``.
        target_basis_name: Name of ``target_basis``.
        reference_selected_indices: Shared zero-based MM row indices in the reference field.
        target_selected_indices: Shared zero-based MM row indices in the target field.
        reference_net_charge: Shared net MM charge of the reference selection in ``e``.
        target_net_charge: Shared net MM charge of the target selection in ``e``.
        subspace_rank: Number of states ``k >= 1`` in the compared state or subspace.
        reference_field_match: Verified `EmbeddingBasisFieldMatch` in the reference field.
        target_field_match: Verified `EmbeddingBasisFieldMatch` in the target field.
        reference_basis_shift_ev: Signed two-field shift in ``reference_result`` in eV.
        target_basis_shift_ev: Signed two-field shift in ``target_result`` in eV.
        shift_difference_ev: Signed ``target_basis_shift_ev - reference_basis_shift_ev`` in eV.
    """

    reference_basis_name: str
    target_basis_name: str
    reference_selected_indices: tuple[int, ...]
    target_selected_indices: tuple[int, ...]
    reference_net_charge: float
    target_net_charge: float
    subspace_rank: int
    reference_field_match: EmbeddingBasisFieldMatch
    target_field_match: EmbeddingBasisFieldMatch
    reference_basis_shift_ev: float
    target_basis_shift_ev: float
    shift_difference_ev: float


def _parse_int_tuple(values: object, name: str, *, min_value: int = 0) -> tuple[int, ...]:
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, (Sequence, np.ndarray))
        or (isinstance(values, np.ndarray) and values.ndim != 1)
    ):
        raise ValueError(f"{name} must be a 1D sequence of integers")
    items = list(values)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in items):
        raise ValueError(f"{name} must contain integers")
    parsed = tuple(int(v) for v in items)
    if any(v < min_value for v in parsed) or any(a >= b for a, b in itertools.pairwise(parsed)):
        raise ValueError(f"{name} must be strictly increasing integers >= {min_value}")
    return parsed


def _normalize_comparison_side(
    result: object,
    name: str,
) -> tuple[tuple[int, ...], tuple[int, ...], float]:
    if not isinstance(result, (EmbeddingComparisonResult, EmbeddingSubspaceComparisonResult)):
        raise ValueError(
            f"{name} must be an EmbeddingComparisonResult or EmbeddingSubspaceComparisonResult, "
            f"got {type(result).__name__}"
        )
    if not isinstance(result.reference_rks, RKSResult) or not isinstance(
        result.target_rks, RKSResult
    ):
        raise ValueError(f"{name} must contain RKSResult instances")
    if not isinstance(result.reference_tda, TDDFTResult) or not isinstance(
        result.target_tda, TDDFTResult
    ):
        raise ValueError(f"{name} must contain TDDFTResult instances")

    if isinstance(result, EmbeddingComparisonResult):
        ref_1b = (_require_pos_int(result.reference_state_index, f"{name}.reference_state_index"),)
        tgt_1b = (
            _require_pos_int(
                result.matched_target_state_index, f"{name}.matched_target_state_index"
            ),
        )
        shift_ev = _require_real_float(
            result.excitation_energy_shift_ev, f"{name}.excitation_energy_shift_ev"
        )
    else:
        ref_1b = _parse_int_tuple(
            result.reference_state_indices, f"{name}.reference_state_indices", min_value=1
        )
        tgt_1b = _parse_int_tuple(
            result.matched_target_state_indices,
            f"{name}.matched_target_state_indices",
            min_value=1,
        )
        if not ref_1b or len(ref_1b) != len(tgt_1b):
            raise ValueError(f"{name} state index clusters must be nonempty and equal in rank")
        shift_ev = _require_real_float(
            result.centroid_energy_shift_ev, f"{name}.centroid_energy_shift_ev"
        )

    r_e, t_e = result.reference_tda.excitation_energies_ev, result.target_tda.excitation_energies_ev
    if ref_1b[-1] > int(r_e.shape[0]) or tgt_1b[-1] > int(t_e.shape[0]):
        raise ValueError(f"{name} state indices exceed solved TDA root count")
    expected = float(
        np.mean([float(t_e[j - 1]) for j in tgt_1b]) - np.mean([float(r_e[i - 1]) for i in ref_1b])
    )
    if abs(shift_ev - expected) > 1e-9 * max(1.0, abs(expected)):
        raise ValueError(f"{name} recorded excitation shift disagrees with TDA energies")
    return ref_1b, tgt_1b, shift_ev


def _projection_bytes(
    n_ao: tuple[int, int], n_virt: tuple[int, int], *, n_occ: int, rank: int, n_roots: int
) -> int:
    """Forecast one field's projections. The other field reuses this space afterward."""

    (ao_a, ao_b), (virt_a, virt_b) = n_ao, n_virt
    rows = rank * n_occ * (virt_a + virt_b)
    virt_map = virt_a * virt_b
    # Each direction copies the orbital slices. It builds the occupied map, then the
    # virtual map, each through a half-transformed product, and then projects the rows.
    # Checking the projected rows for finite values adds one byte per value.
    projecting = rows + rows // 8
    shared = ao_a * (n_occ + virt_a) + ao_b * (n_occ + virt_b) + n_occ**2
    forward = max(n_occ * ao_a, virt_map + max(virt_b * ao_a, projecting))
    # The reverse direction also copies the transposed overlap and keeps the forward rows.
    reverse = max(n_occ * ao_b, virt_map + max(virt_a * ao_b, projecting))
    reverse += ao_a * ao_b + rank * n_occ * virt_b
    return 8 * (rows + max(shared + max(forward, reverse), rows + rank * n_roots))


def _verify_cross_basis_field(
    field_name: str,
    rks_ref: RKSResult,
    tda_ref: TDDFTResult,
    states_ref_1based: tuple[int, ...],
    rks_tgt: RKSResult,
    tda_tgt: TDDFTResult,
    states_tgt_1based: tuple[int, ...],
    ao_overlap: np.ndarray,
    min_ovlp: float,
    min_ret: float | None,
    margin: float,
    deg_tol: float,
) -> EmbeddingBasisFieldMatch:
    ref_cluster = tuple(i - 1 for i in states_ref_1based)
    tgt_cluster = tuple(j - 1 for j in states_tgt_1based)

    for side_tag, side_tda, side_cluster in (
        ("reference-basis", tda_ref, ref_cluster),
        ("target-basis", tda_tgt, tgt_cluster),
    ):
        n_roots = int(side_tda.excitation_energies.shape[0])
        max_ha = max(float(side_tda.excitation_energies[idx]) for idx in side_cluster)
        if n_roots < side_tda.n_occ_active * side_tda.n_virt and (
            float(np.max(side_tda.excitation_energies)) - max_ha <= _HARD_DEGENERACY_TOL_HA
        ):
            raise StateTrackingError(
                f"{side_tag} state selection reaches the top of a truncated root window "
                f"in {field_name} field. Solve more roots before comparing across bases"
            )

    k = len(ref_cluster)
    sel_ref = tda_ref.amplitudes[list(ref_cluster)]
    sel_tgt = tda_tgt.amplitudes[list(tgt_cluster)]
    eye_k = np.eye(k, dtype=np.float64)
    if not np.allclose(
        sel_ref.reshape(k, -1) @ sel_ref.reshape(k, -1).T, eye_k, rtol=0.0, atol=1e-5
    ) or not np.allclose(
        sel_tgt.reshape(k, -1) @ sel_tgt.reshape(k, -1).T, eye_k, rtol=0.0, atol=1e-5
    ):
        raise ValueError(f"selected {field_name} TDA amplitudes must be orthonormal unit vectors")

    n_frz = tda_ref.n_frozen
    c_occ_ref = rks_ref.mo_coefficients[:, n_frz : rks_ref.n_occ]
    c_vir_ref = rks_ref.mo_coefficients[:, rks_ref.n_occ : rks_ref.n_mo]
    c_occ_tgt = rks_tgt.mo_coefficients[:, n_frz : rks_tgt.n_occ]
    c_vir_tgt = rks_tgt.mo_coefficients[:, rks_tgt.n_occ : rks_tgt.n_mo]

    p12_sub = project_cis_amplitudes_across_geometries(
        sel_ref,
        c_occ_ref=c_occ_ref,
        c_vir_ref=c_vir_ref,
        c_occ_target=c_occ_tgt,
        c_vir_target=c_vir_tgt,
        ao_overlap_ref_target=ao_overlap,
    ).reshape(k, -1)
    p21_sub = project_cis_amplitudes_across_geometries(
        sel_tgt,
        c_occ_ref=c_occ_tgt,
        c_vir_ref=c_vir_tgt,
        c_occ_target=c_occ_ref,
        c_vir_target=c_vir_ref,
        ao_overlap_ref_target=ao_overlap.T,
    ).reshape(k, -1)

    ref_in_tgt_ret = min(1.0, max(0.0, float(np.sum(p12_sub * p12_sub) / k)))
    tgt_in_ref_ret = min(1.0, max(0.0, float(np.sum(p21_sub * p21_sub) / k)))
    n_roots_ref = int(tda_ref.amplitudes.shape[0])
    n_roots_tgt = int(tda_tgt.amplitudes.shape[0])
    m_ref_to_all_tgt = p12_sub @ tda_tgt.amplitudes.reshape(n_roots_tgt, -1).T
    m_all_ref_to_tgt = tda_ref.amplitudes.reshape(n_roots_ref, -1) @ p21_sub.T

    block = np.array(m_ref_to_all_tgt[:, list(tgt_cluster)], dtype=np.float64, copy=True, order="C")
    block.setflags(write=False)
    raw_svals = np.linalg.svd(block, compute_uv=False)
    svals = tuple(min(1.0, max(0.0, float(v))) for v in raw_svals)
    min_sval = float(svals[-1])
    captured = min(
        ref_in_tgt_ret, tgt_in_ref_ret, max(0.0, float(np.sum(raw_svals * raw_svals) / k))
    )
    ref_set, tgt_set = set(ref_cluster), set(tgt_cluster)
    out_ref_norms = [
        (i, min(1.0, float(np.linalg.norm(m_all_ref_to_tgt[i]))))
        for i in range(n_roots_ref)
        if i not in ref_set
    ]
    out_tgt_norms = [
        (j, min(1.0, float(np.linalg.norm(m_ref_to_all_tgt[:, j]))))
        for j in range(n_roots_tgt)
        if j not in tgt_set
    ]
    out_ref_max = max((v for _, v in out_ref_norms), default=0.0)
    out_tgt_max = max((v for _, v in out_tgt_norms), default=0.0)

    for side_tag, side_tda, side_cluster, states_1b, out_norms in (
        ("reference-basis", tda_ref, ref_cluster, states_ref_1based, out_ref_norms),
        ("target-basis", tda_tgt, tgt_cluster, states_tgt_1based, out_tgt_norms),
    ):
        for idx_in in side_cluster:
            for idx_out, leak_norm in out_norms:
                gap_ha = abs(
                    float(side_tda.excitation_energies[idx_in])
                    - float(side_tda.excitation_energies[idx_out])
                )
                gap_ev = abs(
                    float(side_tda.excitation_energies_ev[idx_in])
                    - float(side_tda.excitation_energies_ev[idx_out])
                )
                if gap_ha <= _HARD_DEGENERACY_TOL_HA or (
                    gap_ev <= deg_tol and leak_norm >= _CLUSTER_MIXING_WEIGHT_TOL
                ):
                    raise StateTrackingError(
                        f"{side_tag} selection {states_1b} splits a degenerate or mixed "
                        f"cluster with state {idx_out + 1} in {field_name} field"
                    )

    if min_sval < min_ovlp:
        raise StateTrackingError(
            f"cross-basis physical singular value {min_sval:.6f} is below "
            f"min_overlap {min_ovlp:.6f} in {field_name} field"
        )
    if min_ret is not None and min(ref_in_tgt_ret, tgt_in_ref_ret) < min_ret:
        raise StateTrackingError(
            f"cross-basis squared active-space retention ({ref_in_tgt_ret:.6f}, "
            f"{tgt_in_ref_ret:.6f}) is below min_retention {min_ret:.6f} in {field_name} field"
        )
    outside_max = max(out_ref_max, out_tgt_max)
    if min_sval - outside_max <= margin:
        raise StateTrackingError(
            f"cross-basis subspace mixes outside the matched selection in {field_name} field "
            f"(min singular value {min_sval:.6f}, outside overlap {outside_max:.6f})"
        )

    ref_cent_ev = float(np.mean([float(tda_ref.excitation_energies_ev[i]) for i in ref_cluster]))
    tgt_cent_ev = float(np.mean([float(tda_tgt.excitation_energies_ev[j]) for j in tgt_cluster]))
    return EmbeddingBasisFieldMatch(
        reference_basis_state_indices=states_ref_1based,
        target_basis_state_indices=states_tgt_1based,
        physical_singular_values=svals,
        min_singular_value=min_sval,
        reference_in_target_retention=ref_in_tgt_ret,
        target_in_reference_retention=tgt_in_ref_ret,
        captured_weight=captured,
        outside_reference_max_overlap=out_ref_max,
        outside_target_max_overlap=out_tgt_max,
        overlap_block=block,
        reference_basis_centroid_ev=ref_cent_ev,
        target_basis_centroid_ev=tgt_cent_ev,
        centroid_difference_ev=tgt_cent_ev - ref_cent_ev,
    )


def _compare_embedding_bases(
    reference_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    reference_basis: BasisSet,
    target_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    target_basis: BasisSet,
    *,
    method: FunctionalSpec | None,
    min_overlap: float,
    min_retention: float | None,
    ambiguity_margin: float,
    degeneracy_tol_ev: float,
) -> EmbeddingBasisComparisonResult:
    """Compare solved pairs. Without ``method``, the first solve names the one that all must use."""

    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    if min_ovlp == 0.0:
        raise ValueError("min_overlap must be positive")
    min_ret = (
        None
        if min_retention is None
        else _require_unit_interval_float(min_retention, "min_retention")
    )
    if min_ret == 0.0:
        raise ValueError("min_retention must be positive")
    margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    deg_tol = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")

    for b_name, basis in (("reference_basis", reference_basis), ("target_basis", target_basis)):
        if not isinstance(basis, BasisSet) or basis.role != "orbital":
            raise ValueError(f"{b_name} must be an orbital BasisSet")
    if reference_basis.spherical != target_basis.spherical:
        raise ValueError("reference_basis and target_basis must share spherical convention")
    ref_centers = {sh.atom_index: sh.center_bohr for sh in reference_basis.shells}
    tgt_centers = {sh.atom_index: sh.center_bohr for sh in target_basis.shells}
    if ref_centers.keys() != tgt_centers.keys() or any(
        not np.allclose(ref_centers[i], tgt_centers[i], rtol=0.0, atol=1e-12) for i in ref_centers
    ):
        raise ValueError("reference_basis and target_basis shell centers do not match")

    ref_1b_a, tgt_1b_a, shift_ev_a = _normalize_comparison_side(
        reference_result, "reference_result"
    )
    ref_1b_b, tgt_1b_b, shift_ev_b = _normalize_comparison_side(target_result, "target_result")
    if len(ref_1b_a) != len(ref_1b_b):
        raise ValueError(
            f"subspace rank mismatch between reference_result ({len(ref_1b_a)}) "
            f"and target_result ({len(ref_1b_b)})"
        )

    ref_sel = _parse_int_tuple(
        reference_result.reference_selected_indices, "reference_result.reference_selected_indices"
    )
    tgt_sel = _parse_int_tuple(
        reference_result.target_selected_indices, "reference_result.target_selected_indices"
    )
    if ref_sel != _parse_int_tuple(
        target_result.reference_selected_indices, "target_result.reference_selected_indices"
    ) or tgt_sel != _parse_int_tuple(
        target_result.target_selected_indices, "target_result.target_selected_indices"
    ):
        raise ValueError("reference_result and target_result selected MM indices do not match")

    ref_q = _require_real_float(
        reference_result.reference_net_charge, "reference_result.reference_net_charge"
    )
    tgt_q = _require_real_float(
        reference_result.target_net_charge, "reference_result.target_net_charge"
    )
    ref_q_b = _require_real_float(
        target_result.reference_net_charge, "target_result.reference_net_charge"
    )
    tgt_q_b = _require_real_float(
        target_result.target_net_charge, "target_result.target_net_charge"
    )
    if abs(ref_q - ref_q_b) > 1e-12 * max(1.0, abs(ref_q)) or abs(
        tgt_q - tgt_q_b
    ) > 1e-12 * max(1.0, abs(tgt_q)):
        raise ValueError("reference_result and target_result net MM charges do not match")

    if method is None:
        method = _require_method(reference_result.reference_rks.functional)
    solves = []
    for side_name, res, basis in (
        ("reference_result", reference_result, reference_basis),
        ("target_result", target_result, target_basis),
    ):
        expected_basis_fp = compute_basis_fingerprint(basis)
        if (
            res.reference_rks.aux_basis_fingerprint is None
            or res.target_rks.aux_basis_fingerprint is None
            or res.reference_rks.aux_basis_fingerprint != res.target_rks.aux_basis_fingerprint
        ):
            raise ValueError(f"{side_name} fields must share a recorded SCF auxiliary basis")
        for field_name, rks, tda in (
            ("reference", res.reference_rks, res.reference_tda),
            ("target", res.target_rks, res.target_tda),
        ):
            tag = f"{side_name}.{field_name}"
            if not rks.converged or not tda.converged:
                raise ValueError(f"{tag} solve is not converged")
            if {rks.functional, tda.functional} != {method.name} or tda.method != "tda":
                raise ValueError(f"{tag} must be a converged {method.name.upper()} TDA solve")
            if float(tda.ground_energy) != float(rks.total_energy):
                raise ValueError(f"{tag} TDDFTResult.ground_energy disagrees with RKSResult")
            if rks.basis_fingerprint != expected_basis_fp:
                raise ValueError(f"{tag} basis_fingerprint does not match supplied BasisSet")
            if rks.geometry_fingerprint is None or rks.electronic_embedding_fingerprint is None:
                raise ValueError(f"{tag} RKSResult is missing geometry or embedding provenance")
            n_roots = int(tda.excitation_energies.shape[0])
            if (
                rks.mo_coefficients.shape != (basis.n_ao, rks.n_mo)
                or not (0 <= tda.n_frozen < rks.n_occ)
                or tda.n_occ_active != rks.n_occ - tda.n_frozen
                or tda.n_virt != rks.n_mo - rks.n_occ
                or tda.n_virt <= 0
                or n_roots < 1
                or tda.excitation_energies_ev.shape != (n_roots,)
                or tda.amplitudes.shape != (n_roots, tda.n_occ_active, tda.n_virt)
            ):
                raise ValueError(f"{tag} orbital or amplitude dimensions are inconsistent")
            ks_model = recorded_ks_model(rks, tag)
            if ks_model is None or ks_model.grid_fingerprint is None:
                raise ValueError(f"{tag} RKSResult is missing ks_model grid provenance")
            if tda.scf_model is None or tda.response_model is None:
                raise ValueError(f"{tag} TDDFTResult is missing KSModel provenance")
            for m_item in (tda.scf_model, tda.response_model):
                if m_item.grid_fingerprint != ks_model.grid_fingerprint or m_item.differences_from(
                    ks_model
                ):
                    raise ValueError(f"{tag} TDDFTResult model disagrees with RKSResult.ks_model")
            solves.append((rks, tda, ks_model))

    if len({r.geometry_fingerprint for r, _, _ in solves}) != 1:
        raise ValueError("all four solves must share the exact same geometry_fingerprint")
    if len({(r.n_occ, t.n_frozen, t.n_occ_active, t.spin_state) for r, t, _ in solves}) != 1:
        raise ValueError(
            "all four solves must share identical n_occ, n_frozen, n_occ_active, and spin_state"
        )
    anchor_rks, _, anchor_model = solves[0]
    if anchor_model.functional != method:
        raise ValueError(
            f"recorded ks_model functional parameters do not match canonical {method.name!r}"
        )
    for rks, _, model in solves[1:]:
        if (
            rks.grid_points != anchor_rks.grid_points
            or model.grid_fingerprint != anchor_model.grid_fingerprint
            or model.differences_from(anchor_model, ignore_grid=False)
        ):
            raise ValueError("all four solves must share identical functional and quadrature grid")

    for field_name, r_a, r_b in (
        ("reference", reference_result.reference_rks, target_result.reference_rks),
        ("target", reference_result.target_rks, target_result.target_rks),
    ):
        if r_a.electronic_embedding_fingerprint != r_b.electronic_embedding_fingerprint:
            raise ValueError(
                f"{field_name} field electronic_embedding_fingerprint differs across basis runs"
            )
        if abs(float(r_a.nuclear_repulsion_energy) - float(r_b.nuclear_repulsion_energy)) > (
            1e-11 * max(1.0, abs(float(r_a.nuclear_repulsion_energy)))
        ):
            raise ValueError(
                f"{field_name} field nuclear_repulsion_energy differs across basis runs"
            )

    ao_overlap = compute_cross_ao_overlap(reference_basis, target_basis)
    roots, n_occ, virtuals = zip(*(tda.amplitudes.shape for _, tda, _ in solves), strict=True)
    _admission.admit(
        additional_bytes=_projection_bytes(
            ao_overlap.shape,
            (virtuals[0], virtuals[2]),
            n_occ=n_occ[0],
            rank=len(ref_1b_a),
            n_roots=sum(roots),
        )
    )
    ref_match = _verify_cross_basis_field(
        "reference",
        reference_result.reference_rks,
        reference_result.reference_tda,
        ref_1b_a,
        target_result.reference_rks,
        target_result.reference_tda,
        ref_1b_b,
        ao_overlap,
        min_ovlp,
        min_ret,
        margin,
        deg_tol,
    )
    tgt_match = _verify_cross_basis_field(
        "target",
        reference_result.target_rks,
        reference_result.target_tda,
        tgt_1b_a,
        target_result.target_rks,
        target_result.target_tda,
        tgt_1b_b,
        ao_overlap,
        min_ovlp,
        min_ret,
        margin,
        deg_tol,
    )
    return EmbeddingBasisComparisonResult(
        reference_basis_name=reference_basis.name,
        target_basis_name=target_basis.name,
        reference_selected_indices=ref_sel,
        target_selected_indices=tgt_sel,
        reference_net_charge=ref_q,
        target_net_charge=tgt_q,
        subspace_rank=len(ref_1b_a),
        reference_field_match=ref_match,
        target_field_match=tgt_match,
        reference_basis_shift_ev=shift_ev_a,
        target_basis_shift_ev=shift_ev_b,
        shift_difference_ev=shift_ev_b - shift_ev_a,
    )


def compare_tda_embedding_bases(
    reference_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    reference_basis: BasisSet,
    target_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    target_basis: BasisSet,
    *,
    min_overlap: float = 0.7,
    min_retention: float | None = None,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
) -> EmbeddingBasisComparisonResult:
    """Compare already-solved two-field RI-TDA shifts across two basis sets.

    Verifies shared geometry, charge selections, embedding, spin, frozen/active
    partitioning, functional, and quadrature grid. All four solves must use the same
    functional, PBE0 or CAM-B3LYP, with its canonical parameters. Builds the rectangular
    cross-AO overlap once via `compute_cross_ao_overlap` and projects only the
    selected state or subspace rows in each direction without running SCF, TDA,
    gradient, or three-center integral calculations.

    Overlap singular values (gated by ``min_overlap``) remain separate from
    squared retentions (optionally gated by ``min_retention``), and no meV
    acceptance limit is assumed on ``shift_difference_ev``.

    Args:
        reference_result: Solved `EmbeddingComparisonResult` or
            `EmbeddingSubspaceComparisonResult` in ``reference_basis``.
        reference_basis: Orbital `BasisSet` bound to ``reference_result``.
        target_result: Solved `EmbeddingComparisonResult` or
            `EmbeddingSubspaceComparisonResult` of matching rank in ``target_basis``.
        target_basis: Orbital `BasisSet` bound to ``target_result``.
        min_overlap: Minimum physical singular value in ``(0.0, 1.0]``. Defaults to ``0.7``.
        min_retention: Optional minimum squared retention in ``(0.0, 1.0]``.
        ambiguity_margin: Nonnegative margin between minimum singular value and
            outside leakage. Defaults to ``0.05``.
        degeneracy_tol_ev: Nonnegative energy window in eV for split-cluster checks.
            Defaults to ``1e-3``.

    Returns:
        `EmbeddingBasisComparisonResult` with per-field physical singular values,
        bidirectional squared retentions, leakage bounds, and signed
        ``target_basis - reference_basis`` shift difference in eV.

    Raises:
        ValueError: If basis roles, conventions, ranks, or provenance records disagree.
        StateTrackingError: If either field's selection hits a truncated window top,
            splits a degenerate or mixed cluster, falls below ``min_overlap`` or
            ``min_retention``, or leaks ambiguously outside the matched cluster.
        MemoryError: If the shared compute budget refuses the overlap or projections.
    """

    return _compare_embedding_bases(
        reference_result,
        reference_basis,
        target_result,
        target_basis,
        method=None,
        min_overlap=min_overlap,
        min_retention=min_retention,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
    )


def compare_pbe0_tda_embedding_bases(
    reference_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    reference_basis: BasisSet,
    target_result: EmbeddingComparisonResult | EmbeddingSubspaceComparisonResult,
    target_basis: BasisSet,
    *,
    min_overlap: float = 0.7,
    min_retention: float | None = None,
    ambiguity_margin: float = 0.05,
    degeneracy_tol_ev: float = 1e-3,
) -> EmbeddingBasisComparisonResult:
    """Compare already-solved two-field PBE0 RI-TDA shifts across two basis sets.

    Same as `compare_tda_embedding_bases`, but refuses every other functional.
    """

    return _compare_embedding_bases(
        reference_result,
        reference_basis,
        target_result,
        target_basis,
        method=_METHODS[0],
        min_overlap=min_overlap,
        min_retention=min_retention,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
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
    """Compare one PBE0 excited state across two point-charge selections.

    Same as `compare_tda_embeddings` with ``functional="pbe0"``.
    See there for the arguments, the result and the errors.
    """

    return compare_tda_embeddings(
        system,
        basis,
        reference_shell,
        target_shell,
        functional="pbe0",
        reference_label=reference_label,
        target_label=target_label,
        state_index=state_index,
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        min_overlap=min_overlap,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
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
    """Compare a PBE0 excited-state cluster across two point-charge selections.

    Same as `compare_tda_embedding_subspace` with ``functional="pbe0"``.
    See there for the arguments, the result and the errors.
    """

    return compare_tda_embedding_subspace(
        system,
        basis,
        reference_shell,
        target_shell,
        functional="pbe0",
        reference_label=reference_label,
        target_label=target_label,
        reference_state_indices=reference_state_indices,
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        min_overlap=min_overlap,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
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

    Same as `compute_tda_embedding_shift_gradient` with ``functional="pbe0"``.
    See there for the arguments, the result and the errors.
    """

    return compute_tda_embedding_shift_gradient(
        system,
        basis,
        reference_shell,
        target_shell,
        functional="pbe0",
        reference_label=reference_label,
        target_label=target_label,
        state_index=state_index,
        spin_state=spin_state,
        n_roots=n_roots,
        n_frozen=n_frozen,
        aux_basis=aux_basis,
        grid=grid,
        grid_level=grid_level,
        min_overlap=min_overlap,
        ambiguity_margin=ambiguity_margin,
        degeneracy_tol_ev=degeneracy_tol_ev,
        cpks_tol=cpks_tol,
        cpks_max_iter=cpks_max_iter,
    )
