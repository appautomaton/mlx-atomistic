"""Fixed-geometry two-field electrostatic embedding comparison for PBE0 RI-TDA."""

from __future__ import annotations

import itertools
import math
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

__all__ = ["EmbeddingComparisonResult", "compare_pbe0_tda_embeddings"]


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

    state_idx = _require_pos_int(state_index, "state_index")
    if n_roots is not None:
        n_roots = _require_pos_int(n_roots, "n_roots")
        if n_roots < state_idx:
            raise ValueError(f"n_roots ({n_roots}) must be at least state_index ({state_idx})")
    spin_state = _require_spin_state(spin_state)
    n_frozen = _require_nonneg_int(n_frozen, "n_frozen")
    if system.spin != 0 or system.n_electrons % 2:
        raise ValueError("PBE0 RI-TDA comparison requires a closed-shell system")
    if n_frozen >= system.n_electrons // 2:
        raise ValueError("n_frozen must leave at least one active occupied orbital")
    min_ovlp = _require_unit_interval_float(min_overlap, "min_overlap")
    if min_ovlp == 0.0:
        raise ValueError("min_overlap must be positive")
    ambiguity_margin = _require_nonneg_float(ambiguity_margin, "ambiguity_margin")
    degeneracy_tol_ev = _require_nonneg_float(degeneracy_tol_ev, "degeneracy_tol_ev")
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
    rks_cfg = RKSConfig(
        functional="pbe0", grid_level=mol_grid.level, backend="cpu", grid_backend="cpu"
    )

    def _solve(embedded: RIIntegrals, label: str) -> tuple[RKSResult, TDDFTResult]:
        rks = run_rks(embedded, orb_basis, mol_grid, functional="pbe0", config=rks_cfg)
        if not rks.converged:
            raise ValueError(f"RI-RKS failed to converge for selection {label!r}")
        n_dim = (rks.n_occ - n_frozen) * (rks.n_mo - rks.n_occ)
        if state_idx > n_dim:
            raise ValueError(f"state_index ({state_idx}) exceeds TDA dimension ({n_dim})")
        n_solve = min(n_dim, max(state_idx + 2, 4)) if n_roots is None else n_roots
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
            backend="cpu",
            grid_backend="cpu",
        )
        if not tda.converged:
            raise ValueError(f"RI-TDA failed to converge for selection {label!r}")
        return rks, tda

    ref_rks, ref_tda = _solve(ref_ints, ref_lbl)
    tgt_rks, tgt_tda = _solve(tgt_ints, tgt_lbl)

    ref_idx = state_idx - 1
    n_frz = ref_tda.n_frozen
    n_ref_roots = int(ref_tda.excitation_energies.shape[0])
    ref_e_ha = float(ref_tda.excitation_energies[ref_idx])
    for other_idx in range(n_ref_roots):
        if other_idx != ref_idx and (
            abs(float(ref_tda.excitation_energies[other_idx]) - ref_e_ha) <= 1e-6
        ):
            raise StateTrackingError(
                f"reference state {state_idx} is degenerate with state {other_idx + 1}"
            )

    c_ref, c_tgt = ref_rks.mo_coefficients, tgt_rks.mo_coefficients
    projected_ref = project_cis_amplitudes_across_geometries(
        ref_tda.amplitudes,
        c_occ_ref=c_ref[:, n_frz : ref_rks.n_occ],
        c_vir_ref=c_ref[:, ref_rks.n_occ : ref_rks.n_mo],
        c_occ_target=c_tgt[:, n_frz : tgt_rks.n_occ],
        c_vir_target=c_tgt[:, tgt_rks.n_occ : tgt_rks.n_mo],
        ao_overlap_ref_target=vacuum.overlap,
    )
    proj_norms = np.linalg.norm(projected_ref.reshape(n_ref_roots, -1), axis=1)
    if not np.all(np.isfinite(proj_norms)) or bool(np.any(proj_norms <= 1e-12)):
        raise StateTrackingError("reference excited state has zero projection in target MO space")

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
            abs(float(tgt_tda.excitation_energies[other_idx]) - tgt_e_ha) <= 1e-6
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
            and float(tracking.overlap_matrix[other_idx, matched_idx]) >= 0.2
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
        reference_label=ref_lbl,
        target_label=tgt_lbl,
        reference_selected_indices=ref_indices,
        target_selected_indices=tgt_indices,
        reference_net_charge=ref_charge,
        target_net_charge=tgt_charge,
        reference_state_index=state_idx,
        matched_target_state_index=matched_idx + 1,
        matched_overlap=float(tracking.assigned_overlaps[ref_idx]),
        physical_overlap=physical_ovlp,
        phase_sign=phase_sign,
        reference_excitation_energy_ev=ref_e_ev,
        target_excitation_energy_ev=tgt_e_ev,
        excitation_energy_shift_ev=tgt_e_ev - ref_e_ev,
        ground_energy_shift_ha=float(tgt_rks.total_energy - ref_rks.total_energy),
        excited_total_energy_shift_ha=float(
            tgt_tda.excited_total_energies[matched_idx] - ref_tda.excited_total_energies[ref_idx]
        ),
        state_tracking=tracking,
        reference_rks=ref_rks,
        reference_tda=ref_tda,
        target_rks=tgt_rks,
        target_tda=tgt_tda,
    )
