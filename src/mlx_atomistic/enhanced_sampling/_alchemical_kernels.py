"""Private pair-table builders and Beutler soft-core LJ kernels for alchemical PME."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.nonbonded import molecularly_strained_positions


@dataclass(frozen=True)
class _LERegularTable:
    """Dense ligand-environment LJ parameter table over atoms with epsilon > 0."""

    lig_indices: mx.array
    env_indices: mx.array
    inv_sigma2: mx.array
    epsilon: mx.array
    active_mask: mx.array


@dataclass(frozen=True)
class _PairLJTable:
    """Compact 1D pair table for Beutler or standard LJ evaluation."""

    atom_i: mx.array
    atom_j: mx.array
    inv_sigma2: mx.array
    epsilon: mx.array


@dataclass(frozen=True)
class _PairCoulombTable:
    """Compact 1D pair table for intra-ligand bare Coulomb restoration."""

    atom_i: mx.array
    atom_j: mx.array
    prefactor: mx.array


@dataclass(frozen=True)
class _AlchemicalLigandTables:
    """Precomputed static pair tables and dispersion tail for one ligand state."""

    le_regular: _LERegularTable | None
    ll_regular_lj: _PairLJTable | None
    le_exc_lj: _PairLJTable | None
    ll_exc_lj: _PairLJTable | None
    ll_coulomb: _PairCoulombTable | None
    ll_lj_lambda: float
    ll_lj_alpha: float
    dispersion_coefficient: float


def _pack_pair_lj_table(
    pairs: list[tuple[int, int]],
    inv_sigma2: list[float],
    epsilon: list[float],
) -> _PairLJTable | None:
    if not pairs:
        return None
    return _PairLJTable(
        atom_i=mx.array([pair[0] for pair in pairs], dtype=mx.int32),
        atom_j=mx.array([pair[1] for pair in pairs], dtype=mx.int32),
        inv_sigma2=mx.array(np.asarray(inv_sigma2, dtype=np.float32), dtype=mx.float32),
        epsilon=mx.array(np.asarray(epsilon, dtype=np.float32), dtype=mx.float32),
    )


def _openmm_dispersion_coefficient_from_arrays(
    sigma: np.ndarray,
    epsilon: np.ndarray,
    cutoff: float,
) -> float:
    """Return OpenMM's analytic long-range LJ dispersion coefficient."""

    sigma_f64 = np.asarray(sigma, dtype=np.float64)
    epsilon_f64 = np.asarray(epsilon, dtype=np.float64)
    classes, counts = np.unique(
        np.stack([sigma_f64, epsilon_f64], axis=1),
        axis=0,
        return_counts=True,
    )
    sum_sigma12 = 0.0
    sum_sigma6 = 0.0
    for first_index, ((sigma_i, epsilon_i), count_i) in enumerate(
        zip(classes, counts, strict=True)
    ):
        same_count = float(count_i * (count_i + 1) // 2)
        sigma6 = float(sigma_i) ** 6
        sum_sigma12 += same_count * float(epsilon_i) * sigma6 * sigma6
        sum_sigma6 += same_count * float(epsilon_i) * sigma6
        for (sigma_j, epsilon_j), count_j in zip(
            classes[:first_index],
            counts[:first_index],
            strict=True,
        ):
            mixed_sigma = 0.5 * (float(sigma_i) + float(sigma_j))
            mixed_epsilon = float(np.sqrt(float(epsilon_i) * float(epsilon_j)))
            mixed_count = float(count_i * count_j)
            mixed_sigma6 = mixed_sigma**6
            sum_sigma12 += mixed_count * mixed_epsilon * mixed_sigma6 * mixed_sigma6
            sum_sigma6 += mixed_count * mixed_epsilon * mixed_sigma6
    particle_count = float(sigma_f64.shape[0])
    interaction_count = particle_count * (particle_count + 1.0) / 2.0
    mean_sigma12 = sum_sigma12 / interaction_count
    mean_sigma6 = sum_sigma6 / interaction_count
    return (
        8.0
        * particle_count
        * particle_count
        * float(np.pi)
        * (mean_sigma12 / (9.0 * cutoff**9) - mean_sigma6 / (3.0 * cutoff**3))
    )


def _build_alchemical_tables(
    nonbonded: NonbondedPotential,
    *,
    lig_atoms: tuple[int, ...],
    lambda_electrostatics: float,
    lambda_lj: float,
    softcore_alpha: float,
    annihilate_electrostatics: bool,
    annihilate_sterics: bool,
) -> _AlchemicalLigandTables:
    """Build all static ligand-scoped pair tables and dispersion coefficients."""

    sigma_np = np.asarray(nonbonded.sigma, dtype=np.float64)
    eps_np = np.asarray(nonbonded.epsilon, dtype=np.float64)
    charges_np = np.asarray(nonbonded.charges, dtype=np.float64)
    n_atoms = int(sigma_np.shape[0])
    lig_set = frozenset(lig_atoms)
    env_atoms = tuple(idx for idx in range(n_atoms) if idx not in lig_set)

    topology = nonbonded.topology
    exclusion_set: frozenset[tuple[int, int]] = (
        frozenset() if topology is None else topology.exclusion_set
    )
    one_four_set: frozenset[tuple[int, int]] = (
        frozenset() if topology is None else topology.one_four_set
    )
    exc_pairs_np = np.asarray(nonbonded.exception_pairs, dtype=np.int32)
    exc_q_np = np.asarray(nonbonded.exception_charge_products, dtype=np.float64)
    exc_sig_np = np.asarray(nonbonded.exception_sigma, dtype=np.float64)
    exc_eps_np = np.asarray(nonbonded.exception_epsilon, dtype=np.float64)
    correction_pair_set = set(exclusion_set) | set(nonbonded._exception_pair_set)

    # Table 1: regular L-E LJ broadcast over atoms with epsilon > 0.
    lig_lj = [idx for idx in lig_atoms if eps_np[idx] > 0.0]
    env_lj = [idx for idx in env_atoms if eps_np[idx] > 0.0]
    le_regular: _LERegularTable | None = None
    if lig_lj and env_lj and lambda_lj > 0.0:
        lig_pos = {atom: pos for pos, atom in enumerate(lig_lj)}
        env_pos = {atom: pos for pos, atom in enumerate(env_lj)}
        le_sigma = 0.5 * (sigma_np[lig_lj][:, None] + sigma_np[env_lj][None, :])
        le_eps = np.sqrt(eps_np[lig_lj][:, None] * eps_np[env_lj][None, :])
        le_active = np.ones((len(lig_lj), len(env_lj)), dtype=bool)
        for a, b in correction_pair_set:
            if a in lig_pos and b in env_pos:
                le_active[lig_pos[a], env_pos[b]] = False
            elif b in lig_pos and a in env_pos:
                le_active[lig_pos[b], env_pos[a]] = False
        lj_14_scale = float(nonbonded.lj_one_four_scale)
        if lj_14_scale != 1.0 and one_four_set:
            for a, b in one_four_set:
                if (a, b) in correction_pair_set:
                    continue
                if a in lig_pos and b in env_pos:
                    row, col = lig_pos[a], env_pos[b]
                elif b in lig_pos and a in env_pos:
                    row, col = lig_pos[b], env_pos[a]
                else:
                    continue
                if lj_14_scale == 0.0:
                    le_active[row, col] = False
                else:
                    le_eps[row, col] *= lj_14_scale
        if np.any(le_active):
            le_regular = _LERegularTable(
                lig_indices=mx.array(lig_lj, dtype=mx.int32),
                env_indices=mx.array(env_lj, dtype=mx.int32),
                inv_sigma2=mx.array(
                    (1.0 / (le_sigma * le_sigma)).astype(np.float32),
                    dtype=mx.float32,
                ),
                epsilon=mx.array(le_eps.astype(np.float32), dtype=mx.float32),
                active_mask=mx.array(le_active),
            )

    # Table 2: regular intra-ligand L-L LJ pairs.
    ll_lj_lambda = lambda_lj if annihilate_sterics else 1.0
    ll_lj_alpha = softcore_alpha if annihilate_sterics else 0.0
    ll_lj_pairs: list[tuple[int, int]] = []
    ll_lj_inv_s2: list[float] = []
    ll_lj_eps: list[float] = []
    if ll_lj_lambda > 0.0 and len(lig_atoms) >= 2:
        lj_14_scale = float(nonbonded.lj_one_four_scale)
        for p_idx, atom_i in enumerate(lig_atoms):
            for atom_j in lig_atoms[p_idx + 1 :]:
                pair = (atom_i, atom_j)
                if pair in correction_pair_set:
                    continue
                eps_ij = math.sqrt(eps_np[atom_i] * eps_np[atom_j])
                if pair in one_four_set:
                    eps_ij *= lj_14_scale
                if eps_ij <= 0.0:
                    continue
                sigma_ij = 0.5 * (sigma_np[atom_i] + sigma_np[atom_j])
                ll_lj_pairs.append(pair)
                ll_lj_inv_s2.append(1.0 / (sigma_ij * sigma_ij))
                ll_lj_eps.append(eps_ij)

    # Table 3: exception LJ pairs involving L (split into L-E and L-L).
    le_exc_pairs: list[tuple[int, int]] = []
    le_exc_inv_s2: list[float] = []
    le_exc_eps: list[float] = []
    ll_exc_pairs: list[tuple[int, int]] = []
    ll_exc_inv_s2: list[float] = []
    ll_exc_eps: list[float] = []
    for idx in range(exc_pairs_np.shape[0]):
        atom_i = int(exc_pairs_np[idx, 0])
        atom_j = int(exc_pairs_np[idx, 1])
        eps_val = float(exc_eps_np[idx])
        sig_val = float(exc_sig_np[idx])
        if eps_val <= 0.0 or sig_val <= 0.0:
            continue
        in_i = atom_i in lig_set
        in_j = atom_j in lig_set
        if in_i and in_j and ll_lj_lambda > 0.0:
            ll_exc_pairs.append((atom_i, atom_j))
            ll_exc_inv_s2.append(1.0 / (sig_val * sig_val))
            ll_exc_eps.append(eps_val)
        elif (in_i != in_j) and lambda_lj > 0.0:
            le_exc_pairs.append((atom_i, atom_j))
            le_exc_inv_s2.append(1.0 / (sig_val * sig_val))
            le_exc_eps.append(eps_val)

    # Table 4: intra-ligand L-L Coulomb restoration for decoupling.
    elec_restore = 1.0 - lambda_electrostatics * lambda_electrostatics
    ll_coul_pairs: list[tuple[int, int]] = []
    ll_coul_qprod: list[float] = []
    if not annihilate_electrostatics and elec_restore > 0.0:
        for idx in range(exc_pairs_np.shape[0]):
            atom_i = int(exc_pairs_np[idx, 0])
            atom_j = int(exc_pairs_np[idx, 1])
            if atom_i in lig_set and atom_j in lig_set:
                q_val = elec_restore * float(exc_q_np[idx])
                if q_val != 0.0:
                    ll_coul_pairs.append((atom_i, atom_j))
                    ll_coul_qprod.append(q_val)
        coul_14_scale = float(nonbonded.coulomb_one_four_scale)
        for p_idx, atom_i in enumerate(lig_atoms):
            for atom_j in lig_atoms[p_idx + 1 :]:
                pair = (atom_i, atom_j)
                if pair in correction_pair_set:
                    continue
                q_base = charges_np[atom_i] * charges_np[atom_j]
                if pair in one_four_set:
                    q_base *= coul_14_scale
                q_val = elec_restore * q_base
                if q_val != 0.0:
                    ll_coul_pairs.append(pair)
                    ll_coul_qprod.append(q_val)
    ll_coulomb: _PairCoulombTable | None = None
    if ll_coul_pairs:
        coulomb_constant = float(nonbonded.coulomb_constant)
        ll_coulomb = _PairCoulombTable(
            atom_i=mx.array([pair[0] for pair in ll_coul_pairs], dtype=mx.int32),
            atom_j=mx.array([pair[1] for pair in ll_coul_pairs], dtype=mx.int32),
            prefactor=mx.array(
                (np.asarray(ll_coul_qprod, dtype=np.float64) * coulomb_constant).astype(
                    np.float32
                ),
                dtype=mx.float32,
            ),
        )

    # Term 5: missing long-range LJ dispersion tail coefficient.
    dispersion_coefficient = 0.0
    if nonbonded.use_dispersion_correction:
        if nonbonded.cutoff is None:
            msg = "LJ dispersion correction requires a finite cutoff"
            raise ValueError(msg)
        cutoff = float(nonbonded.cutoff)
        c_total = _openmm_dispersion_coefficient_from_arrays(sigma_np, eps_np, cutoff)
        eps_ee = eps_np.copy()
        eps_ee[list(lig_atoms)] = 0.0
        c_ee = _openmm_dispersion_coefficient_from_arrays(sigma_np, eps_ee, cutoff)
        eps_ll = np.zeros_like(eps_np)
        eps_ll[list(lig_atoms)] = eps_np[list(lig_atoms)]
        c_ll = _openmm_dispersion_coefficient_from_arrays(sigma_np, eps_ll, cutoff)
        c_le = c_total - c_ee - c_ll
        dispersion_coefficient = float(
            lambda_lj * (c_le + c_ll) if annihilate_sterics else lambda_lj * c_le + c_ll
        )

    return _AlchemicalLigandTables(
        le_regular=le_regular,
        ll_regular_lj=_pack_pair_lj_table(ll_lj_pairs, ll_lj_inv_s2, ll_lj_eps),
        le_exc_lj=_pack_pair_lj_table(le_exc_pairs, le_exc_inv_s2, le_exc_eps),
        ll_exc_lj=_pack_pair_lj_table(ll_exc_pairs, ll_exc_inv_s2, ll_exc_eps),
        ll_coulomb=ll_coulomb,
        ll_lj_lambda=ll_lj_lambda,
        ll_lj_alpha=ll_lj_alpha,
        dispersion_coefficient=dispersion_coefficient,
    )


def _pair_virial_3x3(pair_forces: mx.array, displacement: mx.array) -> mx.array:
    """Return the full ``(3, 3)`` atomic virial tensor from pair forces and vectors."""

    flat_forces = mx.reshape(pair_forces, (-1, 3))
    flat_disp = mx.reshape(displacement, (-1, 3))
    rows = [
        mx.stack(
            [
                mx.sum(flat_forces[:, axis] * flat_disp[:, 0]),
                mx.sum(flat_forces[:, axis] * flat_disp[:, 1]),
                mx.sum(flat_forces[:, axis] * flat_disp[:, 2]),
            ]
        )
        for axis in range(3)
    ]
    return mx.stack(rows)


def _beutler_lj_energy_and_scalar(
    r2: mx.array,
    pair_mask: mx.array,
    *,
    inv_sigma2: mx.array,
    epsilon_ij: mx.array,
    lambda_lj: float,
    softcore_alpha: float,
    cutoff: float | None,
    lj_shift: bool,
    switch_distance: float | None,
) -> tuple[mx.array, mx.array]:
    """Evaluate Beutler soft-core or standard LJ pair energies and force scalars."""

    offset = softcore_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
    safe_r2 = mx.where(pair_mask, r2, 0.0 if offset > 0.0 else 1.0)
    u2 = safe_r2 * inv_sigma2
    u4 = u2 * u2
    u6 = u4 * u2
    inv_x = 1.0 / (u6 + offset)
    inv_x2 = inv_x * inv_x
    prefactor = 4.0 * lambda_lj * epsilon_ij
    u_raw = prefactor * (inv_x2 - inv_x)
    lj_scalar = (
        (24.0 * lambda_lj)
        * epsilon_ij
        * (2.0 * inv_x2 * inv_x - inv_x2)
        * (u4 * inv_sigma2)
    )

    if lj_shift and cutoff is not None:
        rc2_over_s2 = (cutoff * cutoff) * inv_sigma2
        rc6_over_s6 = rc2_over_s2 * rc2_over_s2 * rc2_over_s2
        inv_x_cut = 1.0 / (rc6_over_s6 + offset)
        u_raw = u_raw - prefactor * (inv_x_cut * inv_x_cut - inv_x_cut)

    if switch_distance is not None and cutoff is not None:
        nonzero_r2 = safe_r2 > 0.0
        safe_pos_dist = mx.sqrt(mx.where(nonzero_r2, safe_r2, 1.0))
        distance = mx.where(nonzero_r2, safe_pos_dist, 0.0)
        width = cutoff - switch_distance
        t = mx.clip((distance - switch_distance) / width, 0.0, 1.0)
        t2 = t * t
        t3 = t2 * t
        switch = 1.0 - t3 * (10.0 - 15.0 * t + 6.0 * t2)
        switch_deriv = -(30.0 * t2 * (1.0 - 2.0 * t + t2)) / width
        in_switch = (distance > switch_distance) & (distance < cutoff)
        switch_deriv = mx.where(in_switch, switch_deriv, 0.0)
        unswitched_u = u_raw
        u_raw = unswitched_u * switch
        lj_scalar = lj_scalar * switch - unswitched_u * switch_deriv / safe_pos_dist

    return mx.where(pair_mask, u_raw, 0.0), mx.where(pair_mask, lj_scalar, 0.0)


def _eval_pair_lj_table(
    coords: mx.array,
    cell: Cell | None,
    table: _PairLJTable,
    *,
    lambda_lj: float,
    softcore_alpha: float,
    cutoff: float | None,
    lj_shift: bool,
    switch_distance: float | None,
    compute_virial: bool,
) -> tuple[mx.array, mx.array, mx.array | None]:
    """Evaluate one compact 1D pair LJ table and return energy, pair forces, virial."""

    displacement = coords[table.atom_i] - coords[table.atom_j]
    if cell is not None:
        displacement = cell.minimum_image(displacement)
    r2 = mx.sum(displacement * displacement, axis=-1)
    offset = softcore_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
    pair_mask = r2 >= 0.0 if offset > 0.0 else r2 > 0.0
    if cutoff is not None:
        pair_mask = pair_mask & (r2 < cutoff * cutoff)
    pair_energy, pair_scalar = _beutler_lj_energy_and_scalar(
        r2,
        pair_mask,
        inv_sigma2=table.inv_sigma2,
        epsilon_ij=table.epsilon,
        lambda_lj=lambda_lj,
        softcore_alpha=softcore_alpha,
        cutoff=cutoff,
        lj_shift=lj_shift,
        switch_distance=switch_distance,
    )
    pair_forces = pair_scalar[:, None] * displacement
    virial = _pair_virial_3x3(pair_forces, displacement) if compute_virial else None
    return mx.sum(pair_energy), pair_forces, virial


def _beutler_lj_pair_energy_only(
    r2: mx.array,
    pair_mask: mx.array,
    *,
    inv_sigma2: mx.array,
    epsilon_ij: mx.array,
    lambda_lj: float,
    softcore_alpha: float,
) -> mx.array:
    """Evaluate unshifted, unswitched Beutler soft-core or standard LJ energies."""

    offset = softcore_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
    safe_r2 = mx.where(pair_mask, r2, 0.0 if offset > 0.0 else 1.0)
    u2 = safe_r2 * inv_sigma2
    u6 = u2 * u2 * u2
    inv_x = 1.0 / (u6 + offset)
    prefactor = 4.0 * lambda_lj * epsilon_ij
    return mx.where(pair_mask, prefactor * (inv_x * inv_x - inv_x), 0.0)


def _lj_cutoff_finite_strain_correction_diagonal(
    coords: mx.array,
    *,
    cell: Cell,
    tables: _AlchemicalLigandTables,
    cutoff: float,
    lambda_lj: float,
    softcore_alpha: float,
    masses: mx.array | None,
    molecule_ids: object | None,
    strain_epsilon: float = 1.0e-3,
) -> mx.array:
    """Return the diagonal finite-strain LJ cutoff correction for regular pairs.

    Matches ``NonbondedPotential._cutoff_finite_strain_correction_virial`` for
    unshifted, unswitched cutoff-truncated Lennard-Jones interactions across
    regular ligand-environment and intra-ligand pair tables.
    """

    le = tables.le_regular
    ll = tables.ll_regular_lj
    if le is None and ll is None:
        return mx.zeros((3,), dtype=coords.dtype)

    cutoff2 = cutoff * cutoff
    two_eps = 2.0 * strain_epsilon

    if le is not None:
        le_offset = softcore_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)
        le_base_disp = cell.minimum_image(
            coords[le.lig_indices][:, None, :] - coords[le.env_indices][None, :, :]
        )
        le_base_r2 = mx.sum(le_base_disp * le_base_disp, axis=-1)
        le_base_mask = (
            le.active_mask
            & (le_base_r2 >= 0.0 if le_offset > 0.0 else le_base_r2 > 0.0)
            & (le_base_r2 < cutoff2)
        )
        _, le_base_scalar = _beutler_lj_energy_and_scalar(
            le_base_r2,
            le_base_mask,
            inv_sigma2=le.inv_sigma2,
            epsilon_ij=le.epsilon,
            lambda_lj=lambda_lj,
            softcore_alpha=softcore_alpha,
            cutoff=cutoff,
            lj_shift=False,
            switch_distance=None,
        )

    if ll is not None:
        ll_offset = (
            tables.ll_lj_alpha
            * (1.0 - tables.ll_lj_lambda)
            * (1.0 - tables.ll_lj_lambda)
        )
        ll_base_disp = cell.minimum_image(coords[ll.atom_i] - coords[ll.atom_j])
        ll_base_r2 = mx.sum(ll_base_disp * ll_base_disp, axis=-1)
        ll_base_mask = (
            (ll_base_r2 >= 0.0 if ll_offset > 0.0 else ll_base_r2 > 0.0)
            & (ll_base_r2 < cutoff2)
        )
        _, ll_base_scalar = _beutler_lj_energy_and_scalar(
            ll_base_r2,
            ll_base_mask,
            inv_sigma2=ll.inv_sigma2,
            epsilon_ij=ll.epsilon,
            lambda_lj=tables.ll_lj_lambda,
            softcore_alpha=tables.ll_lj_alpha,
            cutoff=cutoff,
            lj_shift=False,
            switch_distance=None,
        )

    diagonal = []
    for axis in range(3):
        strained_states = []
        for signed_epsilon in (strain_epsilon, -strain_epsilon):
            factors = mx.ones((3,), dtype=coords.dtype).at[axis].add(signed_epsilon)
            strained_cell = Cell(cell.lengths * factors)
            strained_coords = molecularly_strained_positions(
                coords,
                source_cell=cell,
                target_cell=strained_cell,
                masses=masses,
                molecule_ids=molecule_ids,
            )
            strained_states.append((strained_cell, strained_coords))

        axis_correction = mx.array(0.0, dtype=coords.dtype)

        if le is not None:
            le_energies = []
            le_disps = []
            for strained_cell, strained_coords in strained_states:
                disp = strained_cell.minimum_image(
                    strained_coords[le.lig_indices][:, None, :]
                    - strained_coords[le.env_indices][None, :, :]
                )
                le_disps.append(disp)
                r2 = mx.sum(disp * disp, axis=-1)
                mask = (
                    le.active_mask
                    & (r2 >= 0.0 if le_offset > 0.0 else r2 > 0.0)
                    & (r2 < cutoff2)
                )
                le_energies.append(
                    _beutler_lj_pair_energy_only(
                        r2,
                        mask,
                        inv_sigma2=le.inv_sigma2,
                        epsilon_ij=le.epsilon,
                        lambda_lj=lambda_lj,
                        softcore_alpha=softcore_alpha,
                    )
                )
            finite_strain_virial = mx.sum(-(le_energies[0] - le_energies[1]) / two_eps)
            disp_deriv = (le_disps[0] - le_disps[1]) / two_eps
            local_virial = mx.sum(
                mx.where(
                    le_base_mask,
                    le_base_scalar * mx.sum(le_base_disp * disp_deriv, axis=-1),
                    0.0,
                )
            )
            axis_correction = axis_correction + (finite_strain_virial - local_virial)

        if ll is not None:
            ll_energies = []
            ll_disps = []
            for strained_cell, strained_coords in strained_states:
                disp = strained_cell.minimum_image(
                    strained_coords[ll.atom_i] - strained_coords[ll.atom_j]
                )
                ll_disps.append(disp)
                r2 = mx.sum(disp * disp, axis=-1)
                mask = (
                    (r2 >= 0.0 if ll_offset > 0.0 else r2 > 0.0)
                    & (r2 < cutoff2)
                )
                ll_energies.append(
                    _beutler_lj_pair_energy_only(
                        r2,
                        mask,
                        inv_sigma2=ll.inv_sigma2,
                        epsilon_ij=ll.epsilon,
                        lambda_lj=tables.ll_lj_lambda,
                        softcore_alpha=tables.ll_lj_alpha,
                    )
                )
            finite_strain_virial = mx.sum(-(ll_energies[0] - ll_energies[1]) / two_eps)
            disp_deriv = (ll_disps[0] - ll_disps[1]) / two_eps
            local_virial = mx.sum(
                mx.where(
                    ll_base_mask,
                    ll_base_scalar * mx.sum(ll_base_disp * disp_deriv, axis=-1),
                    0.0,
                )
            )
            axis_correction = axis_correction + (finite_strain_virial - local_virial)

        diagonal.append(axis_correction)

    return mx.stack(diagonal)
