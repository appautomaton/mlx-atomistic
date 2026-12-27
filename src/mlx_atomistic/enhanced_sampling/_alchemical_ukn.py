"""Private zero-cancellation FP64 alchemical u_kn evaluator and ABFE helpers."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import NoReturn

import mlx.core as mx
import numpy as np
from scipy.special import erf, erfc

from mlx_atomistic import _admission
from mlx_atomistic.enhanced_sampling._alchemical_kernels import (
    _openmm_dispersion_coefficient_from_arrays,
)
from mlx_atomistic.enhanced_sampling._restraints_helpers import (
    _batch_shape,
    _cast_bytes,
    _cell_batch_bytes,
    _check_positions_shape,
    _image_search_bytes,
    _minimum_image_fp64,
    _normalize_cells_batch_fp64,
    _normalize_positions_batch_fp64,
    _validate_bool_flag,
    _validate_non_negative_float,
    _validate_positive_float,
    _validate_real_float,
)
from mlx_atomistic.enhanced_sampling.mbar import MBARResult, _require_identified_mbar
from mlx_atomistic.enhanced_sampling.restraints import (
    BoreschRestraintPotential,
    COMRestraintPotential,
)
from mlx_atomistic.force_evaluation import ForceTerm, _as_force_terms
from mlx_atomistic.forcefields import NonbondedPotential

_ENV_CHUNK_SIZE = 1024


def _validate_alchemical_atoms(
    alchemical_atoms: Iterable[int],
    *,
    n_atoms: int,
) -> tuple[int, ...]:
    if isinstance(alchemical_atoms, (str, bytes)):
        msg = "alchemical_atoms must be a non-empty sequence of integer atom indices"
        raise TypeError(msg)
    if isinstance(alchemical_atoms, (np.ndarray, mx.array)):
        raw_np = np.asarray(alchemical_atoms)
        if raw_np.ndim != 1:
            msg = "alchemical_atoms array must be 1D"
            raise ValueError(msg)
        if raw_np.dtype == np.bool_ or not np.issubdtype(raw_np.dtype, np.integer):
            msg = "alchemical_atoms must contain non-boolean integer indices"
            raise ValueError(msg)
        raw_items: list[object] = raw_np.tolist()
    else:
        try:
            raw_items = list(alchemical_atoms)
        except TypeError as exc:
            msg = "alchemical_atoms must be an iterable of integer atom indices"
            raise TypeError(msg) from exc

    if not raw_items:
        msg = "alchemical_atoms must not be empty"
        raise ValueError(msg)

    seen: set[int] = set()
    validated: list[int] = []
    for item in raw_items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            msg = f"alchemical_atoms entries must be non-boolean integers, got {item!r}"
            raise ValueError(msg)
        index = int(item)
        if index < 0 or index >= n_atoms:
            msg = f"alchemical atom index {index} is outside [0, {n_atoms})"
            raise ValueError(msg)
        if index in seen:
            msg = f"alchemical_atoms contains duplicate atom index {index}"
            raise ValueError(msg)
        seen.add(index)
        validated.append(index)

    validated.sort()
    return tuple(validated)


def _validate_base_nonbonded(nonbonded: NonbondedPotential) -> None:
    if not isinstance(nonbonded, NonbondedPotential):
        msg = "nonbonded must be a NonbondedPotential instance"
        raise TypeError(msg)
    if nonbonded.electrostatics != "pme" or nonbonded.pme_config is None:
        msg = "alchemical PME decomposition requires NonbondedPotential with electrostatics='pme'"
        raise ValueError(msg)
    if float(nonbonded.lambda_lj) != 1.0 or float(nonbonded.lambda_electrostatics) != 1.0:
        msg = (
            "base NonbondedPotential must be unscaled "
            "(lambda_lj=1.0 and lambda_electrostatics=1.0)"
        )
        raise ValueError(msg)
    if nonbonded.has_nbfix:
        msg = "alchemical PME decomposition does not support NBFIX overrides"
        raise ValueError(msg)


def _locate_base_nonbonded(
    force_terms: ForceTerm | Sequence[ForceTerm],
) -> tuple[tuple[ForceTerm, ...], int, NonbondedPotential]:
    terms = _as_force_terms(force_terms)
    nonbonded_indices = [
        idx for idx, term in enumerate(terms) if isinstance(term, NonbondedPotential)
    ]
    if len(nonbonded_indices) == 0:
        msg = "force_terms must contain a NonbondedPotential"
        raise ValueError(msg)
    if len(nonbonded_indices) > 1:
        msg = "force_terms must contain exactly one NonbondedPotential"
        raise ValueError(msg)
    nb_index = nonbonded_indices[0]
    base_nonbonded = terms[nb_index]
    assert isinstance(base_nonbonded, NonbondedPotential)
    return terms, nb_index, base_nonbonded


def _build_modified_nonbonded(
    base: NonbondedPotential,
    *,
    alchemical_atoms: tuple[int, ...],
    lambda_electrostatics: float,
) -> NonbondedPotential:
    lig_arr = np.asarray(alchemical_atoms, dtype=np.int64)
    lig_set = frozenset(alchemical_atoms)
    lam_e = lambda_electrostatics

    eps_mod = np.asarray(base.epsilon, dtype=np.float32).copy()
    eps_mod[lig_arr] = 0.0

    charges_f64 = np.asarray(base.charges, dtype=np.float64)
    charges_mod_f64 = charges_f64.copy()
    charges_mod_f64[lig_arr] = lam_e * charges_f64[lig_arr]
    charges_mod = charges_mod_f64.astype(np.float32)

    exc_pairs_np = np.asarray(base.exception_pairs, dtype=np.int32)
    exc_q_mod = np.asarray(base.exception_charge_products, dtype=np.float64).copy()
    exc_eps_mod = np.asarray(base.exception_epsilon, dtype=np.float32).copy()
    for idx in range(exc_pairs_np.shape[0]):
        in_i = int(exc_pairs_np[idx, 0]) in lig_set
        in_j = int(exc_pairs_np[idx, 1]) in lig_set
        if in_i and in_j:
            exc_eps_mod[idx] = 0.0
            exc_q_mod[idx] *= lam_e * lam_e
        elif in_i or in_j:
            exc_eps_mod[idx] = 0.0
            exc_q_mod[idx] *= lam_e

    pme_config = base.pme_config
    pme_plan = base.pme_plan
    if pme_config is None:
        msg = "alchemical PME decomposition requires pme_config"
        raise ValueError(msg)
    sum_f64 = float(np.sum(charges_mod.astype(np.float64), dtype=np.float64))
    sum_f32_np = float(np.sum(charges_mod, dtype=np.float32))
    sum_f32_mx = float(np.asarray(mx.sum(mx.array(charges_mod, dtype=mx.float32))))
    if (
        max(abs(sum_f64), abs(sum_f32_np), abs(sum_f32_mx)) > pme_config.charge_tolerance
        and pme_config.background_policy != "uniform_neutralizing_plasma"
    ):
        pme_config = replace(
            pme_config,
            background_policy="uniform_neutralizing_plasma",
        )
        if pme_plan is not None:
            pme_plan = pme_plan.rebuild(config=pme_config)

    return replace(
        base,
        epsilon=eps_mod,
        charges=charges_mod,
        exception_charge_products=exc_q_mod.astype(np.float32),
        exception_epsilon=exc_eps_mod,
        pme_config=pme_config,
        pme_plan=pme_plan,
    )


def _summarize_mbar_leg(
    mbar: MBARResult,
    *,
    kbt: float,
    leg_name: str,
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    f = mbar.free_energies
    cov = mbar.covariance
    overlap = mbar.overlap_matrix
    if f.shape[0] < 2:
        msg = f"{leg_name} leg requires at least 2 alchemical states, got {f.shape[0]}"
        raise ValueError(msg)
    _require_identified_mbar(mbar, context=f"{leg_name} leg")
    delta_g = float(kbt * (f[-1] - f[0]))
    var_total = float(cov[-1, -1] + cov[0, 0] - 2.0 * cov[-1, 0])
    se_total = float(kbt * math.sqrt(max(var_total, 0.0)))
    stage_dg = kbt * np.diff(f)
    stage_var = np.diag(cov)[1:] + np.diag(cov)[:-1] - 2.0 * np.diag(cov, k=1)
    stage_se = kbt * np.sqrt(np.maximum(stage_var, 0.0))
    min_adj = float(np.min(np.minimum(np.diag(overlap, k=1), np.diag(overlap, k=-1))))
    return delta_g, se_total, stage_dg, stage_se, min_adj


@dataclass(frozen=True)
class _ReciprocalGridFP64:
    """Precomputed FP64 half-space Ewald reciprocal grid for one cell matrix."""

    inv_h: np.ndarray
    volume: float
    min_height: float
    h_vals: np.ndarray
    k_vals: np.ndarray
    l_vals: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class _PairCoulombFP64:
    """Compact FP64 pair table for sparse Coulomb terms."""

    atom_i: np.ndarray
    atom_j: np.ndarray
    qprod: np.ndarray


@dataclass(frozen=True)
class _PairLJFP64:
    """Compact FP64 pair table for sparse LJ terms."""

    atom_i: np.ndarray
    atom_j: np.ndarray
    inv_sigma2: np.ndarray
    epsilon: np.ndarray


@dataclass(frozen=True)
class _AlchemicalUKNTablesFP64:
    """Static FP64 parameter tables for ligand-scoped alchemical u_kn evaluation."""

    lig_atoms: np.ndarray
    env_atoms: np.ndarray
    sigma: np.ndarray
    epsilon: np.ndarray
    charges: np.ndarray
    q_lig: np.ndarray
    q_env: np.ndarray
    net_q_lig: float
    net_q_env: float
    has_ligand_charges: bool
    u_self_lig: float
    coulomb_constant: float
    alpha: float
    lj_cutoff: float | None
    elec_cutoff_cfg: float | None
    lj_shift: bool
    switch_distance: float | None
    lj_one_four_scale: float
    use_dispersion_correction: bool
    disp_c_le: float
    disp_c_ll: float
    le_corr_pairs_by_env: dict[int, list[int]]
    le_14_lj_by_env: dict[int, list[int]]
    # 1-4 pairs with a scale of zero, whose direct term and correction cancel at contact.
    cancelled_coul_pairs: frozenset[tuple[int, int]]
    le_corr_coul: _PairCoulombFP64 | None
    le_exc_coul: _PairCoulombFP64 | None
    le_14_coul: _PairCoulombFP64 | None
    ll_direct_coul: _PairCoulombFP64 | None
    ll_corr_coul: _PairCoulombFP64 | None
    ll_exc_coul: _PairCoulombFP64 | None
    ll_14_coul: _PairCoulombFP64 | None
    ll_vac_coul: _PairCoulombFP64 | None
    ll_regular_lj: _PairLJFP64 | None
    le_exc_lj: _PairLJFP64 | None
    ll_exc_lj: _PairLJFP64 | None


def _pack_coul_fp64(
    pairs: list[tuple[int, int]],
    qprods: list[float],
) -> _PairCoulombFP64 | None:
    if not pairs:
        return None
    return _PairCoulombFP64(
        atom_i=np.asarray([p[0] for p in pairs], dtype=np.int64),
        atom_j=np.asarray([p[1] for p in pairs], dtype=np.int64),
        qprod=np.asarray(qprods, dtype=np.float64),
    )


def _pack_lj_fp64(
    pairs: list[tuple[int, int]],
    inv_sigma2: list[float],
    epsilon: list[float],
) -> _PairLJFP64 | None:
    if not pairs:
        return None
    return _PairLJFP64(
        atom_i=np.asarray([p[0] for p in pairs], dtype=np.int64),
        atom_j=np.asarray([p[1] for p in pairs], dtype=np.int64),
        inv_sigma2=np.asarray(inv_sigma2, dtype=np.float64),
        epsilon=np.asarray(epsilon, dtype=np.float64),
    )


def _build_ukn_tables_fp64(
    nonbonded: NonbondedPotential,
    *,
    lig_tuple: tuple[int, ...],
    annihilate_electrostatics: bool,
) -> _AlchemicalUKNTablesFP64:
    """Precompute static FP64 pair lists and dispersion coefficients."""

    assert nonbonded.pme_config is not None
    sigma = np.asarray(nonbonded.sigma, dtype=np.float64)
    epsilon = np.asarray(nonbonded.epsilon, dtype=np.float64)
    charges = np.asarray(nonbonded.charges, dtype=np.float64)
    n_atoms = int(sigma.shape[0])
    lig_set = frozenset(lig_tuple)
    lig_atoms = np.asarray(lig_tuple, dtype=np.int64)
    env_atoms = np.asarray(
        [idx for idx in range(n_atoms) if idx not in lig_set],
        dtype=np.int64,
    )
    lig_pos = {atom: pos for pos, atom in enumerate(lig_tuple)}
    env_pos = {int(atom): pos for pos, atom in enumerate(env_atoms.tolist())}

    k_e = float(nonbonded.coulomb_constant)
    alpha = float(nonbonded.pme_config.alpha)
    lj_cutoff = None if nonbonded.cutoff is None else float(nonbonded.cutoff)
    if nonbonded.pme_config.real_cutoff is not None:
        elec_cutoff_cfg: float | None = float(nonbonded.pme_config.real_cutoff)
    elif nonbonded.cutoff is not None:
        elec_cutoff_cfg = float(nonbonded.cutoff)
    else:
        elec_cutoff_cfg = None

    topology = nonbonded.topology
    exclusion_set: frozenset[tuple[int, int]] = (
        frozenset() if topology is None else topology.exclusion_set
    )
    one_four_set: frozenset[tuple[int, int]] = (
        frozenset() if topology is None else topology.one_four_set
    )
    exc_pairs_np = np.asarray(nonbonded.exception_pairs, dtype=np.int64)
    exc_q_np = np.asarray(nonbonded.exception_charge_products, dtype=np.float64)
    exc_sig_np = np.asarray(nonbonded.exception_sigma, dtype=np.float64)
    exc_eps_np = np.asarray(nonbonded.exception_epsilon, dtype=np.float64)
    correction_pair_set = set(exclusion_set) | set(nonbonded._exception_pair_set)

    lj_14_scale = float(nonbonded.lj_one_four_scale)
    coul_14_scale = float(nonbonded.coulomb_one_four_scale)

    # Track excluded and 1-4 L-E pairs indexed by environment local position for
    # fast chunk masking during direct-space sweeps.
    le_corr_pairs_by_env: dict[int, list[int]] = {}
    le_corr_coul_pairs: list[tuple[int, int]] = []
    le_corr_coul_q: list[float] = []
    ll_corr_coul_pairs: list[tuple[int, int]] = []
    ll_corr_coul_q: list[float] = []
    for a, b in sorted(correction_pair_set):
        in_a = a in lig_set
        in_b = b in lig_set
        if in_a and in_b:
            qprod = float(charges[a] * charges[b])
            if qprod != 0.0:
                ll_corr_coul_pairs.append((a, b))
                ll_corr_coul_q.append(qprod)
        elif in_a != in_b:
            l_atom, e_atom = (a, b) if in_a else (b, a)
            le_corr_pairs_by_env.setdefault(env_pos[e_atom], []).append(lig_pos[l_atom])
            qprod = float(charges[l_atom] * charges[e_atom])
            if qprod != 0.0:
                le_corr_coul_pairs.append((l_atom, e_atom))
                le_corr_coul_q.append(qprod)

    # Topology 1-4 pairs not already covered by explicit exclusions/exceptions.
    le_14_lj_by_env: dict[int, list[int]] = {}
    le_14_coul_pairs: list[tuple[int, int]] = []
    le_14_coul_q: list[float] = []
    ll_14_coul_pairs: list[tuple[int, int]] = []
    ll_14_coul_q: list[float] = []
    regular_one_four_set = one_four_set - correction_pair_set
    for a, b in sorted(regular_one_four_set):
        in_a = a in lig_set
        in_b = b in lig_set
        if in_a and in_b:
            if coul_14_scale != 1.0:
                qprod = (coul_14_scale - 1.0) * float(charges[a] * charges[b])
                if qprod != 0.0:
                    ll_14_coul_pairs.append((a, b))
                    ll_14_coul_q.append(qprod)
        elif in_a != in_b:
            l_atom, e_atom = (a, b) if in_a else (b, a)
            if lj_14_scale != 1.0:
                le_14_lj_by_env.setdefault(env_pos[e_atom], []).append(lig_pos[l_atom])
            if coul_14_scale != 1.0:
                qprod = (coul_14_scale - 1.0) * float(charges[l_atom] * charges[e_atom])
                if qprod != 0.0:
                    le_14_coul_pairs.append((l_atom, e_atom))
                    le_14_coul_q.append(qprod)

    # Explicit exception tables (split into L-E and L-L for both Coulomb and LJ).
    le_exc_coul_pairs: list[tuple[int, int]] = []
    le_exc_coul_q: list[float] = []
    ll_exc_coul_pairs: list[tuple[int, int]] = []
    ll_exc_coul_q: list[float] = []
    le_exc_lj_pairs: list[tuple[int, int]] = []
    le_exc_lj_inv_s2: list[float] = []
    le_exc_lj_eps: list[float] = []
    ll_exc_lj_pairs: list[tuple[int, int]] = []
    ll_exc_lj_inv_s2: list[float] = []
    ll_exc_lj_eps: list[float] = []
    for idx in range(exc_pairs_np.shape[0]):
        atom_i = int(exc_pairs_np[idx, 0])
        atom_j = int(exc_pairs_np[idx, 1])
        in_i = atom_i in lig_set
        in_j = atom_j in lig_set
        if not (in_i or in_j):
            continue
        q_val = float(exc_q_np[idx])
        sig_val = float(exc_sig_np[idx])
        eps_val = float(exc_eps_np[idx])
        if in_i and in_j:
            if q_val != 0.0:
                ll_exc_coul_pairs.append((atom_i, atom_j))
                ll_exc_coul_q.append(q_val)
            if eps_val > 0.0 and sig_val > 0.0:
                ll_exc_lj_pairs.append((atom_i, atom_j))
                ll_exc_lj_inv_s2.append(1.0 / (sig_val * sig_val))
                ll_exc_lj_eps.append(eps_val)
        else:
            if q_val != 0.0:
                le_exc_coul_pairs.append((atom_i, atom_j))
                le_exc_coul_q.append(q_val)
            if eps_val > 0.0 and sig_val > 0.0:
                le_exc_lj_pairs.append((atom_i, atom_j))
                le_exc_lj_inv_s2.append(1.0 / (sig_val * sig_val))
                le_exc_lj_eps.append(eps_val)

    # Regular L-L direct Coulomb, vacuum restoration Coulomb, and regular L-L LJ.
    ll_direct_coul_pairs: list[tuple[int, int]] = []
    ll_direct_coul_q: list[float] = []
    ll_vac_coul_pairs: list[tuple[int, int]] = []
    ll_vac_coul_q: list[float] = []
    ll_reg_lj_pairs: list[tuple[int, int]] = []
    ll_reg_lj_inv_s2: list[float] = []
    ll_reg_lj_eps: list[float] = []
    if not annihilate_electrostatics:
        ll_vac_coul_pairs.extend(ll_exc_coul_pairs)
        ll_vac_coul_q.extend(ll_exc_coul_q)

    for p_idx, atom_i in enumerate(lig_tuple):
        for atom_j in lig_tuple[p_idx + 1 :]:
            pair = (atom_i, atom_j)
            if pair in correction_pair_set:
                continue
            q_ij = float(charges[atom_i] * charges[atom_j])
            if q_ij != 0.0:
                ll_direct_coul_pairs.append(pair)
                ll_direct_coul_q.append(q_ij)
                if not annihilate_electrostatics:
                    q_vac = q_ij * (coul_14_scale if pair in one_four_set else 1.0)
                    if q_vac != 0.0:
                        ll_vac_coul_pairs.append(pair)
                        ll_vac_coul_q.append(q_vac)
            eps_ij = math.sqrt(float(epsilon[atom_i]) * float(epsilon[atom_j]))
            if pair in one_four_set:
                eps_ij *= lj_14_scale
            if eps_ij > 0.0:
                sig_ij = 0.5 * (float(sigma[atom_i]) + float(sigma[atom_j]))
                if sig_ij > 0.0:
                    ll_reg_lj_pairs.append(pair)
                    ll_reg_lj_inv_s2.append(1.0 / (sig_ij * sig_ij))
                    ll_reg_lj_eps.append(eps_ij)

    # Long-range dispersion tail coefficients.
    disp_c_le = 0.0
    disp_c_ll = 0.0
    if nonbonded.use_dispersion_correction:
        if lj_cutoff is None:
            msg = "LJ dispersion correction requires a finite cutoff"
            raise ValueError(msg)
        c_total = _openmm_dispersion_coefficient_from_arrays(sigma, epsilon, lj_cutoff)
        eps_ee = epsilon.copy()
        eps_ee[lig_atoms] = 0.0
        c_ee = _openmm_dispersion_coefficient_from_arrays(sigma, eps_ee, lj_cutoff)
        eps_ll = np.zeros_like(epsilon)
        eps_ll[lig_atoms] = epsilon[lig_atoms]
        c_ll = _openmm_dispersion_coefficient_from_arrays(sigma, eps_ll, lj_cutoff)
        disp_c_le = float(c_total - c_ee - c_ll)
        disp_c_ll = float(c_ll)

    q_lig = charges[lig_atoms]
    q_env = charges[env_atoms]
    has_ligand_charges = bool(
        np.any(q_lig != 0.0) or bool(le_exc_coul_pairs) or bool(ll_exc_coul_pairs)
    )
    u_self_lig = (
        -k_e
        * (alpha / math.sqrt(math.pi))
        * float(np.sum(q_lig * q_lig, dtype=np.float64))
    )

    return _AlchemicalUKNTablesFP64(
        lig_atoms=lig_atoms,
        env_atoms=env_atoms,
        sigma=sigma,
        epsilon=epsilon,
        charges=charges,
        q_lig=q_lig,
        q_env=q_env,
        net_q_lig=float(np.sum(q_lig, dtype=np.float64)),
        net_q_env=float(np.sum(q_env, dtype=np.float64)),
        has_ligand_charges=has_ligand_charges,
        u_self_lig=u_self_lig,
        coulomb_constant=k_e,
        alpha=alpha,
        lj_cutoff=lj_cutoff,
        elec_cutoff_cfg=elec_cutoff_cfg,
        lj_shift=bool(nonbonded.lj_shift),
        switch_distance=(
            None if nonbonded.switch_distance is None else float(nonbonded.switch_distance)
        ),
        lj_one_four_scale=lj_14_scale,
        use_dispersion_correction=bool(nonbonded.use_dispersion_correction),
        disp_c_le=disp_c_le,
        disp_c_ll=disp_c_ll,
        le_corr_pairs_by_env=le_corr_pairs_by_env,
        le_14_lj_by_env=le_14_lj_by_env,
        cancelled_coul_pairs=regular_one_four_set if coul_14_scale == 0.0 else frozenset(),
        le_corr_coul=_pack_coul_fp64(le_corr_coul_pairs, le_corr_coul_q),
        le_exc_coul=_pack_coul_fp64(le_exc_coul_pairs, le_exc_coul_q),
        le_14_coul=_pack_coul_fp64(le_14_coul_pairs, le_14_coul_q),
        ll_direct_coul=_pack_coul_fp64(ll_direct_coul_pairs, ll_direct_coul_q),
        ll_corr_coul=_pack_coul_fp64(ll_corr_coul_pairs, ll_corr_coul_q),
        ll_exc_coul=_pack_coul_fp64(ll_exc_coul_pairs, ll_exc_coul_q),
        ll_14_coul=_pack_coul_fp64(ll_14_coul_pairs, ll_14_coul_q),
        ll_vac_coul=_pack_coul_fp64(ll_vac_coul_pairs, ll_vac_coul_q),
        ll_regular_lj=_pack_lj_fp64(ll_reg_lj_pairs, ll_reg_lj_inv_s2, ll_reg_lj_eps),
        le_exc_lj=_pack_lj_fp64(le_exc_lj_pairs, le_exc_lj_inv_s2, le_exc_lj_eps),
        ll_exc_lj=_pack_lj_fp64(ll_exc_lj_pairs, ll_exc_lj_inv_s2, ll_exc_lj_eps),
    )


def _reciprocal_limits(
    cell_matrices: np.ndarray, *, alpha: float, tolerance: float
) -> tuple[float, np.ndarray]:
    """Return the wave cutoff and the largest index along each vector of ``(..., 3, 3)`` cells."""

    k_cut = 2.0 * alpha * math.sqrt(-math.log(tolerance))
    row_norms = np.linalg.norm(cell_matrices, axis=-1)
    return k_cut, np.floor(k_cut * row_norms / (2.0 * math.pi))


def _replay_workspace_bytes(
    nonbonded: NonbondedPotential,
    *,
    n_frames: int,
    n_lig: int,
    n_states: int,
    n_restrained: int,
    wave_limits: np.ndarray | None,
) -> int:
    """Forecast the tables, one frame of work and the output of a replay.

    ``wave_limits`` holds the reciprocal limits of all cells, or ``None`` if no charge of the
    ligand needs them. Python integers keep the sizes exact.
    """

    n_atoms = int(nonbonded.sigma.shape[0])
    n_env = n_atoms - n_lig
    topology = nonbonded.topology
    n_declared = 2 * int(nonbonded.exception_pairs.shape[0])
    if topology is not None:
        n_declared += len(topology.exclusion_set) + len(topology.one_four_set)
    n_inside = n_lig * (n_lig - 1) // 2
    # Python lists, sets and tuples dominate while the pair tables are built.
    table_bytes = 240 * n_atoms + 360 * (n_declared + n_inside)

    slab = n_lig * min(n_env, _ENV_CHUNK_SIZE)
    pair_bytes = max(
        _image_search_bytes(n_restrained),
        *(_image_search_bytes(n) + 192 * n for n in (slab, n_inside, n_declared)),
    )
    frame_bytes = 48 * n_atoms + 64 * n_states

    wave_bytes = weight_bytes = 0
    if wave_limits is not None:
        for row in np.unique(wave_limits.reshape(-1, 3), axis=0):
            h_max, k_max, l_max = (int(limit) for limit in row)
            n_h, n_k, n_l = h_max + 1, 2 * k_max + 1, 2 * l_max + 1
            weight_bytes = max(weight_bytes, 8 * n_h * n_k * n_l)
            # Phases along each vector, with two temporaries, and one plane of the sums.
            phases = 16 * (n_h + n_k + n_l) + 32 * max(n_h, n_k, n_l)
            wave_bytes = max(wave_bytes, 56 * n_h * n_k * n_l, n_atoms * phases + 128 * n_k * n_l)
    output_bytes = 8 * (n_states + 1) * n_frames
    # The weights stay while pairs and waves are summed one after the other.
    work_bytes = weight_bytes + max(pair_bytes, wave_bytes)
    return table_bytes + frame_bytes + work_bytes + output_bytes + 65_536


def _build_reciprocal_grid_fp64(
    cell_matrix: np.ndarray,
    *,
    alpha: float,
    coulomb_constant: float,
    tolerance: float,
    has_waves: bool,
) -> _ReciprocalGridFP64:
    """Build exact FP64 half-space reciprocal lattice weights for a general 3x3 cell.

    Without waves only the inverse, volume and height of the cell are calculated.
    """

    inv_h = np.linalg.inv(cell_matrix)
    volume = float(np.linalg.det(cell_matrix))
    min_height = float(np.min(1.0 / np.linalg.norm(inv_h, axis=0)))
    if not has_waves:
        none = np.empty(0)
        return _ReciprocalGridFP64(inv_h, volume, min_height, none, none, none, none)
    b_mat = (2.0 * math.pi) * inv_h.T
    k_cut, limits = _reciprocal_limits(cell_matrix, alpha=alpha, tolerance=tolerance)
    h_max, k_max, l_max = (int(limit) for limit in limits)

    h_vals = np.arange(0, h_max + 1, dtype=np.int64)
    k_vals = np.arange(-k_max, k_max + 1, dtype=np.int64)
    l_vals = np.arange(-l_max, l_max + 1, dtype=np.int64)

    k_vec = (
        h_vals[:, None, None, None] * b_mat[0]
        + k_vals[None, :, None, None] * b_mat[1]
        + l_vals[None, None, :, None] * b_mat[2]
    )
    k2 = np.sum(k_vec * k_vec, axis=-1)
    h_grid = h_vals[:, None, None]
    k_grid = k_vals[None, :, None]
    l_grid = l_vals[None, None, :]
    half_space = (h_grid > 0) | ((h_grid == 0) & ((k_grid > 0) | ((k_grid == 0) & (l_grid > 0))))
    used = half_space & (k2 <= k_cut * k_cut) & (k2 > 0.0)
    weights = np.zeros_like(k2, dtype=np.float64)
    weights[used] = (
        coulomb_constant
        * (4.0 * math.pi / volume)
        * np.exp(-k2[used] / (4.0 * alpha * alpha))
        / k2[used]
    )
    return _ReciprocalGridFP64(
        inv_h=inv_h,
        volume=volume,
        min_height=min_height,
        h_vals=h_vals,
        k_vals=k_vals,
        l_vals=l_vals,
        weights=weights,
    )


def _reciprocal_ewald_le_ll_fp64(
    coords_lig: np.ndarray,
    q_lig: np.ndarray,
    coords_env: np.ndarray,
    q_env: np.ndarray,
    grid: _ReciprocalGridFP64,
) -> tuple[float, float]:
    """Return ``(U_recip_LE, U_recip_LL)`` in FP64 using separable fractional phases."""

    nz_l = q_lig != 0.0
    if not np.any(nz_l):
        return 0.0, 0.0
    q_l = q_lig[nz_l]
    s_l = np.mod(coords_lig[nz_l] @ grid.inv_h, 1.0)
    two_pi_i = 2.0j * math.pi
    ex_l = np.exp(two_pi_i * s_l[:, 0:1] * grid.h_vals[None, :])
    ey_l = np.exp(two_pi_i * s_l[:, 1:2] * grid.k_vals[None, :])
    ez_l = np.exp(two_pi_i * s_l[:, 2:3] * grid.l_vals[None, :])

    nz_e = q_env != 0.0
    has_e = bool(np.any(nz_e))
    if has_e:
        q_e = q_env[nz_e]
        s_e = np.mod(coords_env[nz_e] @ grid.inv_h, 1.0)
        ex_e = np.exp(two_pi_i * s_e[:, 0:1] * grid.h_vals[None, :])
        ey_e = np.exp(two_pi_i * s_e[:, 1:2] * grid.k_vals[None, :])
        ez_e = np.exp(two_pi_i * s_e[:, 2:3] * grid.l_vals[None, :])

    u_le = 0.0
    u_ll = 0.0
    for h_idx in range(grid.h_vals.shape[0]):
        w_h = grid.weights[h_idx]
        if not np.any(w_h):
            continue
        s_mat_l = ((q_l * ex_l[:, h_idx])[:, None] * ey_l).T @ ez_l
        ll_norm2 = s_mat_l.real * s_mat_l.real + s_mat_l.imag * s_mat_l.imag
        u_ll += float(np.sum(w_h * ll_norm2, dtype=np.float64))
        if has_e:
            s_mat_e = ((q_e * ex_e[:, h_idx])[:, None] * ey_e).T @ ez_e
            cross_re = s_mat_l.real * s_mat_e.real + s_mat_l.imag * s_mat_e.imag
            u_le += float(np.sum(w_h * (2.0 * cross_re), dtype=np.float64))
    return u_le, u_ll


def _refuse_contact(frame: int, atom_i: int, atom_j: int, interaction: str) -> NoReturn:
    msg = (
        f"atoms {atom_i} and {atom_j} coincide in frame {frame}, "
        f"where their {interaction} energy or its derivative is infinite in at least one state"
    )
    raise ValueError(msg)


def _refuse_charge_contact(
    frame: int, atom_i: int, atom_j: int, cancelled_pairs: frozenset[tuple[int, int]]
) -> None:
    """Refuse a coinciding pair of charges unless its terms in ``1/r`` cancel."""

    if (min(atom_i, atom_j), max(atom_i, atom_j)) not in cancelled_pairs:
        _refuse_contact(frame, atom_i, atom_j, "Coulomb")


def _softcore_offset(lambda_lj: float, softcore_alpha: float) -> float:
    return softcore_alpha * (1.0 - lambda_lj) * (1.0 - lambda_lj)


def _softcore_shape(u6: np.ndarray, offset: float, chain: float) -> np.ndarray:
    """Return ``x**2 - x`` for ``x = 1 / (u6 + offset)``, plus ``chain`` times ``x**2 (2 x - 1)``.

    The second part is the change of the first when the offset shrinks. Energies pass zero.
    """

    inv_x = 1.0 / (u6 + offset)
    shape = inv_x * inv_x - inv_x
    if chain != 0.0:
        shape += chain * (2.0 * inv_x - 1.0) * inv_x * inv_x
    return shape


def _beutler_lj_energy_fp64(
    r2: np.ndarray,
    pair_mask: np.ndarray,
    *,
    inv_sigma2: np.ndarray,
    epsilon_ij: np.ndarray,
    lambda_lj: float,
    softcore_alpha: float,
    cutoff: float | None,
    lj_shift: bool,
    switch_distance: float | None,
    slope: bool = False,
) -> float:
    """Evaluate Beutler soft-core or standard LJ pair energy sum in FP64.

    With ``slope`` the sum is the derivative with respect to ``lambda_lj``, which is finite but
    not zero for an energy of zero at ``lambda_lj == 0``.
    """

    if lambda_lj == 0.0 and not slope:
        return 0.0
    offset = _softcore_offset(lambda_lj, softcore_alpha)
    active = pair_mask & (r2 >= 0.0 if offset > 0.0 else r2 > 0.0)
    if cutoff is not None:
        active = active & (r2 < cutoff * cutoff)
    if not np.any(active):
        return 0.0
    r2_a = r2[active]
    inv_s2_a = inv_sigma2[active]
    eps_a = epsilon_ij[active]
    u2 = r2_a * inv_s2_a
    u6 = u2 * u2 * u2
    # The slope of ``lambda * (x**2 - x)`` includes the change of the offset with lambda.
    pref = 4.0 * eps_a if slope else 4.0 * lambda_lj * eps_a
    chain = 2.0 * softcore_alpha * lambda_lj * (1.0 - lambda_lj) if slope else 0.0
    u_raw = pref * _softcore_shape(u6, offset, chain)

    if lj_shift and cutoff is not None:
        rc2_s2 = (cutoff * cutoff) * inv_s2_a
        rc6_s6 = rc2_s2 * rc2_s2 * rc2_s2
        u_raw = u_raw - pref * _softcore_shape(rc6_s6, offset, chain)

    if switch_distance is not None and cutoff is not None:
        dist = np.sqrt(r2_a)
        width = cutoff - switch_distance
        t = np.clip((dist - switch_distance) / width, 0.0, 1.0)
        t2 = t * t
        t3 = t2 * t
        switch = 1.0 - t3 * (10.0 - 15.0 * t + 6.0 * t2)
        u_raw = u_raw * switch

    return float(np.sum(u_raw, dtype=np.float64))


def _erf_limit(alpha: float) -> float:
    """Return the limit of ``erf(alpha * r) / r`` at zero distance."""

    return 2.0 * alpha / math.sqrt(math.pi)


def _eval_sparse_coul_fp64(
    pos: np.ndarray,
    cell_matrix: np.ndarray,
    table: _PairCoulombFP64 | None,
    *,
    coulomb_constant: float,
    mode: str,
    frame: int,
    cancelled_pairs: frozenset[tuple[int, int]],
    alpha: float = 0.0,
    cutoff: float | None = None,
) -> float:
    """Evaluate a sparse Coulomb pair table (bare, erf-exclusion, or erfc-direct).

    A coinciding pair is refused unless its terms in ``1/r`` cancel over the tables. The energy
    then holds the finite rest, because ``erf(alpha r) / r`` tends to ``2 alpha / sqrt(pi)``.
    """

    if table is None:
        return 0.0
    disp = _minimum_image_fp64(pos[table.atom_i] - pos[table.atom_j], cell_matrix)
    r2 = np.sum(disp * disp, axis=-1)
    at_contact = 0.0
    for index in np.flatnonzero(r2 == 0.0):
        if mode != "erf_neg":
            _refuse_charge_contact(
                frame, int(table.atom_i[index]), int(table.atom_j[index]), cancelled_pairs
            )
        if mode != "bare":
            at_contact -= coulomb_constant * float(table.qprod[index]) * _erf_limit(alpha)
    mask = r2 > 0.0
    if cutoff is not None:
        mask = mask & (r2 < cutoff * cutoff)
    if not np.any(mask):
        return at_contact
    dist = np.sqrt(r2[mask])
    q_a = table.qprod[mask]
    if mode == "bare":
        pair_sum = np.sum(q_a / dist, dtype=np.float64)
    elif mode == "erfc":
        pair_sum = np.sum(q_a * erfc(alpha * dist) / dist, dtype=np.float64)
    elif mode == "erf_neg":
        pair_sum = -np.sum(q_a * erf(alpha * dist) / dist, dtype=np.float64)
    else:
        msg = f"unsupported sparse Coulomb mode {mode!r}"
        raise ValueError(msg)
    return at_contact + float(coulomb_constant * pair_sum)


def _eval_sparse_lj_fp64(
    pos: np.ndarray,
    cell_matrix: np.ndarray,
    table: _PairLJFP64 | None,
    *,
    frame: int,
    lambda_lj: float,
    softcore_alpha: float,
    cutoff: float | None,
    lj_shift: bool,
    switch_distance: float | None,
    slope: bool = False,
) -> float:
    if table is None or (lambda_lj == 0.0 and not slope):
        return 0.0
    disp = _minimum_image_fp64(pos[table.atom_i] - pos[table.atom_j], cell_matrix)
    r2 = np.sum(disp * disp, axis=-1)
    if _softcore_offset(lambda_lj, softcore_alpha) == 0.0 and not np.all(r2):
        index = int(np.argmin(r2))
        _refuse_contact(frame, int(table.atom_i[index]), int(table.atom_j[index]), "Lennard-Jones")
    all_true = np.ones_like(r2, dtype=bool)
    return _beutler_lj_energy_fp64(
        r2,
        all_true,
        inv_sigma2=table.inv_sigma2,
        epsilon_ij=table.epsilon,
        lambda_lj=lambda_lj,
        softcore_alpha=softcore_alpha,
        cutoff=cutoff,
        lj_shift=lj_shift,
        switch_distance=switch_distance,
        slope=slope,
    )


def _evaluate_alchemical_u_kn_impl(
    frames_positions: object,
    frames_cells: object,
    *,
    base_nonbonded: NonbondedPotential,
    lig_tuple: tuple[int, ...],
    states: Sequence[object],
    restraint: COMRestraintPotential | BoreschRestraintPotential | None,
    kbt: float,
    softcore_alpha: float,
    annihilate_electrostatics: bool,
    annihilate_sterics: bool,
    ewald_reciprocal_tolerance: float,
    couplings: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Core FP64 zero-cancellation evaluator of reduced energies or their slopes.

    Without ``couplings`` the rows are the energies of ``states``. Otherwise ``states`` holds one
    state, and the rows are the derivatives of its energy with respect to these couplings. The
    terms of other couplings are then left out.
    """

    kbt_val = _validate_positive_float(kbt, name="kbt")
    alpha_sc = _validate_non_negative_float(softcore_alpha, name="softcore_alpha")
    ann_elec = _validate_bool_flag(annihilate_electrostatics, name="annihilate_electrostatics")
    ann_lj = _validate_bool_flag(annihilate_sterics, name="annihilate_sterics")
    tol = _validate_real_float(ewald_reciprocal_tolerance, name="ewald_reciprocal_tolerance")
    if not (0.0 < tol < 1.0):
        msg = "ewald_reciprocal_tolerance must lie strictly in (0, 1)"
        raise ValueError(msg)
    if restraint is not None and not isinstance(
        restraint,
        (COMRestraintPotential, BoreschRestraintPotential),
    ):
        msg = "restraint must be None, COMRestraintPotential, or BoreschRestraintPotential"
        raise TypeError(msg)

    n_atoms = int(base_nonbonded.sigma.shape[0])
    min_atoms = n_atoms if restraint is None else max(n_atoms, restraint._max_atom_index + 1)
    shape_rules = {
        "min_atoms": min_atoms,
        "exact_atoms": n_atoms,
        "allow_2d": False,
        "allow_empty": False,
    }
    shape = _batch_shape(frames_positions)
    n_frames, _ = _check_positions_shape(shape, **shape_rules)
    # The cells set the number of waves, so they are converted first and alone.
    _admission.admit(additional_bytes=_cell_batch_bytes(n_frames))
    cell_mats, _ = _normalize_cells_batch_fp64(frames_cells, n_frames=n_frames, allow_none=False)
    assert cell_mats is not None
    slope = couplings is not None
    wants_charges, wants_lj, wants_restraint = (
        couplings is None or name in couplings
        for name in ("lambda_electrostatics", "lambda_lj", "lambda_restraints")
    )
    # A slope can be finite where the energy vanishes, so it is not left out at zero coupling.
    needs_scaled_charges = wants_charges and (
        slope or any(s.lambda_electrostatics > 0.0 for s in states)
    )
    has_waves = needs_scaled_charges and bool(
        np.any(np.asarray(base_nonbonded.charges)[list(lig_tuple)] != 0.0)
    )
    n_rows = len(states) if couplings is None else len(couplings)
    needs_restraint = restraint is not None and wants_restraint
    assert base_nonbonded.pme_config is not None
    _, wave_limits = _reciprocal_limits(
        cell_mats, alpha=float(base_nonbonded.pme_config.alpha), tolerance=tol
    )
    _admission.admit(
        additional_bytes=_cast_bytes(frames_positions, shape)
        + _replay_workspace_bytes(
            base_nonbonded,
            n_frames=n_frames,
            n_lig=len(lig_tuple),
            n_states=n_rows,
            n_restrained=len(restraint._active_atoms_np) if needs_restraint else 0,
            wave_limits=wave_limits if has_waves else None,
        )
    )
    cell_mats = np.broadcast_to(cell_mats, (n_frames, 3, 3))
    coords_batch = _normalize_positions_batch_fp64(frames_positions, **shape_rules)

    tables = _build_ukn_tables_fp64(
        base_nonbonded,
        lig_tuple=lig_tuple,
        annihilate_electrostatics=ann_elec,
    )

    lam_e_arr = np.asarray([float(s.lambda_electrostatics) for s in states], dtype=np.float64)
    lam_lj_arr = np.asarray([float(s.lambda_lj) for s in states], dtype=np.float64)
    lam_rest_arr = np.asarray([float(s.lambda_restraints) for s in states], dtype=np.float64)
    unique_lam_lj = sorted({float(v) for v in lam_lj_arr.tolist()})
    lam_lj_to_idx = {val: idx for idx, val in enumerate(unique_lam_lj)}
    state_lj_idx = np.asarray(
        [lam_lj_to_idx[float(v)] for v in lam_lj_arr.tolist()],
        dtype=np.int64,
    )
    has_hard_core = any(
        (val > 0.0 or slope) and _softcore_offset(val, alpha_sc) == 0.0 for val in unique_lam_lj
    )

    # Restraint energies of all frames, from the same coordinates and memory request.
    u_rest_frames = (
        restraint._prepared_energy_fp64(coords_batch, cell_mats) if needs_restraint else None
    )

    u_kn = np.empty((n_rows, n_frames), dtype=np.float64)
    grid_cell: np.ndarray | None = None
    grid: _ReciprocalGridFP64 | None = None

    n_lig = int(tables.lig_atoms.shape[0])
    n_env = int(tables.env_atoms.shape[0])
    sig_lig = tables.sigma[tables.lig_atoms]
    eps_lig = tables.epsilon[tables.lig_atoms]
    sig_env = tables.sigma[tables.env_atoms]
    eps_env = tables.epsilon[tables.env_atoms]

    for frame_idx in range(n_frames):
        pos = coords_batch[frame_idx]
        cmat = cell_mats[frame_idx]
        if grid is None or not np.array_equal(cmat, grid_cell):
            # The memory request covers one grid, so the previous one is released first.
            grid = None
            grid = _build_reciprocal_grid_fp64(
                cmat,
                alpha=tables.alpha,
                coulomb_constant=tables.coulomb_constant,
                tolerance=tol,
                has_waves=has_waves,
            )
            grid_cell = cmat

        elec_cutoff = (
            0.5 * grid.min_height if tables.elec_cutoff_cfg is None else tables.elec_cutoff_cfg
        )
        if elec_cutoff > 0.5 * grid.min_height + 1.0e-7:
            msg = (
                f"PME real-space cutoff ({elec_cutoff:g}) exceeds half the minimum "
                f"periodic box height ({0.5 * grid.min_height:g})"
            )
            raise ValueError(msg)
        if tables.lj_cutoff is not None and tables.lj_cutoff > 0.5 * grid.min_height + 1.0e-7:
            msg = (
                f"LJ cutoff ({tables.lj_cutoff:g}) exceeds half the minimum "
                f"periodic box height ({0.5 * grid.min_height:g})"
            )
            raise ValueError(msg)
        elec_cutoff2 = elec_cutoff * elec_cutoff

        coords_lig = pos[tables.lig_atoms]
        coords_env = pos[tables.env_atoms]

        # 1. Chunked L-E direct-space electrostatics + regular L-E LJ.
        u_dir_le = 0.0
        u_lj_le_by_lam = np.zeros((len(unique_lam_lj),), dtype=np.float64)
        need_le_coul = tables.has_ligand_charges and needs_scaled_charges
        need_le_lj = (
            wants_lj
            and (slope or any(val > 0.0 for val in unique_lam_lj))
            and bool(np.any(eps_lig > 0.0))
        )

        if n_env > 0 and (need_le_coul or need_le_lj):
            for e_start in range(0, n_env, _ENV_CHUNK_SIZE):
                e_end = min(n_env, e_start + _ENV_CHUNK_SIZE)
                e_len = e_end - e_start
                disp = _minimum_image_fp64(
                    coords_lig[:, None, :] - coords_env[e_start:e_end][None, :, :],
                    cmat,
                )
                r2 = np.sum(disp * disp, axis=-1)

                active_mask = np.ones((n_lig, e_len), dtype=bool)
                for local_e in range(e_start, e_end):
                    excluded_ligs = tables.le_corr_pairs_by_env.get(local_e)
                    if excluded_ligs is not None:
                        active_mask[excluded_ligs, local_e - e_start] = False
                contact_mask = active_mask & (r2 == 0.0)
                has_contact = bool(np.any(contact_mask))

                if need_le_coul:
                    q_chunk = tables.q_lig[:, None] * tables.q_env[e_start:e_end][None, :]
                    if has_contact:
                        for row, column in np.argwhere(contact_mask & (q_chunk != 0.0)):
                            _refuse_charge_contact(
                                frame_idx,
                                int(tables.lig_atoms[row]),
                                int(tables.env_atoms[e_start + column]),
                                tables.cancelled_coul_pairs,
                            )
                            u_dir_le -= (
                                tables.coulomb_constant
                                * float(q_chunk[row, column])
                                * _erf_limit(tables.alpha)
                            )
                    coul_mask = active_mask & (r2 > 0.0) & (r2 < elec_cutoff2) & (q_chunk != 0.0)
                    if np.any(coul_mask):
                        dist_c = np.sqrt(r2[coul_mask])
                        u_dir_le += float(
                            tables.coulomb_constant
                            * np.sum(
                                q_chunk[coul_mask] * erfc(tables.alpha * dist_c) / dist_c,
                                dtype=np.float64,
                            )
                        )

                if need_le_lj:
                    eps_chunk = np.sqrt(eps_lig[:, None] * eps_env[e_start:e_end][None, :])
                    if tables.lj_one_four_scale != 1.0:
                        for local_e in range(e_start, e_end):
                            of_ligs = tables.le_14_lj_by_env.get(local_e)
                            if of_ligs is not None:
                                eps_chunk[of_ligs, local_e - e_start] *= tables.lj_one_four_scale
                    sig_chunk = 0.5 * (sig_lig[:, None] + sig_env[e_start:e_end][None, :])
                    lj_mask = active_mask & (eps_chunk > 0.0) & (sig_chunk > 0.0)
                    if has_contact and has_hard_core and np.any(contact_mask & lj_mask):
                        row, column = np.argwhere(contact_mask & lj_mask)[0]
                        _refuse_contact(
                            frame_idx,
                            int(tables.lig_atoms[row]),
                            int(tables.env_atoms[e_start + column]),
                            "Lennard-Jones",
                        )
                    if np.any(lj_mask):
                        safe_sig2 = np.where(lj_mask, sig_chunk * sig_chunk, 1.0)
                        inv_s2_chunk = np.where(lj_mask, 1.0 / safe_sig2, 0.0)
                        for idx_l, lam_lj_val in enumerate(unique_lam_lj):
                            if lam_lj_val == 0.0 and not slope:
                                continue
                            u_lj_le_by_lam[idx_l] += _beutler_lj_energy_fp64(
                                r2,
                                lj_mask,
                                inv_sigma2=inv_s2_chunk,
                                epsilon_ij=eps_chunk,
                                lambda_lj=lam_lj_val,
                                softcore_alpha=alpha_sc,
                                cutoff=tables.lj_cutoff,
                                lj_shift=tables.lj_shift,
                                switch_distance=tables.switch_distance,
                                slope=slope,
                            )

        # 2. Remaining electrostatics: sparse L-E, L-L, reciprocal, self, plasma, vacuum.
        a_elec = 0.0
        b_elec = 0.0
        u_vac_ll = 0.0
        if tables.has_ligand_charges and wants_charges:
            if needs_scaled_charges:
                u_corr_le = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.le_corr_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="erf_neg",
                    alpha=tables.alpha,
                )
                u_exc_le = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.le_exc_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="bare",
                )
                u_14_le = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.le_14_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="bare",
                )
                u_dir_ll = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.ll_direct_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="erfc",
                    alpha=tables.alpha,
                    cutoff=elec_cutoff,
                )
                u_corr_ll = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.ll_corr_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="erf_neg",
                    alpha=tables.alpha,
                )
                u_exc_ll = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.ll_exc_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="bare",
                )
                u_14_ll = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.ll_14_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="bare",
                )
                u_recip_le, u_recip_ll = _reciprocal_ewald_le_ll_fp64(
                    coords_lig,
                    tables.q_lig,
                    coords_env,
                    tables.q_env,
                    grid,
                )
                plasma_pref = (
                    -tables.coulomb_constant
                    * math.pi
                    / (2.0 * tables.alpha * tables.alpha * grid.volume)
                )
                u_plasma_lin = plasma_pref * (2.0 * tables.net_q_env * tables.net_q_lig)
                u_plasma_quad = plasma_pref * (tables.net_q_lig * tables.net_q_lig)

                a_elec = u_dir_le + u_corr_le + u_exc_le + u_14_le + u_recip_le + u_plasma_lin
                b_elec = (
                    u_dir_ll
                    + u_corr_ll
                    + u_exc_ll
                    + u_14_ll
                    + u_recip_ll
                    + tables.u_self_lig
                    + u_plasma_quad
                )

            if not ann_elec:
                u_vac_ll = _eval_sparse_coul_fp64(
                    pos,
                    cmat,
                    tables.ll_vac_coul,
                    coulomb_constant=tables.coulomb_constant,
                    frame=frame_idx,
                    cancelled_pairs=tables.cancelled_coul_pairs,
                    mode="bare",
                )

        # 3. Remaining LJ: L-L regular, L-E exceptions, L-L exceptions, dispersion tail.
        u_lj_total_by_lam = u_lj_le_by_lam.copy()
        if not ann_lj and not slope:
            u_ll_const = _eval_sparse_lj_fp64(
                pos,
                cmat,
                tables.ll_regular_lj,
                frame=frame_idx,
                lambda_lj=1.0,
                softcore_alpha=0.0,
                cutoff=tables.lj_cutoff,
                lj_shift=tables.lj_shift,
                switch_distance=tables.switch_distance,
            ) + _eval_sparse_lj_fp64(
                pos,
                cmat,
                tables.ll_exc_lj,
                frame=frame_idx,
                lambda_lj=1.0,
                softcore_alpha=0.0,
                cutoff=None,
                lj_shift=False,
                switch_distance=None,
            )
            u_lj_total_by_lam += u_ll_const

        for idx_l, lam_lj_val in enumerate(unique_lam_lj if wants_lj else ()):
            if lam_lj_val > 0.0 or slope:
                u_lj_total_by_lam[idx_l] += _eval_sparse_lj_fp64(
                    pos,
                    cmat,
                    tables.le_exc_lj,
                    frame=frame_idx,
                    lambda_lj=lam_lj_val,
                    softcore_alpha=alpha_sc,
                    cutoff=None,
                    lj_shift=False,
                    switch_distance=None,
                    slope=slope,
                )
                if ann_lj:
                    u_lj_total_by_lam[idx_l] += _eval_sparse_lj_fp64(
                        pos,
                        cmat,
                        tables.ll_regular_lj,
                        frame=frame_idx,
                        lambda_lj=lam_lj_val,
                        softcore_alpha=alpha_sc,
                        cutoff=tables.lj_cutoff,
                        lj_shift=tables.lj_shift,
                        switch_distance=tables.switch_distance,
                        slope=slope,
                    ) + _eval_sparse_lj_fp64(
                        pos,
                        cmat,
                        tables.ll_exc_lj,
                        frame=frame_idx,
                        lambda_lj=lam_lj_val,
                        softcore_alpha=alpha_sc,
                        cutoff=None,
                        lj_shift=False,
                        switch_distance=None,
                        slope=slope,
                    )
            if tables.use_dispersion_correction:
                scaled, kept = (
                    (tables.disp_c_le + tables.disp_c_ll, 0.0)
                    if ann_lj
                    else (tables.disp_c_le, tables.disp_c_ll)
                )
                c_disp = scaled if slope else lam_lj_val * scaled + kept
                u_lj_total_by_lam[idx_l] += c_disp / grid.volume

        # 4. Combine electrostatics, sterics, and restraint across all K states.
        if couplings is not None:
            lam_e = float(lam_e_arr[0])
            slopes = {
                "lambda_electrostatics": a_elec
                + 2.0 * lam_e * (b_elec - (0.0 if ann_elec else u_vac_ll)),
                "lambda_lj": float(u_lj_total_by_lam[0]),
                "lambda_restraints": (
                    0.0 if u_rest_frames is None else float(u_rest_frames[frame_idx])
                ),
            }
            u_kn[:, frame_idx] = [slopes[name] / kbt_val for name in couplings]
            if not np.all(np.isfinite(u_kn[:, frame_idx])):
                msg = f"frame {frame_idx} has a derivative that float64 cannot represent"
                raise ValueError(msg)
            continue

        u_elec_states = np.where(
            lam_e_arr > 0.0,
            lam_e_arr * a_elec + (lam_e_arr * lam_e_arr) * b_elec,
            0.0,
        )
        if not ann_elec:
            u_elec_states = u_elec_states + (1.0 - lam_e_arr * lam_e_arr) * u_vac_ll

        u_total_states = u_elec_states + u_lj_total_by_lam[state_lj_idx]
        if u_rest_frames is not None:
            u_total_states = u_total_states + lam_rest_arr * float(u_rest_frames[frame_idx])
        u_kn[:, frame_idx] = u_total_states / kbt_val
        if not np.all(np.isfinite(u_kn[:, frame_idx])):
            msg = f"frame {frame_idx} has a reduced energy that float64 cannot represent"
            raise ValueError(msg)

    return u_kn
