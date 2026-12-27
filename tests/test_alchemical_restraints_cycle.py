"""Tests for COM and Boresch restraints, FP64 alchemical u_kn, and ABFE cycles."""

from __future__ import annotations

import math
import tracemalloc
import warnings

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import IntegrationWarning, quad
from scipy.special import erf as sp_erf
from scipy.special import erfc as sp_erfc

import mlx_atomistic._nearest_image as nearest_image
import mlx_atomistic.enhanced_sampling as enhanced_sampling
import mlx_atomistic.enhanced_sampling._alchemical_ukn as alchemical_ukn
from mlx_atomistic import _admission
from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling import (
    ABFECycleResult,
    AlchemicalLigandPotential,
    AlchemicalState,
    BoreschRestraintPotential,
    COMRestraintPotential,
    assemble_abfe_cycle,
    build_alchemical_force_terms,
    evaluate_alchemical_u_kn,
    wrap_periodic_angle,
)
from mlx_atomistic.enhanced_sampling._alchemical_ukn import (
    _eval_sparse_coul_fp64,
    _eval_sparse_lj_fp64,
    _PairCoulombFP64,
    _PairLJFP64,
)
from mlx_atomistic.enhanced_sampling._restraints_helpers import (
    _angle_fp64,
    _dihedral_iupac_fp64,
    _group_com_fp64,
    _minimum_image_fp64,
)
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import HarmonicBondPotential, NonbondedPotential
from mlx_atomistic.interaction_engine import _DeviceFusedHalfSchedule32
from mlx_atomistic.nonbonded import diagonal_strain_virial
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM

_V0_ANGSTROM3 = 1660.539067
_KBT_300K = 2.494338785445972


def _triclinic_cell_matrix(scale: float = 1.0) -> np.ndarray:
    return scale * np.array(
        [
            [12.0, 0.0, 0.0],
            [2.4, 11.5, 0.0],
            [1.1, -1.7, 13.0],
        ],
        dtype=np.float64,
    )


def _fd_forces_fp64(energy_fn, positions: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    forces = np.zeros_like(positions, dtype=np.float64)
    for idx in np.ndindex(positions.shape):
        shift = np.zeros_like(positions, dtype=np.float64)
        shift[idx] = eps
        forces[idx] = -(energy_fn(positions + shift) - energy_fn(positions - shift)) / (2.0 * eps)
    return forces


def _fd_atomic_virial_fp64(
    energy_fn,
    positions: np.ndarray,
    cell_matrix: np.ndarray | None,
    eps: float = 1e-5,
) -> np.ndarray:
    virial = np.zeros((3, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            pos_p = positions @ (eye + delta)
            pos_m = positions @ (eye - delta)
            cell_p = None if cell_matrix is None else cell_matrix @ (eye + delta)
            cell_m = None if cell_matrix is None else cell_matrix @ (eye - delta)
            virial[a, b] = -(energy_fn(pos_p, cell_p) - energy_fn(pos_m, cell_m)) / (2.0 * eps)
    return virial


def _fd_unwrapped_molecular_virial_fp64(
    energy_fn,
    positions: np.ndarray,
    cell_matrix: np.ndarray,
    molecule_ids: np.ndarray,
    *,
    eps: float = 1e-5,
) -> np.ndarray:
    unwrapped = positions.copy()
    centers = np.zeros_like(positions)
    for mol_id in np.unique(molecule_ids).tolist():
        idx = np.flatnonzero(molecule_ids == mol_id)
        anchor = positions[idx[0]]
        rel = _minimum_image_fp64(positions[idx] - anchor[None, :], cell_matrix)
        mol_unwrapped = anchor[None, :] + rel
        unwrapped[idx] = mol_unwrapped
        centers[idx] = np.mean(mol_unwrapped, axis=0, keepdims=True)
    internal = unwrapped - centers

    virial = np.zeros((3, 3), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = eps
            pos_p = centers @ (eye + delta) + internal
            pos_m = centers @ (eye - delta) + internal
            cell_p = cell_matrix @ (eye + delta)
            cell_m = cell_matrix @ (eye - delta)
            virial[a, b] = -(energy_fn(pos_p, cell_p) - energy_fn(pos_m, cell_m)) / (2.0 * eps)
    return virial


def _make_boresch_geometry() -> np.ndarray:
    """Return 8-atom coordinates with well-conditioned non-collinear Boresch anchors."""

    return np.array(
        [
            [0.3, 1.9, 1.6],   # 0: P1 (receptor)
            [-0.4, 2.3, 2.4],  # 1: P2 (receptor)
            [0.5, 1.5, 2.9],   # 2: P3 (receptor)
            [3.2, 0.2, 3.6],   # 3: L1 (ligand)
            [3.9, -0.5, 3.1],  # 4: L2 (ligand)
            [3.1, 0.4, 4.4],   # 5: L3 (ligand)
            [-0.2, 1.4, 1.3],  # 6: receptor spectator
            [4.1, 0.1, 3.8],   # 7: ligand spectator
        ],
        dtype=np.float64,
    )


def _make_solvated_abfe_fixture(
    *,
    charged_ligand: bool = False,
    use_dispersion_correction: bool = True,
    lj_shift: bool = False,
    switch_distance: float | None = None,
    use_explicit_exceptions: bool = True,
    n_waters: int = 8,
    n_frames: int = 10,
    triclinic: bool = False,
    include_counterion: bool = True,
) -> dict[str, object]:
    """Build a deterministic solvated 8-atom ligand + receptor/water fixture."""

    cutoff = 8.0
    if triclinic:
        cell_mat = np.array(
            [
                [20.0, 0.0, 0.0],
                [3.2, 19.4, 0.0],
                [1.6, -2.1, 19.0],
            ],
            dtype=np.float64,
        )
        cell = Cell.triclinic(cell_mat)
    else:
        cell_mat = np.diag([20.0, 20.0, 20.0])
        cell = Cell.cubic(20.0)

    pme_config = PMEConfig(
        mesh_shape=(40, 40, 40),
        alpha=0.35,
        real_cutoff=cutoff,
        assignment_order=5,
        background_policy=(
            "uniform_neutralizing_plasma"
            if (charged_ligand and not include_counterion)
            else "reject_non_neutral"
        ),
    )

    center = np.asarray([10.0, 10.0, 10.0], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring_r = 1.40
    lig_coords = []
    for k, ang in enumerate(angles):
        z_pucker = 0.08 * (1.0 if k % 2 == 0 else -1.0)
        lig_coords.append(
            center + np.asarray([ring_r * np.cos(ang), ring_r * np.sin(ang), z_pucker])
        )
    lig_coords.append(center + np.asarray([ring_r + 1.45, 0.12, 0.18]))
    lig_coords.append(center + np.asarray([-(ring_r + 1.45), -0.15, -0.22]))

    lig_sigma = [3.40, 3.35, 3.38, 3.42, 3.36, 3.39, 3.15, 3.22]
    lig_eps = [0.36, 0.34, 0.35, 0.38, 0.33, 0.37, 0.45, 0.42]
    if charged_ligand:
        lig_charges = [0.30, -0.10, 0.15, 0.25, -0.12, 0.08, 0.24, 0.20]
    else:
        lig_charges = [0.22, -0.18, 0.14, -0.20, 0.16, -0.12, -0.24, 0.22]

    lig_bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (3, 7)]
    lig_13 = [
        (0, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (0, 4),
        (1, 5),
        (1, 6),
        (5, 6),
        (2, 7),
        (4, 7),
    ]
    lig_14 = [(0, 3), (1, 4), (2, 5), (2, 6), (4, 6), (1, 7), (5, 7)]

    coords = list(lig_coords)
    sigmas = list(lig_sigma)
    epsilons = list(lig_eps)
    charges = list(lig_charges)
    bonds = list(lig_bonds)
    exclusions = list(lig_bonds) + list(lig_13)
    masses = [12.011] * 6 + [14.007, 15.999]

    # Add a 3-atom receptor anchor group near the ligand for restraint tests.
    rec_coords = [
        center + np.asarray([0.2, 4.4, -0.4]),
        center + np.asarray([1.5, 4.7, 0.3]),
        center + np.asarray([1.1, 3.5, 1.1]),
    ]
    rec_start = len(coords)
    coords.extend(rec_coords)
    sigmas.extend([3.3, 3.3, 3.3])
    epsilons.extend([0.35, 0.35, 0.35])
    charges.extend([0.15, -0.30, 0.15])
    rec_bonds = [(rec_start, rec_start + 1), (rec_start + 1, rec_start + 2)]
    bonds.extend(rec_bonds)
    exclusions.extend(rec_bonds + [(rec_start, rec_start + 2)])
    masses.extend([12.011, 14.007, 15.999])

    grid_vals = [2.2, 6.2, 13.8, 17.8]
    water_sites: list[np.ndarray] = []
    for gx in grid_vals:
        for gy in grid_vals:
            for gz in grid_vals:
                pt = np.asarray([gx, gy, gz], dtype=np.float64)
                if np.linalg.norm(pt - center) > 5.8 and all(
                    np.linalg.norm(pt - r) > 3.2 for r in rec_coords
                ):
                    water_sites.append(pt)
    rng = np.random.default_rng(2027)
    oh_len = 0.9572
    hoh_half = np.deg2rad(104.52 * 0.5)
    for site_idx, origin in enumerate(water_sites[:n_waters]):
        o_pos = origin + rng.uniform(-0.25, 0.25, size=3)
        phi = 0.41 * site_idx
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        rot = np.asarray([[c_phi, -s_phi, 0.0], [s_phi, c_phi, 0.0], [0.0, 0.0, 1.0]])
        h1_rel = np.asarray([oh_len * np.sin(hoh_half), oh_len * np.cos(hoh_half), 0.0])
        h2_rel = np.asarray([-oh_len * np.sin(hoh_half), oh_len * np.cos(hoh_half), 0.0])
        h1_pos = o_pos + rot @ h1_rel
        h2_pos = o_pos + rot @ h2_rel
        o_idx = len(coords)
        coords.extend([o_pos, h1_pos, h2_pos])
        sigmas.extend([3.15061, 1.0, 1.0])
        epsilons.extend([0.6364, 0.0, 0.0])
        charges.extend([-0.834, 0.417, 0.417])
        bonds.extend([(o_idx, o_idx + 1), (o_idx, o_idx + 2)])
        exclusions.extend([(o_idx, o_idx + 1), (o_idx, o_idx + 2), (o_idx + 1, o_idx + 2)])
        masses.extend([15.999, 1.008, 1.008])

    if charged_ligand and include_counterion:
        coords.append(np.asarray([2.0, 10.0, 18.0], dtype=np.float64))
        sigmas.append(4.40)
        epsilons.append(0.4184)
        charges.append(-1.0)
        masses.append(35.45)

    n_atoms = len(coords)
    base_pos = np.asarray(coords, dtype=np.float64)
    sigma_np = np.asarray(sigmas, dtype=np.float32)
    eps_np = np.asarray(epsilons, dtype=np.float32)
    charges_np = np.asarray(charges, dtype=np.float32)
    masses_np = np.asarray(masses, dtype=np.float64)

    lj_14_scale = 0.5
    coul_14_scale = 1.0 / 1.2
    if use_explicit_exceptions:
        exc_pairs = list(lig_14)
        exc_q = [coul_14_scale * float(charges_np[i]) * float(charges_np[j]) for i, j in lig_14]
        exc_sig = [0.5 * (float(sigma_np[i]) + float(sigma_np[j])) for i, j in lig_14]
        exc_eps = [
            lj_14_scale * float(np.sqrt(float(eps_np[i]) * float(eps_np[j]))) for i, j in lig_14
        ]
        topology = Topology.from_sequences(
            n_atoms=n_atoms,
            bonds=bonds,
            exclusions=exclusions,
            nonbonded_exception_pairs=exc_pairs,
        )
        nonbonded = NonbondedPotential(
            sigma=sigma_np,
            epsilon=eps_np,
            charges=charges_np,
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=cutoff,
            lj_shift=lj_shift,
            switch_distance=switch_distance,
            electrostatics="pme",
            pme_config=pme_config,
            topology=topology,
            exception_pairs=exc_pairs,
            exception_charge_products=exc_q,
            exception_sigma=exc_sig,
            exception_epsilon=exc_eps,
            use_dispersion_correction=use_dispersion_correction,
        )
    else:
        topology = Topology.from_sequences(
            n_atoms=n_atoms,
            bonds=bonds,
            exclusions=exclusions,
            one_four_pairs=lig_14,
        )
        nonbonded = NonbondedPotential(
            sigma=sigma_np,
            epsilon=eps_np,
            charges=charges_np,
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=cutoff,
            lj_shift=lj_shift,
            switch_distance=switch_distance,
            electrostatics="pme",
            pme_config=pme_config,
            topology=topology,
            lj_one_four_scale=lj_14_scale,
            coulomb_one_four_scale=coul_14_scale,
            use_dispersion_correction=use_dispersion_correction,
        )

    # Generate deterministic perturbed frames (keeping geometry collision-free).
    frame_rng = np.random.default_rng(909)
    frames = np.empty((n_frames, n_atoms, 3), dtype=np.float64)
    for f_idx in range(n_frames):
        frames[f_idx] = base_pos + frame_rng.uniform(-0.18, 0.18, size=base_pos.shape)

    bond_term = HarmonicBondPotential(
        bonds=[(0, 1), (1, 2)],
        k=[100.0, 100.0],
        length=[1.4, 1.4],
    )
    return {
        "frames": frames,
        "cell": cell,
        "cell_mat": cell_mat,
        "pme_config": pme_config,
        "cutoff": cutoff,
        "nonbonded": nonbonded,
        "bond_term": bond_term,
        "alchemical_atoms": tuple(range(8)),
        "receptor_atoms": (rec_start, rec_start + 1, rec_start + 2),
        "sigma_np": sigma_np,
        "eps_np": eps_np,
        "charges_np": charges_np,
        "masses_np": masses_np,
        "exclusions": exclusions,
        "lig_14": lig_14,
        "lj_14_scale": lj_14_scale,
        "coul_14_scale": coul_14_scale,
    }


def test_lazy_exports_from_enhanced_sampling_package():
    expected = {
        "ABFECycleResult",
        "AlchemicalLigandPotential",
        "AlchemicalState",
        "BoreschRestraintPotential",
        "COMRestraintPotential",
        "assemble_abfe_cycle",
        "build_alchemical_force_terms",
        "evaluate_alchemical_u_kn",
    }
    assert expected.issubset(set(enhanced_sampling.__all__))
    assert expected.issubset(set(dir(enhanced_sampling)))
    assert enhanced_sampling.COMRestraintPotential is COMRestraintPotential
    assert enhanced_sampling.BoreschRestraintPotential is BoreschRestraintPotential
    assert enhanced_sampling.evaluate_alchemical_u_kn is evaluate_alchemical_u_kn
    assert enhanced_sampling.assemble_abfe_cycle is assemble_abfe_cycle
    assert enhanced_sampling.ABFECycleResult is ABFECycleResult
    assert enhanced_sampling.AlchemicalState is AlchemicalState
    assert enhanced_sampling.AlchemicalLigandPotential is AlchemicalLigandPotential
    assert enhanced_sampling.build_alchemical_force_terms is build_alchemical_force_terms


def test_com_and_boresch_restraint_validation():
    masses = np.array([12.0, 1.0, 14.0, 16.0, 0.0], dtype=np.float64)
    # Zero mass on an inactive atom (index 4) is allowed.
    com = COMRestraintPotential(
        receptor_atoms=[0, 1],
        ligand_atoms=[2, 3],
        masses=masses,
        r0=2.5,
        spring_constant=20.0,
        flat_bottom_radius=0.3,
        lambda_restraints=0.5,
    )
    assert com.uses_neighbor_list is False
    assert com._neighbor_tile_diagnostic_policy == "ignore"
    assert com.supports_compile is True
    assert com.supports_virial is True
    assert com.analytic_virial_supported is True

    for bad_kwargs in (
        {"receptor_atoms": [], "ligand_atoms": [2, 3]},
        {"receptor_atoms": [0, 0], "ligand_atoms": [2, 3]},
        {"receptor_atoms": [0, 2], "ligand_atoms": [2, 3]},
        {"receptor_atoms": [-1, 0], "ligand_atoms": [2, 3]},
        {"receptor_atoms": [True, 1], "ligand_atoms": [2, 3]},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 4]},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "masses": masses[:3]},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "masses": [12.0, -1.0, 14.0, 16.0]},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "masses": [12.0, np.nan, 14.0, 16.0]},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "r0": -0.1},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "r0": True},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "spring_constant": -1.0},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "flat_bottom_radius": -0.1},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "lambda_restraints": -0.01},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "lambda_restraints": 1.01},
        {"receptor_atoms": [0, 1], "ligand_atoms": [2, 3], "lambda_restraints": True},
    ):
        params = {
            "receptor_atoms": [0, 1],
            "ligand_atoms": [2, 3],
            "masses": masses,
            "spring_constant": 10.0,
        }
        params.update(bad_kwargs)
        with pytest.raises(ValueError):
            COMRestraintPotential(**params)

    com_zero_k = COMRestraintPotential(
        receptor_atoms=[0, 1],
        ligand_atoms=[2, 3],
        masses=masses,
        spring_constant=0.0,
    )
    with pytest.raises(ValueError, match="spring_constant > 0"):
        com_zero_k.standard_state_correction(_KBT_300K)
    with pytest.raises(ValueError):
        com.standard_state_correction(0.0)
    with pytest.raises(ValueError):
        com.standard_state_correction(True)
    with pytest.raises(ValueError):
        com.standard_state_correction(_KBT_300K, standard_volume_angstrom3=-1.0)

    # Boresch validation including collinearity guard sin(theta_0) <= 0.15.
    base_boresch = {
        "anchor_atoms": (0, 1, 2, 3, 4, 5),
        "r0": 4.2,
        "theta_a0": 1.4,
        "theta_b0": 1.6,
        "phi_a0": 3.5,
        "phi_b0": -4.0,
        "phi_c0": math.pi,
        "k_r": 25.0,
        "k_theta_a": 15.0,
        "k_theta_b": 15.0,
        "k_phi_a": 10.0,
        "k_phi_b": 10.0,
        "k_phi_c": 10.0,
    }
    boresch = BoreschRestraintPotential(**base_boresch)
    assert boresch.uses_neighbor_list is False
    assert boresch._neighbor_tile_diagnostic_policy == "ignore"
    assert boresch.supports_compile is True
    assert boresch.supports_virial is True
    assert boresch.analytic_virial_supported is True
    assert -math.pi <= boresch.phi_a0 < math.pi
    assert -math.pi <= boresch.phi_b0 < math.pi
    assert boresch.phi_c0 == pytest.approx(-math.pi, abs=1e-12)

    collinear_lo = math.asin(0.15)
    collinear_hi = math.pi - math.asin(0.15)
    for bad_update in (
        {"anchor_atoms": (0, 1, 2, 3, 4)},
        {"anchor_atoms": (0, 1, 2, 3, 4, 4)},
        {"anchor_atoms": (0, 1, -2, 3, 4, 5)},
        {"anchor_atoms": (True, 1, 2, 3, 4, 5)},
        {"anchor_atoms": "012345"},
        {"r0": 0.0},
        {"r0": -1.0},
        {"theta_a0": 0.0},
        {"theta_a0": math.pi},
        {"theta_a0": collinear_lo - 1e-6},
        {"theta_a0": collinear_hi + 1e-6},
        {"theta_b0": 0.1},
        {"theta_b0": math.pi - 0.1},
        {"phi_a0": float("nan")},
        {"k_r": -1.0},
        {"k_theta_a": -0.5},
        {"k_phi_c": float("inf")},
        {"lambda_restraints": 1.2},
    ):
        params = dict(base_boresch)
        params.update(bad_update)
        with pytest.raises(ValueError):
            BoreschRestraintPotential(**params)

    boresch_zero_kr = BoreschRestraintPotential(**{**base_boresch, "k_r": 0.0})
    with pytest.raises(ValueError, match="k_r > 0"):
        boresch_zero_kr.standard_state_correction(_KBT_300K)

    boresch_zero_kphi = BoreschRestraintPotential(**{**base_boresch, "k_phi_c": 0.0})
    assert math.isfinite(boresch_zero_kphi.standard_state_correction(_KBT_300K, analytical=False))
    with pytest.raises(ValueError, match="k_phi_c > 0"):
        boresch_zero_kphi.standard_state_correction(_KBT_300K, analytical=True)

    with pytest.raises(ValueError):
        boresch.standard_state_correction(_KBT_300K, symmetry_number=0)
    with pytest.raises(ValueError):
        boresch.standard_state_correction(_KBT_300K, symmetry_number=True)
    with pytest.raises(TypeError):
        boresch.standard_state_correction(_KBT_300K, analytical=1)  # type: ignore[arg-type]


def test_evaluate_alchemical_u_kn_and_assemble_abfe_cycle_validation():
    fx = _make_solvated_abfe_fixture(n_waters=2, n_frames=3)
    states = [AlchemicalState(1.0, 1.0), AlchemicalState(0.0, 0.0)]

    with pytest.raises(ValueError):
        evaluate_alchemical_u_kn(
            fx["frames"][0],  # 2D rejected
            fx["cell"],
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            kbt=_KBT_300K,
        )
    with pytest.raises(ValueError):
        evaluate_alchemical_u_kn(
            fx["frames"][:0],
            fx["cell"],
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            kbt=_KBT_300K,
        )
    with pytest.raises(ValueError):
        evaluate_alchemical_u_kn(
            fx["frames"],
            None,  # type: ignore[arg-type]
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            kbt=_KBT_300K,
        )
    with pytest.raises(ValueError):
        evaluate_alchemical_u_kn(
            fx["frames"],
            np.zeros((3, 3)),
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            kbt=_KBT_300K,
        )
    with pytest.raises(ValueError):
        evaluate_alchemical_u_kn(
            fx["frames"],
            fx["cell"],
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=[],
            kbt=_KBT_300K,
        )
    with pytest.raises(TypeError):
        evaluate_alchemical_u_kn(
            fx["frames"],
            fx["cell"],
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=[(1.0, 1.0)],  # type: ignore[list-item]
            kbt=_KBT_300K,
        )
    with pytest.raises(TypeError):
        evaluate_alchemical_u_kn(
            fx["frames"],
            fx["cell"],
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            restraint=fx["bond_term"],  # type: ignore[arg-type]
            kbt=_KBT_300K,
        )
    for bad_tol in (0.0, -1e-6, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError):
            evaluate_alchemical_u_kn(
                fx["frames"],
                fx["cell"],
                base_force_terms=[fx["nonbonded"]],
                alchemical_atoms=fx["alchemical_atoms"],
                states=states,
                kbt=_KBT_300K,
                ewald_reciprocal_tolerance=bad_tol,
            )

    u_one = np.zeros((1, 10), dtype=np.float64)
    n_one = np.array([10], dtype=np.int64)
    u_two = np.zeros((2, 10), dtype=np.float64)
    n_two = np.array([5, 5], dtype=np.int64)
    with pytest.raises(ValueError, match="at least 2"):
        assemble_abfe_cycle(
            u_one, n_one, u_two, n_two, restraint_correction_kj_mol=-10.0, kbt=_KBT_300K
        )
    with pytest.raises(ValueError, match="at least 2"):
        assemble_abfe_cycle(
            u_two, n_two, u_one, n_one, restraint_correction_kj_mol=-10.0, kbt=_KBT_300K
        )
    with pytest.raises(ValueError):
        assemble_abfe_cycle(
            u_two, n_two, u_two, n_two, restraint_correction_kj_mol=float("nan"), kbt=_KBT_300K
        )
    with pytest.raises(ValueError):
        assemble_abfe_cycle(
            u_two, n_two, u_two, n_two, restraint_correction_kj_mol=-5.0, kbt=0.0
        )


@pytest.mark.parametrize("cell_kind", ["none", "cubic", "triclinic"])
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.25])
def test_com_restraint_forces_atomic_virial_and_fp64_parity(
    cell_kind: str,
    flat_bottom_radius: float,
):
    cell_mat = (
        None
        if cell_kind == "none"
        else np.diag([12.0, 12.0, 12.0])
        if cell_kind == "cubic"
        else _triclinic_cell_matrix()
    )
    cell = None if cell_mat is None else Cell(cell_mat)

    unwrapped = np.array(
        [
            [0.2, 2.0, 2.0],
            [-0.5, 2.4, 2.2],
            [0.6, 1.5, 2.5],
            [3.2, 0.1, 3.4],
            [3.8, -0.6, 3.1],
            [2.9, 0.5, 3.9],
        ],
        dtype=np.float64,
    )
    positions = unwrapped.copy()
    if cell_mat is not None:
        frac = positions @ np.linalg.inv(cell_mat)
        positions = (frac - np.floor(frac)) @ cell_mat

    masses = np.array([12.0, 1.0, 16.0, 14.0, 12.0, 1.0], dtype=np.float64)
    lam = 0.65
    restraint = COMRestraintPotential(
        receptor_atoms=[0, 1, 2],
        ligand_atoms=[3, 4, 5],
        masses=masses,
        r0=2.6,
        spring_constant=28.0,
        flat_bottom_radius=flat_bottom_radius,
        lambda_restraints=lam,
    )

    def ref_energy(p: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        com_r = _group_com_fp64(
            p,
            np.array([0, 1, 2]),
            masses[:3] / np.sum(masses[:3]),
            cmat,
        )
        com_l = _group_com_fp64(
            p,
            np.array([3, 4, 5]),
            masses[3:] / np.sum(masses[3:]),
            cmat,
        )
        dr = _minimum_image_fp64(com_l - com_r, cmat)
        d = math.sqrt(float(np.dot(dr, dr)) + 1e-24)
        excess = max(0.0, abs(d - 2.6) - flat_bottom_radius)
        return float(lam * 0.5 * 28.0 * excess * excess)

    pos_mx = mx.array(positions.astype(np.float32))
    e_pot = restraint.potential_energy(pos_mx, cell=cell)
    e_ef, f_ef = restraint.energy_forces(pos_mx, cell=cell)
    e_vir, f_vir, w_vir = restraint.energy_forces_virial(pos_mx, cell=cell)
    mx.eval(e_pot, e_ef, f_ef, e_vir, f_vir, w_vir)

    ref_e = ref_energy(positions)
    assert float(e_pot) == pytest.approx(ref_e, abs=1e-4)
    assert float(e_ef) == pytest.approx(float(e_pot), abs=1e-6)
    assert float(e_vir) == pytest.approx(float(e_pot), abs=1e-6)
    np.testing.assert_allclose(np.asarray(f_ef), _fd_forces_fp64(ref_energy, positions), atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_vir), np.asarray(f_ef), atol=1e-6)
    np.testing.assert_allclose(np.sum(np.asarray(f_ef), axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(w_vir),
        _fd_atomic_virial_fp64(ref_energy, positions, cell_mat),
        atol=1e-3,
    )

    # Check exact zero inside the flat-bottom region.
    if flat_bottom_radius > 0.0:
        wide_fb = COMRestraintPotential(
            receptor_atoms=[0, 1, 2],
            ligand_atoms=[3, 4, 5],
            masses=masses,
            r0=2.6,
            spring_constant=28.0,
            flat_bottom_radius=5.0,
            lambda_restraints=lam,
        )
        e_in, f_in, w_in = wide_fb.energy_forces_virial(pos_mx, cell=cell)
        mx.eval(e_in, f_in, w_in)
        assert float(e_in) == 0.0
        np.testing.assert_array_equal(np.asarray(f_in), 0.0)
        np.testing.assert_array_equal(np.asarray(w_in), 0.0)
        assert wide_fb.unscaled_energy_fp64(positions, cells=cell_mat)[0] == 0.0

    # unscaled_energy_fp64 accepts 2D, 3D, Cell, Sequence[Cell], and arrays.
    e_single_f64 = restraint.unscaled_energy_fp64(positions, cells=cell_mat)
    assert e_single_f64.shape == (1,) and e_single_f64.dtype == np.float64
    assert e_single_f64[0] == pytest.approx(ref_e / lam, abs=1e-12)
    e_single_cell = restraint.unscaled_energy_fp64(positions, cells=cell)
    cell_mat_f32 = None if cell is None else np.asarray(cell.matrix, dtype=np.float64)
    assert e_single_cell[0] == pytest.approx(ref_energy(positions, cell_mat_f32) / lam, abs=1e-12)
    batch = np.stack([positions, unwrapped], axis=0)
    e_batch = restraint.unscaled_energy_fp64(batch, cells=cell_mat)
    np.testing.assert_allclose(e_batch, [ref_e / lam, ref_e / lam], atol=1e-12)
    if cell is not None:
        e_seq = restraint.unscaled_energy_fp64(batch, cells=[cell, cell])
        np.testing.assert_allclose(
            e_seq,
            [ref_energy(positions, cell_mat_f32) / lam, ref_energy(unwrapped, cell_mat_f32) / lam],
            atol=1e-12,
        )
        if cell_kind == "cubic":
            # Raw (3, 3) is rejected as ambiguous when n_frames == 3.
            batch3 = np.stack([positions, positions, positions], axis=0)
            lengths3 = np.array([[12.0, 12.0, 12.0]] * 3, dtype=np.float64)
            with pytest.raises(
                ValueError,
                match=r"ambiguous cells array of shape \(3, 3\) for n_frames=3",
            ):
                restraint.unscaled_energy_fp64(batch3, cells=lengths3)
            cells3 = np.stack([cell_mat, cell_mat, cell_mat], axis=0)
            np.testing.assert_allclose(
                restraint.unscaled_energy_fp64(batch3, cells=cells3),
                np.full(3, ref_e / lam),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                restraint.unscaled_energy_fp64(batch3, cells=cell),
                np.full(3, ref_energy(positions, cell_mat_f32) / lam),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                restraint.unscaled_energy_fp64(batch3, cells=[cell, cell, cell]),
                np.full(3, ref_energy(positions, cell_mat_f32) / lam),
                atol=1e-12,
            )


@pytest.mark.parametrize("cell_kind", ["none", "cubic", "triclinic"])
def test_boresch_restraint_forces_atomic_virial_and_wrap_parity(cell_kind: str):
    cell_mat = (
        None
        if cell_kind == "none"
        else np.diag([12.0, 12.0, 12.0])
        if cell_kind == "cubic"
        else _triclinic_cell_matrix()
    )
    cell = None if cell_mat is None else Cell(cell_mat)

    unwrapped = _make_boresch_geometry()
    positions = unwrapped.copy()
    if cell_mat is not None:
        frac = positions @ np.linalg.inv(cell_mat)
        positions = (frac - np.floor(frac)) @ cell_mat

    # Deliberately choose phi0 values that wrap across +-pi relative to current angles.
    p = unwrapped
    phi_a_now = _dihedral_iupac_fp64(p[0], p[1], p[2], p[3], None)
    phi_b_now = _dihedral_iupac_fp64(p[1], p[2], p[3], p[4], None)
    phi_c_now = _dihedral_iupac_fp64(p[2], p[3], p[4], p[5], None)
    # Place phi_a0 across the +-pi branch cut by adding ~2.7 rad so wrap is exercised.
    phi_a0 = float(wrap_periodic_angle(phi_a_now + 2.7))
    phi_b0 = float(wrap_periodic_angle(phi_b_now - 0.5))
    phi_c0 = float(wrap_periodic_angle(phi_c_now + 0.6))

    lam = 0.7
    restraint = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=3.1,
        theta_a0=1.25,
        theta_b0=1.75,
        phi_a0=phi_a0,
        phi_b0=phi_b0,
        phi_c0=phi_c0,
        k_r=35.0,
        k_theta_a=22.0,
        k_theta_b=18.0,
        k_phi_a=16.0,
        k_phi_b=14.0,
        k_phi_c=12.0,
        lambda_restraints=lam,
    )

    def ref_energy(pos: np.ndarray, cmat: np.ndarray | None = cell_mat) -> float:
        dr = _minimum_image_fp64(pos[3] - pos[2], cmat)
        r = math.sqrt(float(np.dot(dr, dr)) + 1e-24)
        th_a = _angle_fp64(_minimum_image_fp64(pos[1] - pos[2], cmat), dr)
        th_b = _angle_fp64(-dr, _minimum_image_fp64(pos[4] - pos[3], cmat))
        ph_a = _dihedral_iupac_fp64(pos[0], pos[1], pos[2], pos[3], cmat)
        ph_b = _dihedral_iupac_fp64(pos[1], pos[2], pos[3], pos[4], cmat)
        ph_c = _dihedral_iupac_fp64(pos[2], pos[3], pos[4], pos[5], cmat)
        return float(
            lam
            * (
                0.5 * 35.0 * (r - 3.1) ** 2
                + 0.5 * 22.0 * (th_a - 1.25) ** 2
                + 0.5 * 18.0 * (th_b - 1.75) ** 2
                + 0.5 * 16.0 * float(wrap_periodic_angle(ph_a - phi_a0)) ** 2
                + 0.5 * 14.0 * float(wrap_periodic_angle(ph_b - phi_b0)) ** 2
                + 0.5 * 12.0 * float(wrap_periodic_angle(ph_c - phi_c0)) ** 2
            )
        )

    pos_mx = mx.array(positions.astype(np.float32))
    e_pot = restraint.potential_energy(pos_mx, cell=cell)
    e_ef, f_ef = restraint.energy_forces(pos_mx, cell=cell)
    e_vir, f_vir, w_vir = restraint.energy_forces_virial(pos_mx, cell=cell)
    mx.eval(e_pot, e_ef, f_ef, e_vir, f_vir, w_vir)

    ref_e = ref_energy(positions)
    assert float(e_pot) == pytest.approx(ref_e, abs=1e-4)
    assert float(e_ef) == pytest.approx(float(e_pot), abs=1e-6)
    assert float(e_vir) == pytest.approx(float(e_pot), abs=1e-6)
    np.testing.assert_allclose(np.asarray(f_ef), _fd_forces_fp64(ref_energy, positions), atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_vir), np.asarray(f_ef), atol=1e-6)
    np.testing.assert_allclose(np.sum(np.asarray(f_ef), axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(w_vir),
        _fd_atomic_virial_fp64(ref_energy, positions, cell_mat),
        atol=1e-3,
    )
    # Atomic virial of any rotationally invariant potential is symmetric.
    w_np = np.asarray(w_vir, dtype=np.float64)
    np.testing.assert_allclose(w_np, w_np.T, atol=1e-4)

    # unscaled_energy_fp64 matches and stays invariant under periodic wrapping.
    e_fp64 = restraint.unscaled_energy_fp64(np.stack([positions, unwrapped], axis=0), cells=cell)
    np.testing.assert_allclose(e_fp64, [ref_e / lam, ref_e / lam], atol=1e-10)


def test_pbc_safe_analytic_virial_compile_and_structured_pipeline():
    unwrapped = _make_boresch_geometry()
    masses = np.array([12.0, 14.0, 16.0, 12.0, 15.0, 1.0, 12.0, 1.0], dtype=np.float64)
    masses_mx = mx.array(masses.astype(np.float32))
    mol_ids_intra = np.zeros(8, dtype=np.int32)
    mol_ids_inter = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=np.int32)

    com_restraint = COMRestraintPotential(
        receptor_atoms=[0, 1, 2],
        ligand_atoms=[3, 4, 5],
        masses=masses,
        r0=2.5,
        spring_constant=25.0,
        flat_bottom_radius=0.1,
    )
    boresch_restraint = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=3.1,
        theta_a0=1.25,
        theta_b0=1.75,
        phi_a0=0.4,
        phi_b0=-0.7,
        phi_c0=1.1,
        k_r=30.0,
        k_theta_a=20.0,
        k_theta_b=18.0,
        k_phi_a=15.0,
        k_phi_b=12.0,
        k_phi_c=10.0,
    )

    for cell_kind, cell_mat in (
        ("ortho", np.diag([12.0, 12.0, 12.0])),
        ("triclinic", _triclinic_cell_matrix()),
    ):
        cell = Cell(cell_mat)
        frac = unwrapped @ np.linalg.inv(cell_mat)
        wrapped = (frac - np.floor(frac)) @ cell_mat
        interior = unwrapped + np.array([4.0, 4.0, 4.0])
        pos_w = mx.array(wrapped.astype(np.float32))
        pos_int = mx.array(interior.astype(np.float32))

        for term in (com_restraint, boresch_restraint):
            # 1. Purely intramolecular returns exact zero even when boundary-straddling.
            v_intra = term.analytic_virial_tensor(
                pos_w,
                cell=cell,
                masses=masses_mx,
                molecule_ids=mol_ids_intra,
            )
            np.testing.assert_array_equal(
                np.asarray(v_intra),
                np.zeros((3, 3), dtype=np.float32),
            )

            # 2. Intermolecular matches PBC-unwrapped rigid-molecule strain FD.
            v_inter = np.asarray(
                term.analytic_virial_tensor(
                    pos_w,
                    cell=cell,
                    masses=masses_mx,
                    molecule_ids=mol_ids_inter,
                ),
                dtype=np.float64,
            )

            def _fp64_e(p: np.ndarray, cmat: np.ndarray, r_term=term) -> float:
                return float(r_term.unscaled_energy_fp64(p, cells=cmat)[0])

            fd_mol = _fd_unwrapped_molecular_virial_fp64(
                _fp64_e,
                wrapped,
                cell_mat,
                mol_ids_inter,
            )
            expected = np.diag(np.diag(fd_mol)) if cell_kind == "ortho" else fd_mol
            np.testing.assert_allclose(v_inter, expected, atol=2e-3, rtol=1e-4)

            if cell_kind == "ortho":
                oracle_int = np.asarray(
                    diagonal_strain_virial(
                        pos_int,
                        cell,
                        term.potential_energy,
                        masses=masses_mx,
                        molecule_ids=mol_ids_inter,
                    ),
                    dtype=np.float64,
                )
                np.testing.assert_allclose(v_inter, oracle_int, atol=1e-3, rtol=1e-4)

    # 3. mx.compile smoke test for both restraints.
    ortho_cell = Cell.cubic(12.0)
    pos_mx = mx.array(unwrapped.astype(np.float32))
    for term in (com_restraint, boresch_restraint):
        compiled_ef = mx.compile(lambda p, t=term: t.energy_forces(p, cell=ortho_cell))
        e_eager, f_eager = term.energy_forces(pos_mx, cell=ortho_cell)
        e_comp, f_comp = compiled_ef(pos_mx)
        mx.eval(e_eager, f_eager, e_comp, f_comp)
        assert float(e_comp) == pytest.approx(float(e_eager), abs=1e-6)
        np.testing.assert_allclose(np.asarray(f_comp), np.asarray(f_eager), atol=1e-6)

    # 4. _PreparedForcePipeline retains structured_owned == True (no diagnostic_pairs).
    class _FakeInteraction32NeighborList:
        def __init__(self, schedule):
            self._schedule = schedule
            self.diagnostic_pairs_accessed = False

        def force_candidates(self, *, prefer_tiles: bool = True):
            del prefer_tiles
            return self._schedule

        @property
        def diagnostic_pairs(self):
            self.diagnostic_pairs_accessed = True
            raise AssertionError("diagnostic_pairs must not be accessed when structured_owned")

    fake_schedule = object.__new__(_DeviceFusedHalfSchedule32)
    object.__setattr__(fake_schedule, "generation", None)
    fake_nl = _FakeInteraction32NeighborList(fake_schedule)
    sentinel_binding = object()

    class _StructuredAcceptingNonbonded:
        _neighbor_tile_diagnostic_policy = "consume"
        cutoff = 5.0

        def _prepare_interaction32_force_binding(self, cell_arg, pair_interactions, interaction32):
            del cell_arg, interaction32
            assert pair_interactions is None
            return sentinel_binding

    pipeline = _PreparedForcePipeline.prepare(
        (_StructuredAcceptingNonbonded(), com_restraint, boresch_restraint),
        cell=ortho_cell,
    )
    bound = pipeline.bind(fake_nl)  # type: ignore[arg-type]
    assert bound.interactions is None
    assert bound.term_bindings == (sentinel_binding, NotImplemented, NotImplemented)
    assert fake_nl.diagnostic_pairs_accessed is False


def test_com_standard_state_correction_exact_analytic_and_flat_bottom():
    masses = np.array([12.0, 12.0], dtype=np.float64)
    # Exact Gaussian integral for r0 = 0, flat_bottom_radius = 0 across stiffness range.
    for k_val in (0.5, 41.84, 4184.0, 1.0e6):
        com = COMRestraintPotential(
            receptor_atoms=[0],
            ligand_atoms=[1],
            masses=masses,
            r0=0.0,
            spring_constant=k_val,
            flat_bottom_radius=0.0,
        )
        z_exact = (2.0 * math.pi * _KBT_300K / k_val) ** 1.5
        dg_exact = -_KBT_300K * math.log(_V0_ANGSTROM3 / z_exact)
        dg_calc = com.standard_state_correction(_KBT_300K, _V0_ANGSTROM3)
        assert dg_calc == pytest.approx(dg_exact, abs=1e-10)
        if z_exact < _V0_ANGSTROM3:
            assert dg_calc < 0.0

    # Non-zero r0 and flat_bottom_radius checked against independent direct quadrature.
    r0 = 4.5
    r_fb = 1.2
    k_val = 250.0
    com_fb = COMRestraintPotential(
        receptor_atoms=[0],
        ligand_atoms=[1],
        masses=masses,
        r0=r0,
        spring_constant=k_val,
        flat_bottom_radius=r_fb,
    )
    r_lo = r0 - r_fb
    r_hi = r0 + r_fb
    z_ref, _ = quad(
        lambda r: 4.0
        * math.pi
        * r
        * r
        * math.exp(-0.5 * k_val * max(0.0, abs(r - r0) - r_fb) ** 2 / _KBT_300K),
        0.0,
        20.0,
        points=[r_lo, r_hi],
        epsabs=0.0,
        epsrel=1e-13,
    )
    dg_ref = -_KBT_300K * math.log(_V0_ANGSTROM3 / z_ref)
    dg_calc = com_fb.standard_state_correction(_KBT_300K, _V0_ANGSTROM3)
    assert dg_calc == pytest.approx(dg_ref, abs=1e-10)
    assert dg_calc < 0.0


def test_radial_restraint_release_and_binding_shift_with_standard_volume():
    # The two central anchors are also the COMs. Every orientation contributes.
    com = COMRestraintPotential(
        receptor_atoms=[2], ligand_atoms=[3], masses=np.ones(6), r0=5.0, spring_constant=0.5
    )
    boresch = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=com.r0,
        theta_a0=math.pi / 2,
        theta_b0=math.pi / 2,
        phi_a0=0.0,
        phi_b0=0.0,
        phi_c0=0.0,
        k_r=com.spring_constant,
        k_theta_a=0.0,
        k_theta_b=0.0,
        k_phi_a=0.0,
        k_phi_b=0.0,
        k_phi_c=0.0,
    )
    release = boresch.standard_state_correction(_KBT_300K)
    com_release = com.standard_state_correction(_KBT_300K, _V0_ANGSTROM3)
    assert release == pytest.approx(com_release, abs=1e-12)
    release_2v = boresch.standard_state_correction(_KBT_300K, 2.0 * _V0_ANGSTROM3)
    shift = _KBT_300K * math.log(2.0)
    assert release > 0.0 > release_2v
    assert release_2v - release == pytest.approx(-shift, abs=1e-12)

    # Identical legs isolate the contribution from releasing the restraint.
    u_kn = np.zeros((2, 2))
    n_k = np.array([1, 1])

    def binding(correction: float) -> float:
        return assemble_abfe_cycle(
            u_kn, n_k, u_kn, n_k, restraint_correction_kj_mol=correction, kbt=_KBT_300K
        ).delta_g_bind

    assert binding(release_2v) - binding(release) == pytest.approx(shift, abs=1e-12)


def test_boresch_standard_state_correction_stiff_symmetry_and_weak_mc():
    # 1. Stiff springs: quadrature matches Boresch (2003) Eq. (32) within 0.05 kJ/mol.
    stiff = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=5.0,
        theta_a0=1.45,
        theta_b0=1.70,
        phi_a0=0.8,
        phi_b0=-1.1,
        phi_c0=2.0,
        k_r=4184.0,
        k_theta_a=418.4,
        k_theta_b=418.4,
        k_phi_a=418.4,
        k_phi_b=418.4,
        k_phi_c=418.4,
    )
    dg_quad = stiff.standard_state_correction(_KBT_300K, _V0_ANGSTROM3, analytical=False)
    dg_asym = stiff.standard_state_correction(_KBT_300K, _V0_ANGSTROM3, analytical=True)
    assert dg_quad < 0.0
    assert abs(dg_quad - dg_asym) <= 0.05

    # Symmetry number shifts by +kbt * ln(sigma) exactly for both modes.
    for sigma in (2, 3, 6):
        shift = _KBT_300K * math.log(float(sigma))
        assert stiff.standard_state_correction(
            _KBT_300K, _V0_ANGSTROM3, symmetry_number=sigma, analytical=False
        ) == pytest.approx(dg_quad + shift, abs=1e-12)
        assert stiff.standard_state_correction(
            _KBT_300K, _V0_ANGSTROM3, symmetry_number=sigma, analytical=True
        ) == pytest.approx(dg_asym + shift, abs=1e-12)

    # 2. Weak springs: quadrature matches direct Monte Carlo 6D rigid-body integration.
    weak = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=4.0,
        theta_a0=0.55,
        theta_b0=2.45,
        phi_a0=0.2,
        phi_b0=-0.5,
        phi_c0=1.2,
        k_r=2.5,
        k_theta_a=3.0,
        k_theta_b=2.0,
        k_phi_a=1.5,
        k_phi_b=1.2,
        k_phi_c=0.8,
    )
    dg_weak_quad = weak.standard_state_correction(_KBT_300K, _V0_ANGSTROM3, analytical=False)

    rng = np.random.default_rng(12345)
    n_mc = 400_000
    r_max = 12.0
    r_s = rng.uniform(0.0, r_max, size=n_mc)
    cos_a = rng.uniform(-1.0, 1.0, size=n_mc)
    cos_b = rng.uniform(-1.0, 1.0, size=n_mc)
    th_a = np.arccos(cos_a)
    th_b = np.arccos(cos_b)
    ph_a = rng.uniform(-np.pi, np.pi, size=n_mc)
    ph_b = rng.uniform(-np.pi, np.pi, size=n_mc)
    ph_c = rng.uniform(-np.pi, np.pi, size=n_mc)

    u_mc = (
        0.5 * weak.k_r * (r_s - weak.r0) ** 2
        + 0.5 * weak.k_theta_a * (th_a - weak.theta_a0) ** 2
        + 0.5 * weak.k_theta_b * (th_b - weak.theta_b0) ** 2
        + 0.5 * weak.k_phi_a * ph_a**2
        + 0.5 * weak.k_phi_b * ph_b**2
        + 0.5 * weak.k_phi_c * ph_c**2
    )
    # Volume of sampling box in (r, cos_a, cos_b, phi_a, phi_b, phi_c):
    # r_max * 2 * 2 * (2*pi)^3. Jacobian factor is r^2.
    domain_vol = r_max * 4.0 * (2.0 * math.pi) ** 3
    samples = (r_s**2) * np.exp(-u_mc / _KBT_300K)
    i6_mc = domain_vol * float(np.mean(samples))
    i6_se = domain_vol * float(np.std(samples, ddof=1)) / math.sqrt(n_mc)
    dg_mc = -_KBT_300K * math.log((8.0 * math.pi * math.pi * _V0_ANGSTROM3) / i6_mc)
    dg_mc_se = _KBT_300K * (i6_se / i6_mc)
    assert abs(dg_weak_quad - dg_mc) <= 2.0 * dg_mc_se + 1e-4


@pytest.mark.parametrize(
    ("use_dispersion", "lj_shift", "switch_distance", "use_explicit_exceptions"),
    [
        (True, False, None, True),
        (False, True, None, True),
        (False, False, 6.5, True),
        (True, False, None, False),
    ],
)
@pytest.mark.parametrize("annihilate", [False, True])
def test_evaluate_alchemical_u_kn_matches_split_term_differences_cpu(
    use_dispersion: bool,
    lj_shift: bool,
    switch_distance: float | None,
    use_explicit_exceptions: bool,
    annihilate: bool,
):
    fx = _make_solvated_abfe_fixture(
        charged_ligand=False,
        use_dispersion_correction=use_dispersion,
        lj_shift=lj_shift,
        switch_distance=switch_distance,
        use_explicit_exceptions=use_explicit_exceptions,
        n_waters=4,
        n_frames=3,
    )
    states = [
        AlchemicalState(1.0, 1.0, 0.0),
        AlchemicalState(0.5, 1.0, 0.5),
        AlchemicalState(0.0, 0.5, 1.0),
        AlchemicalState(0.0, 0.0, 1.0),
    ]
    com_rest = COMRestraintPotential(
        receptor_atoms=fx["receptor_atoms"],
        ligand_atoms=fx["alchemical_atoms"],
        masses=fx["masses_np"],
        r0=4.2,
        spring_constant=15.0,
        flat_bottom_radius=0.2,
    )
    u_kn = evaluate_alchemical_u_kn(
        fx["frames"],
        fx["cell"],
        base_force_terms=[fx["bond_term"], fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        restraint=com_rest,
        kbt=_KBT_300K,
        softcore_alpha=0.5,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    assert u_kn.shape == (len(states), 3)
    assert u_kn.dtype == np.float64
    assert np.all(np.isfinite(u_kn))

    # Compare state differences u_kn[k, n] - u_kn[0, n] against split-term runtime.
    for frame_idx in range(3):
        pos_mx = mx.array(fx["frames"][frame_idx].astype(np.float32))
        e_states = []
        for st in states:
            terms = build_alchemical_force_terms(
                [fx["nonbonded"]],
                alchemical_atoms=fx["alchemical_atoms"],
                state=st,
                softcore_alpha=0.5,
                annihilate_electrostatics=annihilate,
                annihilate_sterics=annihilate,
            )
            r_scaled = COMRestraintPotential(
                receptor_atoms=fx["receptor_atoms"],
                ligand_atoms=fx["alchemical_atoms"],
                masses=fx["masses_np"],
                r0=4.2,
                spring_constant=15.0,
                flat_bottom_radius=0.2,
                lambda_restraints=st.lambda_restraints,
            )
            e_tot = sum(
                float(np.asarray(t.potential_energy(pos_mx, fx["cell"])))
                for t in (*terms, r_scaled)
            )
            e_states.append(e_tot)
        ref_du = (np.asarray(e_states) - e_states[0]) / _KBT_300K
        calc_du = u_kn[:, frame_idx] - u_kn[0, frame_idx]
        np.testing.assert_allclose(calc_du, ref_du, atol=2.0e-3)


def test_evaluate_alchemical_u_kn_triclinic_invariance_and_overlap_safety():
    fx = _make_solvated_abfe_fixture(
        charged_ligand=True,
        use_dispersion_correction=True,
        n_waters=4,
        n_frames=2,
        triclinic=True,
    )
    states = [
        AlchemicalState(1.0, 1.0, 0.0),
        AlchemicalState(0.5, 1.0, 0.5),
        AlchemicalState(0.0, 0.5, 1.0),
        AlchemicalState(0.0, 0.0, 1.0),
    ]
    cell_mat = fx["cell_mat"]
    frames = fx["frames"].copy()

    # Translate individual atoms by lattice vectors: periodic energy must be invariant.
    shifted_frames = frames.copy()
    shifted_frames[0, 0] += cell_mat[0]
    shifted_frames[0, 8] -= cell_mat[1]
    shifted_frames[1, 3] += cell_mat[2] - cell_mat[0]

    u_orig = evaluate_alchemical_u_kn(
        frames,
        fx["cell"],
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        kbt=_KBT_300K,
    )
    u_shift = evaluate_alchemical_u_kn(
        shifted_frames,
        [fx["cell"], fx["cell"]],
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        kbt=_KBT_300K,
    )
    np.testing.assert_allclose(u_orig, u_shift, atol=1e-10)

    # Check exact quadratic electrostatics scaling on triclinic cell at fixed lambda_lj=1.0:
    # U(lam_e) - U(0) = lam_e * A + lam_e^2 * B -> U(0.5) - U(0) = 0.5*A + 0.25*B,
    # U(1.0) - U(0) = A + B, U(0.25) - U(0) = 0.25*A + 0.0625*B.
    elec_states = [
        AlchemicalState(0.0, 1.0),
        AlchemicalState(0.25, 1.0),
        AlchemicalState(0.5, 1.0),
        AlchemicalState(1.0, 1.0),
    ]
    u_el = evaluate_alchemical_u_kn(
        frames,
        cell_mat,
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=elec_states,
        kbt=_KBT_300K,
    )
    du_025 = u_el[1] - u_el[0]
    du_050 = u_el[2] - u_el[0]
    du_100 = u_el[3] - u_el[0]
    b_quad = 2.0 * du_100 - 4.0 * du_050
    a_lin = du_100 - b_quad
    np.testing.assert_allclose(du_025, 0.25 * a_lin + 0.0625 * b_quad, atol=1e-12)

    # Cross-check triclinic FP64 reciprocal + direct + plasma against an
    # independent naive Cartesian Ewald sum (no separable fractional-phase trick)
    # on a 4-atom charged triclinic test system with exclusions and 1-4 pairs.
    tri_mat = np.array(
        [
            [14.0, 0.0, 0.0],
            [2.1, 13.5, 0.0],
            [1.3, -1.6, 13.2],
        ],
        dtype=np.float64,
    )
    tri_pos = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.5, 2.3, 2.1],
            [7.2, 6.4, 5.1],
            [10.5, 9.8, 8.7],
        ],
        dtype=np.float64,
    )
    tri_q = np.array([0.65, -0.15, -0.80, 0.30], dtype=np.float64)
    tri_alpha = 0.35
    tri_cut = 6.0
    tri_top = Topology.from_sequences(n_atoms=4, bonds=[(0, 1)], exclusions=[(0, 1)])
    tri_nb = NonbondedPotential(
        sigma=[3.2, 3.1, 3.3, 3.0],
        epsilon=[0.0, 0.0, 0.0, 0.0],
        charges=tri_q.astype(np.float32),
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=tri_cut,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(24, 24, 24), alpha=tri_alpha, real_cutoff=tri_cut),
        topology=tri_top,
        use_dispersion_correction=False,
    )
    tri_q_f32 = np.asarray(tri_nb.charges, dtype=np.float64)
    tri_states = [AlchemicalState(1.0, 1.0), AlchemicalState(0.4, 1.0), AlchemicalState(0.0, 1.0)]
    u_tri = evaluate_alchemical_u_kn(
        tri_pos[None, :, :],
        tri_mat,
        base_force_terms=[tri_nb],
        alchemical_atoms=[0, 1],
        states=tri_states,
        kbt=_KBT_300K,
        annihilate_electrostatics=True,
        ewald_reciprocal_tolerance=1e-10,
    )

    # Naive full-system Cartesian Ewald energy U_ewald(lam_e) in FP64.
    vol = float(np.linalg.det(tri_mat))
    b_mat = (2.0 * math.pi) * np.linalg.inv(tri_mat).T
    k_cut = 2.0 * tri_alpha * math.sqrt(-math.log(1e-10))
    m_hi = [
        int(math.floor(k_cut * float(np.linalg.norm(tri_mat[d])) / (2.0 * math.pi)))
        for d in range(3)
    ]
    k_list = []
    for h in range(-m_hi[0], m_hi[0] + 1):
        for k in range(-m_hi[1], m_hi[1] + 1):
            for l_idx in range(-m_hi[2], m_hi[2] + 1):
                if h == 0 and k == 0 and l_idx == 0:
                    continue
                kv = h * b_mat[0] + k * b_mat[1] + l_idx * b_mat[2]
                if float(np.dot(kv, kv)) <= k_cut * k_cut:
                    k_list.append(kv)
    k_arr = np.asarray(k_list, dtype=np.float64)
    k2_arr = np.sum(k_arr * k_arr, axis=1)
    k_wt = (
        0.5
        * COULOMB_CONSTANT_KJ_MOL_ANGSTROM
        * (4.0 * math.pi / vol)
        * np.exp(-k2_arr / (4.0 * tri_alpha * tri_alpha))
        / k2_arr
    )
    phase = np.exp(1j * (k_arr @ tri_pos.T))

    def _naive_ewald_total(lam_e: float) -> float:
        q = tri_q_f32.copy()
        q[:2] *= lam_e
        s_k = phase @ q
        u_rec = float(np.sum(k_wt * (s_k.real**2 + s_k.imag**2)))
        u_self = (
            -COULOMB_CONSTANT_KJ_MOL_ANGSTROM
            * (tri_alpha / math.sqrt(math.pi))
            * float(np.sum(q * q))
        )
        q_net = float(np.sum(q))
        u_bg = (
            -COULOMB_CONSTANT_KJ_MOL_ANGSTROM
            * math.pi
            * q_net
            * q_net
            / (2.0 * tri_alpha * tri_alpha * vol)
        )
        u_dir = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                r = float(np.linalg.norm(_minimum_image_fp64(tri_pos[i] - tri_pos[j], tri_mat)))
                if (i, j) == (0, 1):
                    u_dir -= (
                        COULOMB_CONSTANT_KJ_MOL_ANGSTROM
                        * q[i]
                        * q[j]
                        * float(sp_erf(tri_alpha * r))
                        / r
                    )
                elif r < tri_cut:
                    u_dir += (
                        COULOMB_CONSTANT_KJ_MOL_ANGSTROM
                        * q[i]
                        * q[j]
                        * float(sp_erfc(tri_alpha * r))
                        / r
                    )
        return u_rec + u_self + u_bg + u_dir

    e_naive = np.array([_naive_ewald_total(s.lambda_electrostatics) for s in tri_states])
    np.testing.assert_allclose(
        u_tri[:, 0] - u_tri[0, 0],
        (e_naive - e_naive[0]) / _KBT_300K,
        atol=1e-11,
    )

    # Check finite overlap at r = 0.0 when lambda_electrostatics == 0.0 and soft-core LJ > 0.
    overlap_frames = frames[:1].copy()
    overlap_frames[0, 11] = overlap_frames[0, 0]
    u_ov = evaluate_alchemical_u_kn(
        overlap_frames,
        fx["cell"],
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=[AlchemicalState(0.0, 0.5), AlchemicalState(0.0, 0.0)],
        kbt=_KBT_300K,
    )
    assert np.all(np.isfinite(u_ov))


def _evaluate_openmm_alchemical_frame_reference(
    fx: dict[str, object],
    positions_ang: np.ndarray,
    *,
    lam_elec: float,
    lam_lj: float,
    softcore_alpha: float,
    annihilate: bool,
) -> float:
    """Evaluate exact OpenMM Reference FP64 energy for one solvated frame."""

    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    positions_nm = np.asarray(positions_ang, dtype=np.float64) * 0.1
    sigma_nm = fx["sigma_np"].astype(np.float64) * 0.1
    eps_kj = fx["eps_np"].astype(np.float64)
    charges = fx["charges_np"].astype(np.float64)
    n_atoms = len(charges)
    lig_set = set(fx["alchemical_atoms"])
    env_set = set(range(n_atoms)) - lig_set
    cutoff_nm = float(fx["cutoff"]) * 0.1
    pme_cfg: PMEConfig = fx["pme_config"]
    cell_mat_nm = np.asarray(fx["cell"].matrix, dtype=np.float64) * 0.1

    exclusions = {(min(i, j), max(i, j)) for i, j in fx["exclusions"]}
    lig_14 = {(min(i, j), max(i, j)) for i, j in fx["lig_14"]}
    lj_14_scale = float(fx["lj_14_scale"])
    coul_14_scale = float(fx["coul_14_scale"])

    system = mm.System()
    for mass in fx["masses_np"]:
        system.addParticle(float(mass) * unit.dalton)
    box_vecs = (
        mm.Vec3(float(cell_mat_nm[0, 0]), float(cell_mat_nm[0, 1]), float(cell_mat_nm[0, 2])),
        mm.Vec3(float(cell_mat_nm[1, 0]), float(cell_mat_nm[1, 1]), float(cell_mat_nm[1, 2])),
        mm.Vec3(float(cell_mat_nm[2, 0]), float(cell_mat_nm[2, 1]), float(cell_mat_nm[2, 2])),
    )
    system.setDefaultPeriodicBoxVectors(*box_vecs)

    nb_base = mm.NonbondedForce()
    nb_base.setNonbondedMethod(mm.NonbondedForce.PME)
    nb_base.setCutoffDistance(cutoff_nm)
    nb_base.setPMEParameters(float(pme_cfg.alpha) * 10.0, *pme_cfg.mesh_shape)
    nb_base.setUseDispersionCorrection(True)
    for idx in range(n_atoms):
        if idx in lig_set:
            nb_base.addParticle(lam_elec * float(charges[idx]), float(sigma_nm[idx]), 0.0)
        else:
            nb_base.addParticle(float(charges[idx]), float(sigma_nm[idx]), float(eps_kj[idx]))
    for i, j in sorted(exclusions):
        nb_base.addException(i, j, 0.0, 0.1, 0.0)
    for i, j in sorted(lig_14):
        q14 = coul_14_scale * float(charges[i]) * float(charges[j])
        if annihilate:
            q14 *= lam_elec * lam_elec
        nb_base.addException(i, j, q14, 0.1, 0.0)
    if not annihilate:
        lig_sorted = sorted(lig_set)
        for p_idx, i in enumerate(lig_sorted):
            for j in lig_sorted[p_idx + 1 :]:
                if (i, j) in exclusions or (i, j) in lig_14:
                    continue
                nb_base.addException(i, j, float(charges[i]) * float(charges[j]), 0.1, 0.0)
    system.addForce(nb_base)

    beutler_le_expr = (
        "4*lam*sqrt(eps1*eps2)*("
        "1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)^2"
        " - 1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)"
        ")"
    )
    beutler_ann_expr = "max(isL1,isL2)*" + beutler_le_expr
    beutler_bond_expr = (
        "4*lam*eps*("
        "1/((r/sig)^6 + alpha*(1-lam)^2)^2"
        " - 1/((r/sig)^6 + alpha*(1-lam)^2)"
        ")"
    )

    if not annihilate:
        nb_ll = mm.NonbondedForce()
        nb_ll.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nb_ll.setCutoffDistance(cutoff_nm)
        nb_ll.setUseDispersionCorrection(True)
        for idx in range(n_atoms):
            eps_val = float(eps_kj[idx]) if idx in lig_set else 0.0
            nb_ll.addParticle(0.0, float(sigma_nm[idx]), eps_val)
        for i, j in sorted(exclusions):
            nb_ll.addException(i, j, 0.0, 0.1, 0.0)
        for i, j in sorted(lig_14):
            s14 = 0.5 * (float(sigma_nm[i]) + float(sigma_nm[j]))
            e14 = lj_14_scale * float(np.sqrt(float(eps_kj[i]) * float(eps_kj[j])))
            nb_ll.addException(i, j, 0.0, s14, e14)
        system.addForce(nb_ll)

        cnb_le = mm.CustomNonbondedForce(beutler_le_expr)
        cnb_le.addGlobalParameter("lam", lam_lj)
        cnb_le.addGlobalParameter("alpha", softcore_alpha)
        cnb_le.addPerParticleParameter("sig")
        cnb_le.addPerParticleParameter("eps")
        cnb_le.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        cnb_le.setCutoffDistance(cutoff_nm)
        cnb_le.setUseLongRangeCorrection(True)
        for idx in range(n_atoms):
            cnb_le.addParticle([float(sigma_nm[idx]), float(eps_kj[idx])])
        for i, j in sorted(exclusions | lig_14):
            cnb_le.addExclusion(i, j)
        cnb_le.addInteractionGroup(lig_set, env_set)
        system.addForce(cnb_le)
    else:
        cnb_all = mm.CustomNonbondedForce(beutler_ann_expr)
        cnb_all.addGlobalParameter("lam", lam_lj)
        cnb_all.addGlobalParameter("alpha", softcore_alpha)
        cnb_all.addPerParticleParameter("sig")
        cnb_all.addPerParticleParameter("eps")
        cnb_all.addPerParticleParameter("isL")
        cnb_all.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        cnb_all.setCutoffDistance(cutoff_nm)
        cnb_all.setUseLongRangeCorrection(True)
        for idx in range(n_atoms):
            cnb_all.addParticle(
                [float(sigma_nm[idx]), float(eps_kj[idx]), 1.0 if idx in lig_set else 0.0]
            )
        for i, j in sorted(exclusions | lig_14):
            cnb_all.addExclusion(i, j)
        system.addForce(cnb_all)

        bond_14 = mm.CustomBondForce(beutler_bond_expr)
        bond_14.addGlobalParameter("lam", lam_lj)
        bond_14.addGlobalParameter("alpha", softcore_alpha)
        bond_14.addPerBondParameter("sig")
        bond_14.addPerBondParameter("eps")
        for i, j in sorted(lig_14):
            s14 = 0.5 * (float(sigma_nm[i]) + float(sigma_nm[j]))
            e14 = lj_14_scale * float(np.sqrt(float(eps_kj[i]) * float(eps_kj[j])))
            bond_14.addBond(i, j, [s14, e14])
        system.addForce(bond_14)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001 * unit.picosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPeriodicBoxVectors(*box_vecs)
    context.setPositions(positions_nm * unit.nanometer)
    state = context.getState(getEnergy=True)
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))


@pytest.mark.reference
@pytest.mark.parametrize("flat_bottom_radius", [0.0, 0.25])
def test_openmm_reference_parity_com_restraint(flat_bottom_radius: float):
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    positions = np.array(
        [
            [2.2, 2.0, 2.0],
            [1.5, 2.4, 2.2],
            [2.6, 1.5, 2.5],
            [5.2, 3.1, 4.4],
            [5.8, 2.4, 4.1],
            [4.9, 3.5, 4.9],
        ],
        dtype=np.float64,
    )
    masses = np.array([12.011, 1.008, 15.999, 14.007, 12.011, 1.008], dtype=np.float64)
    cell = Cell.cubic(15.0)
    r0 = 2.8
    k_val = 45.0
    lam = 0.8

    restraint = COMRestraintPotential(
        receptor_atoms=[0, 1, 2],
        ligand_atoms=[3, 4, 5],
        masses=masses,
        r0=r0,
        spring_constant=k_val,
        flat_bottom_radius=flat_bottom_radius,
        lambda_restraints=lam,
    )
    e_mlx, f_mlx = restraint.energy_forces(mx.array(positions.astype(np.float32)), cell=cell)
    mx.eval(e_mlx, f_mlx)

    system = mm.System()
    for m in masses:
        system.addParticle(float(m) * unit.dalton)
    box_nm = 1.5
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(box_nm, 0.0, 0.0),
        mm.Vec3(0.0, box_nm, 0.0),
        mm.Vec3(0.0, 0.0, box_nm),
    )
    force = mm.CustomCentroidBondForce(
        2,
        "0.5*lam*k*max(0, abs(distance(g1, g2) - r0) - rfb)^2",
    )
    force.setUsesPeriodicBoundaryConditions(True)
    force.addGlobalParameter("lam", lam)
    force.addGlobalParameter("k", k_val * 100.0)
    force.addGlobalParameter("r0", r0 * 0.1)
    force.addGlobalParameter("rfb", flat_bottom_radius * 0.1)
    g1 = force.addGroup([0, 1, 2])
    g2 = force.addGroup([3, 4, 5])
    force.addBond([g1, g2], [])
    system.addForce(force)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001 * unit.picosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions((positions * 0.1) * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    f_omm = (
        np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            dtype=np.float64,
        )
        * 0.1
    )

    assert abs(float(e_mlx) - e_omm) <= 1.0e-4
    assert float(np.max(np.abs(np.asarray(f_mlx, dtype=np.float64) - f_omm))) <= 1.0e-3


@pytest.mark.reference
def test_openmm_reference_parity_boresch_restraint():
    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    positions = _make_boresch_geometry() + np.array([4.0, 4.0, 4.0])
    masses = np.array([12.0, 14.0, 16.0, 12.0, 14.0, 16.0, 12.0, 12.0], dtype=np.float64)
    cell = Cell.cubic(16.0)

    phi_a_now = _dihedral_iupac_fp64(positions[0], positions[1], positions[2], positions[3], None)
    phi_a0 = float(wrap_periodic_angle(phi_a_now + 2.6))
    phi_b0 = -0.55
    phi_c0 = 1.25
    lam = 0.75

    restraint = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=3.1,
        theta_a0=1.25,
        theta_b0=1.75,
        phi_a0=phi_a0,
        phi_b0=phi_b0,
        phi_c0=phi_c0,
        k_r=40.0,
        k_theta_a=25.0,
        k_theta_b=20.0,
        k_phi_a=18.0,
        k_phi_b=15.0,
        k_phi_c=12.0,
        lambda_restraints=lam,
    )
    e_mlx, f_mlx = restraint.energy_forces(mx.array(positions.astype(np.float32)), cell=cell)
    mx.eval(e_mlx, f_mlx)

    system = mm.System()
    for m in masses:
        system.addParticle(float(m) * unit.dalton)
    box_nm = 1.6
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(box_nm, 0.0, 0.0),
        mm.Vec3(0.0, box_nm, 0.0),
        mm.Vec3(0.0, 0.0, box_nm),
    )

    bond_f = mm.CustomBondForce("0.5*lam*k*(r - r0)^2")
    bond_f.setUsesPeriodicBoundaryConditions(True)
    bond_f.addGlobalParameter("lam", lam)
    bond_f.addPerBondParameter("k")
    bond_f.addPerBondParameter("r0")
    bond_f.addBond(2, 3, [40.0 * 100.0, 3.1 * 0.1])
    system.addForce(bond_f)

    angle_f = mm.CustomAngleForce("0.5*lam*k*(theta - theta0)^2")
    angle_f.setUsesPeriodicBoundaryConditions(True)
    angle_f.addGlobalParameter("lam", lam)
    angle_f.addPerAngleParameter("k")
    angle_f.addPerAngleParameter("theta0")
    angle_f.addAngle(1, 2, 3, [25.0, 1.25])
    angle_f.addAngle(2, 3, 4, [20.0, 1.75])
    system.addForce(angle_f)

    torsion_f = mm.CustomTorsionForce(
        "0.5*lam*k*min(abs(theta - theta0), 2*3.141592653589793 - abs(theta - theta0))^2"
    )
    torsion_f.setUsesPeriodicBoundaryConditions(True)
    torsion_f.addGlobalParameter("lam", lam)
    torsion_f.addPerTorsionParameter("k")
    torsion_f.addPerTorsionParameter("theta0")
    torsion_f.addTorsion(0, 1, 2, 3, [18.0, phi_a0])
    torsion_f.addTorsion(1, 2, 3, 4, [15.0, phi_b0])
    torsion_f.addTorsion(2, 3, 4, 5, [12.0, phi_c0])
    system.addForce(torsion_f)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001 * unit.picosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions((positions * 0.1) * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    e_omm = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    f_omm = (
        np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            dtype=np.float64,
        )
        * 0.1
    )

    assert abs(float(e_mlx) - e_omm) <= 1.0e-4
    assert float(np.max(np.abs(np.asarray(f_mlx, dtype=np.float64) - f_omm))) <= 1.0e-3


@pytest.mark.reference
@pytest.mark.parametrize(
    ("charged_ligand", "annihilate", "restraint_kind"),
    [
        (False, False, "none"),
        (False, True, "none"),
        (True, False, "com"),
        (True, True, "com"),
        (False, False, "boresch"),
    ],
)
def test_openmm_reference_parity_evaluate_alchemical_u_kn_ten_frames(
    charged_ligand: bool,
    annihilate: bool,
    restraint_kind: str,
):
    fx = _make_solvated_abfe_fixture(
        charged_ligand=charged_ligand,
        use_dispersion_correction=True,
        n_waters=6,
        n_frames=10,
    )
    states = [
        AlchemicalState(1.0, 1.0, 0.0),
        AlchemicalState(0.5, 1.0, 0.5),
        AlchemicalState(0.0, 1.0, 1.0),
        AlchemicalState(0.0, 0.5, 1.0),
        AlchemicalState(0.0, 0.0, 1.0),
    ]
    restraint: COMRestraintPotential | BoreschRestraintPotential | None
    if restraint_kind == "com":
        restraint = COMRestraintPotential(
            receptor_atoms=fx["receptor_atoms"],
            ligand_atoms=fx["alchemical_atoms"],
            masses=fx["masses_np"],
            r0=4.2,
            spring_constant=20.0,
            flat_bottom_radius=0.15,
        )
    elif restraint_kind == "boresch":
        r0_idx, r1_idx, r2_idx = fx["receptor_atoms"]
        restraint = BoreschRestraintPotential(
            anchor_atoms=(r0_idx, r1_idx, r2_idx, 0, 1, 2),
            r0=4.0,
            theta_a0=1.4,
            theta_b0=1.5,
            phi_a0=0.5,
            phi_b0=-0.8,
            phi_c0=1.1,
            k_r=25.0,
            k_theta_a=15.0,
            k_theta_b=15.0,
            k_phi_a=10.0,
            k_phi_b=10.0,
            k_phi_c=10.0,
        )
    else:
        restraint = None

    u_kn = evaluate_alchemical_u_kn(
        fx["frames"],
        fx["cell"],
        base_force_terms=[fx["bond_term"], fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        restraint=restraint,
        kbt=_KBT_300K,
        softcore_alpha=0.5,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )

    # Evaluate FP64 OpenMM Reference energy differences (U_k - U_0) / kbt for 10 frames.
    u_rest_unscaled = (
        np.zeros(10, dtype=np.float64)
        if restraint is None
        else restraint.unscaled_energy_fp64(fx["frames"], cells=fx["cell"])
    )
    omm_u_kn = np.empty_like(u_kn)
    for k_idx, st in enumerate(states):
        for f_idx in range(10):
            e_nb = _evaluate_openmm_alchemical_frame_reference(
                fx,
                fx["frames"][f_idx],
                lam_elec=st.lambda_electrostatics,
                lam_lj=st.lambda_lj,
                softcore_alpha=0.5,
                annihilate=annihilate,
            )
            e_tot = e_nb + st.lambda_restraints * float(u_rest_unscaled[f_idx])
            omm_u_kn[k_idx, f_idx] = e_tot / _KBT_300K

    mlx_diff = u_kn - u_kn[0:1, :]
    omm_diff = omm_u_kn - omm_u_kn[0:1, :]
    max_abs_err = float(np.max(np.abs(mlx_diff - omm_diff)))
    assert max_abs_err <= 1.0e-3


def test_assemble_abfe_cycle_ideal_dummy_ligand_closure():
    """Non-interacting dummy ligand in V_box = V0 closes Delta G_bind == 0."""

    rng = np.random.default_rng(202607)
    box_l = _V0_ANGSTROM3 ** (1.0 / 3.0)
    k_rest = 8.0
    com_rest = COMRestraintPotential(
        receptor_atoms=[0],
        ligand_atoms=[1],
        masses=[100.0, 100.0],
        r0=0.0,
        spring_constant=k_rest,
    )
    dg_rest_off = com_rest.standard_state_correction(_KBT_300K, _V0_ANGSTROM3)

    # Complex leg: turn restraint on from lambda=0 (uniform in box V0) to lambda=1.
    lambdas = np.array([0.0, 0.02, 0.08, 0.25, 0.55, 1.0], dtype=np.float64)
    n_per_win = 1500
    n_k_c = np.full(lambdas.shape[0], n_per_win, dtype=np.int64)
    samples_r2: list[np.ndarray] = []
    for lam in lambdas:
        if lam == 0.0:
            pts = rng.uniform(-0.5 * box_l, 0.5 * box_l, size=(n_per_win, 3))
            samples_r2.append(np.sum(pts * pts, axis=-1))
        else:
            sigma = math.sqrt(_KBT_300K / (lam * k_rest))
            pts = np.empty((n_per_win, 3), dtype=np.float64)
            filled = 0
            while filled < n_per_win:
                draw = rng.normal(0.0, sigma, size=(n_per_win * 2, 3))
                inside = np.all(np.abs(draw) <= 0.5 * box_l, axis=-1)
                accepted = draw[inside]
                take = min(n_per_win - filled, accepted.shape[0])
                pts[filled : filled + take] = accepted[:take]
                filled += take
            samples_r2.append(np.sum(pts * pts, axis=-1))
    all_r2 = np.concatenate(samples_r2)
    complex_u_kn = (0.5 * k_rest / _KBT_300K) * lambdas[:, None] * all_r2[None, :]

    # Solvent leg: non-interacting dummy ligand has zero energy at all states.
    solvent_u_kn = np.zeros((2, 400), dtype=np.float64)
    solvent_n_k = np.array([200, 200], dtype=np.int64)

    result = assemble_abfe_cycle(
        complex_u_kn,
        n_k_c,
        solvent_u_kn,
        solvent_n_k,
        restraint_correction_kj_mol=dg_rest_off,
        kbt=_KBT_300K,
    )
    assert isinstance(result, ABFECycleResult)
    assert abs(result.delta_g_bind) <= 2.0 * result.uncertainty
    assert abs(result.delta_g_bind) <= 0.15
    assert result.delta_g_restraint_off == pytest.approx(dg_rest_off, abs=1e-12)
    assert result.complex_stage_delta_g.flags.writeable is False
    assert result.complex_stage_se.flags.writeable is False
    assert result.solvent_stage_delta_g.flags.writeable is False
    assert result.solvent_stage_se.flags.writeable is False
    assert float(np.sum(result.complex_stage_delta_g)) == pytest.approx(
        result.delta_g_complex, abs=1e-12
    )
    assert result.complex_min_adjacent_overlap > 0.05
    assert result.solvent_min_adjacent_overlap == pytest.approx(0.5, abs=1e-12)


def test_assemble_abfe_cycle_analytic_harmonic_pocket_independent_of_k_r():
    """Harmonic pocket binding free energy is exact and independent of restraint k_r."""

    u0 = -28.0
    k_pocket = 35.0
    z_pocket = (2.0 * math.pi * _KBT_300K / k_pocket) ** 1.5
    dg_bind_exact = u0 - _KBT_300K * math.log(z_pocket / _V0_ANGSTROM3)

    # Complex path interpolates smoothly from coupled pocket (lam_p=1, lam_r=0)
    # to decoupled restrained state (lam_p=0, lam_r=1).
    schedule = [
        (1.0, 0.0),
        (1.0, 0.5),
        (1.0, 1.0),
        (0.5, 1.0),
        (0.0, 1.0),
    ]
    n_per_win = 1500
    n_k_c = np.full(len(schedule), n_per_win, dtype=np.int64)
    solvent_u_kn = np.zeros((2, 200), dtype=np.float64)
    solvent_n_k = np.array([100, 100], dtype=np.int64)

    for seed, k_rest in ((101, 12.0), (202, 85.0)):
        rng = np.random.default_rng(seed)
        com_rest = COMRestraintPotential(
            receptor_atoms=[0],
            ligand_atoms=[1],
            masses=[100.0, 100.0],
            r0=0.0,
            spring_constant=k_rest,
        )
        dg_rest_off = com_rest.standard_state_correction(_KBT_300K, _V0_ANGSTROM3)

        r2_blocks = []
        for lam_p, lam_r in schedule:
            k_eff = lam_p * k_pocket + lam_r * k_rest
            sigma = math.sqrt(_KBT_300K / k_eff)
            pts = rng.normal(0.0, sigma, size=(n_per_win, 3))
            r2_blocks.append(np.sum(pts * pts, axis=-1))
        all_r2 = np.concatenate(r2_blocks)

        u_kn_c = np.empty((len(schedule), all_r2.shape[0]), dtype=np.float64)
        for idx, (lam_p, lam_r) in enumerate(schedule):
            u_kn_c[idx] = (
                lam_p * u0 + 0.5 * (lam_p * k_pocket + lam_r * k_rest) * all_r2
            ) / _KBT_300K

        res = assemble_abfe_cycle(
            u_kn_c,
            n_k_c,
            solvent_u_kn,
            solvent_n_k,
            restraint_correction_kj_mol=dg_rest_off,
            kbt=_KBT_300K,
        )
        assert abs(res.delta_g_bind - dg_bind_exact) <= 2.5 * res.uncertainty
        assert abs(res.delta_g_bind - dg_bind_exact) <= 0.15

        # Verify statistical inefficiency g_k scaling and additive symmetry correction.
        sym_shift = -_KBT_300K * math.log(2.0)
        res_g4 = assemble_abfe_cycle(
            u_kn_c,
            n_k_c,
            solvent_u_kn,
            solvent_n_k,
            restraint_correction_kj_mol=dg_rest_off,
            kbt=_KBT_300K,
            complex_g_k=4.0,
            solvent_g_k=4.0,
            symmetry_correction_kj_mol=sym_shift,
        )
        assert res_g4.delta_g_bind == pytest.approx(res.delta_g_bind + sym_shift, abs=1e-12)
        assert res_g4.uncertainty == pytest.approx(2.0 * res.uncertainty, rel=1e-10)
        assert res_g4.se_complex == pytest.approx(2.0 * res.se_complex, rel=1e-10)


def test_three_frame_cells_3x3_rejected_as_ambiguous():
    """Raw (3, 3) cells arrays raise ValueError when n_frames == 3."""

    fx = _make_solvated_abfe_fixture(n_waters=2, n_frames=3)
    frames3 = fx["frames"]
    states = [AlchemicalState(1.0, 1.0, 0.0), AlchemicalState(0.0, 0.0, 1.0)]

    com_rest = COMRestraintPotential(
        receptor_atoms=fx["receptor_atoms"],
        ligand_atoms=fx["alchemical_atoms"],
        masses=fx["masses_np"],
        r0=4.2,
        spring_constant=15.0,
    )
    r0_idx, r1_idx, r2_idx = fx["receptor_atoms"]
    boresch_rest = BoreschRestraintPotential(
        anchor_atoms=(r0_idx, r1_idx, r2_idx, 0, 1, 2),
        r0=4.0,
        theta_a0=1.4,
        theta_b0=1.5,
        phi_a0=0.5,
        phi_b0=-0.8,
        phi_c0=1.1,
        k_r=25.0,
        k_theta_a=15.0,
        k_theta_b=15.0,
        k_phi_a=10.0,
        k_phi_b=10.0,
        k_phi_c=10.0,
    )

    aniso_npt = np.array(
        [[20.0, 20.0, 21.0], [21.0, 20.0, 20.0], [20.0, 21.0, 20.0]],
        dtype=np.float64,
    )
    singular_ones = np.ones((3, 3), dtype=np.float64)
    cubic_mat = np.diag([20.0, 20.0, 20.0])

    pattern = r"ambiguous cells array of shape \(3, 3\) for n_frames=3"
    for bad_cells in (aniso_npt, singular_ones, cubic_mat):
        with pytest.raises(ValueError, match=pattern):
            com_rest.unscaled_energy_fp64(frames3, cells=bad_cells)
        with pytest.raises(ValueError, match=pattern):
            boresch_rest.unscaled_energy_fp64(frames3, cells=bad_cells)
        with pytest.raises(ValueError, match=pattern):
            evaluate_alchemical_u_kn(
                frames3,
                bad_cells,
                base_force_terms=[fx["nonbonded"]],
                alchemical_atoms=fx["alchemical_atoms"],
                states=states,
                kbt=_KBT_300K,
            )

    # Disambiguated forms (Cell, Sequence[Cell], explicit (3, 3, 3)) succeed cleanly.
    npt_mats = np.stack([np.diag(row) for row in aniso_npt], axis=0)
    npt_cells = [Cell.orthorhombic(row) for row in aniso_npt]
    single_cell = fx["cell"]
    broadcast_mats = np.broadcast_to(np.asarray(single_cell.matrix, dtype=np.float64), (3, 3, 3))

    for rest in (com_rest, boresch_rest):
        np.testing.assert_allclose(
            rest.unscaled_energy_fp64(frames3, cells=npt_cells),
            rest.unscaled_energy_fp64(frames3, cells=npt_mats),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rest.unscaled_energy_fp64(frames3, cells=single_cell),
            rest.unscaled_energy_fp64(frames3, cells=broadcast_mats),
            atol=1e-12,
        )

        u_cell = evaluate_alchemical_u_kn(
            frames3,
            single_cell,
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            restraint=rest,
            kbt=_KBT_300K,
        )
        u_arr = evaluate_alchemical_u_kn(
            frames3,
            broadcast_mats,
            base_force_terms=[fx["nonbonded"]],
            alchemical_atoms=fx["alchemical_atoms"],
            states=states,
            restraint=rest,
            kbt=_KBT_300K,
        )
        np.testing.assert_allclose(u_cell, u_arr, atol=1e-12)

    u_npt_seq = evaluate_alchemical_u_kn(
        frames3,
        npt_cells,
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        restraint=com_rest,
        kbt=_KBT_300K,
    )
    u_npt_arr = evaluate_alchemical_u_kn(
        frames3,
        npt_mats,
        base_force_terms=[fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        restraint=com_rest,
        kbt=_KBT_300K,
    )
    np.testing.assert_allclose(u_npt_seq, u_npt_arr, atol=1e-12)

    # When n_frames != 3, a valid (3, 3) matrix broadcasts and singular matrices fail cleanly.
    frames2 = frames3[:2]
    np.testing.assert_allclose(
        com_rest.unscaled_energy_fp64(frames2, cells=cubic_mat),
        com_rest.unscaled_energy_fp64(frames2, cells=single_cell),
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="strictly positive determinant"):
        com_rest.unscaled_energy_fp64(frames2, cells=singular_ones)


def test_quadrature_extreme_stiffness_zero_integration_warning():
    """Offset-coordinate quadrature emits zero IntegrationWarning at k = 1e8."""

    k_extreme = 1.0e8
    sigma = math.sqrt(_KBT_300K / k_extreme)
    masses = np.array([12.0, 12.0], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)

        # COM r0 = 0, flat_bottom = 0.
        com_origin = COMRestraintPotential(
            receptor_atoms=[0],
            ligand_atoms=[1],
            masses=masses,
            r0=0.0,
            spring_constant=k_extreme,
            flat_bottom_radius=0.0,
        )
        z_origin = (2.0 * math.pi * _KBT_300K / k_extreme) ** 1.5
        dg_origin_exact = -_KBT_300K * math.log(_V0_ANGSTROM3 / z_origin)
        assert com_origin.standard_state_correction(_KBT_300K, _V0_ANGSTROM3) == pytest.approx(
            dg_origin_exact, abs=1e-10
        )

        # COM r0 = 5.0, flat_bottom = 0.0.
        r0 = 5.0
        com_shell = COMRestraintPotential(
            receptor_atoms=[0],
            ligand_atoms=[1],
            masses=masses,
            r0=r0,
            spring_constant=k_extreme,
            flat_bottom_radius=0.0,
        )
        z_shell = 4.0 * math.pi * (r0 * r0 + sigma * sigma) * math.sqrt(2.0 * math.pi) * sigma
        dg_shell_exact = -_KBT_300K * math.log(_V0_ANGSTROM3 / z_shell)
        assert com_shell.standard_state_correction(_KBT_300K, _V0_ANGSTROM3) == pytest.approx(
            dg_shell_exact, abs=1e-10
        )

        # COM r0 = 5.0, flat_bottom = 1.0.
        r_lo, r_hi = 4.0, 6.0
        com_fb = COMRestraintPotential(
            receptor_atoms=[0],
            ligand_atoms=[1],
            masses=masses,
            r0=r0,
            spring_constant=k_extreme,
            flat_bottom_radius=1.0,
        )
        half_sqrt_2pi = 0.5 * math.sqrt(2.0 * math.pi)
        z_low = 4.0 * math.pi * (
            half_sqrt_2pi * sigma * (r_lo * r_lo + sigma * sigma) - 2.0 * r_lo * sigma * sigma
        )
        z_flat = (4.0 / 3.0) * math.pi * (r_hi**3 - r_lo**3)
        z_high = 4.0 * math.pi * (
            half_sqrt_2pi * sigma * (r_hi * r_hi + sigma * sigma) + 2.0 * r_hi * sigma * sigma
        )
        dg_fb_exact = -_KBT_300K * math.log(_V0_ANGSTROM3 / (z_low + z_flat + z_high))
        assert com_fb.standard_state_correction(_KBT_300K, _V0_ANGSTROM3) == pytest.approx(
            dg_fb_exact, abs=1e-10
        )

        # Boresch at k = 1e8 matches Eq. (32) to < 1e-6 kJ/mol with zero warnings.
        boresch = BoreschRestraintPotential(
            anchor_atoms=(0, 1, 2, 3, 4, 5),
            r0=5.0,
            theta_a0=1.45,
            theta_b0=1.70,
            phi_a0=0.8,
            phi_b0=-1.1,
            phi_c0=2.0,
            k_r=k_extreme,
            k_theta_a=k_extreme,
            k_theta_b=k_extreme,
            k_phi_a=k_extreme,
            k_phi_b=k_extreme,
            k_phi_c=k_extreme,
        )
        dg_quad = boresch.standard_state_correction(_KBT_300K, _V0_ANGSTROM3, analytical=False)
        dg_asym = boresch.standard_state_correction(_KBT_300K, _V0_ANGSTROM3, analytical=True)
        assert abs(dg_quad - dg_asym) < 1.0e-6


def _box_with_added_rows(multiple: int) -> np.ndarray:
    """Return a cubic cell whose second row also holds whole multiples of the first."""

    return np.array([[8.0, 0.0, 0.0], [8.0 * multiple, 8.0, 0.0], [0.0, 0.0, 8.0]])


def _pair_frames(cell: np.ndarray) -> tuple[np.ndarray, float]:
    """Return one pair and a periodic translation of it, and its squared distance."""

    pair = np.array([[0.0, 0.0, 0.0], [0.25, 3.25, 0.0]])
    return np.stack([pair, pair + np.array([[1, -2, 0], [0, 3, 1]]) @ cell]), 10.625


@pytest.mark.parametrize("multiple", [0, 4, -4])
def test_reduced_restraint_energy_does_not_depend_on_the_cell_vectors(multiple):
    cell = _box_with_added_rows(multiple)
    frames, r2 = _pair_frames(cell)
    restraint = COMRestraintPotential([0], [1], masses=[1.0, 1.0], spring_constant=2.0)
    np.testing.assert_allclose(restraint.unscaled_energy_fp64(frames, cells=cell), r2, rtol=1e-13)
    energy, _ = restraint.energy_forces(mx.array(frames[1]), Cell(cell))
    assert float(energy) == pytest.approx(r2, rel=1e-5)

    ideal = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[0.0, 0.0],
        charges=[0.0, 0.0],
        cutoff=0.9,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(16, 16, 16), alpha=0.4, real_cutoff=0.9),
    )
    u_kn = evaluate_alchemical_u_kn(
        frames,
        cell,
        base_force_terms=[ideal],
        alchemical_atoms=[0],
        states=[AlchemicalState(0.0, 0.0, 0.0), AlchemicalState(0.0, 0.0, 1.0)],
        restraint=restraint,
        kbt=2.5,
    )
    np.testing.assert_array_equal(u_kn[0], 0.0)
    np.testing.assert_allclose(u_kn[1] - u_kn[0], 4.25, rtol=1e-13)


@pytest.mark.parametrize("multiple", [0, 4, -4])
def test_angular_restraint_energy_does_not_depend_on_the_cell_vectors(multiple, monkeypatch):
    # No component of a step along this chain reaches half of the edge.
    whole = np.array(
        [
            [1.0, 0.5, 0.2],
            [0.6, 3.7, 0.9],
            [0.9, 6.6, 0.1],
            [1.2, 9.8, 0.4],
            [2.9, 12.7, 1.1],
            [2.2, 16.0, 2.4],
        ]
    )
    cell = _box_with_added_rows(multiple)
    translations = [[0, 0, 0], [1, 2, 0], [0, -3, 1], [2, 0, 0], [0, 1, 0], [0, 0, 2]]
    restraint = BoreschRestraintPotential(
        (0, 1, 2, 3, 4, 5),
        r0=3.0,
        theta_a0=1.4,
        theta_b0=1.7,
        phi_a0=0.4,
        phi_b0=-0.8,
        phi_c0=1.9,
        k_r=2.0,
        k_theta_a=3.0,
        k_theta_b=5.0,
        k_phi_a=7.0,
        k_phi_b=11.0,
        k_phi_c=13.0,
    )
    expected = restraint.unscaled_energy_fp64(whole)[0]
    assert expected > 1.0

    preparations = []
    original = nearest_image.compact_index
    monkeypatch.setattr(
        nearest_image, "compact_index", lambda matrix: preparations.append(1) or original(matrix)
    )
    nearest_image._prepare.cache_clear()
    frames = np.stack([whole, whole + np.array(translations) @ cell, whole + 0.3, whole])
    np.testing.assert_allclose(
        restraint.unscaled_energy_fp64(frames, cells=cell), expected, rtol=1e-11
    )
    # A box needs no preparation, and other cells need one for all frames and vectors.
    assert len(preparations) == (multiple != 0)


@pytest.mark.parametrize("multiple", [0, 4, -4])
def test_fixed_pair_energies_do_not_depend_on_the_cell_vectors(multiple, monkeypatch):
    """Pairs with a declared interaction have no cutoff that could hide a wrong image."""

    def refuse(*args, **kwargs):
        raise AssertionError("a pair energy asked for memory")

    monkeypatch.setattr(_admission, "admit", refuse)
    cell = _box_with_added_rows(multiple)
    frames, r2 = _pair_frames(cell)
    pair = np.array([0]), np.array([1])
    charges = _PairCoulombFP64(*pair, np.array([-0.3]))
    spheres = _PairLJFP64(*pair, np.array([1.0 / 9.0]), np.array([0.5]))
    x = (9.0 / r2) ** 3
    for points in frames:
        coulomb = _eval_sparse_coul_fp64(
            points,
            cell,
            charges,
            coulomb_constant=2.0,
            mode="bare",
            frame=0,
            cancelled_pairs=frozenset(),
        )
        assert coulomb == pytest.approx(-0.6 / math.sqrt(r2), rel=1e-13)
        lennard_jones = _eval_sparse_lj_fp64(
            points,
            cell,
            spheres,
            frame=0,
            lambda_lj=1.0,
            softcore_alpha=0.5,
            cutoff=None,
            lj_shift=False,
            switch_distance=None,
        )
        assert lennard_jones == pytest.approx(2.0 * (x * x - x), rel=1e-12)


_CONTACT_ALPHA = 0.35


def _contact_energies(
    distance: float,
    states: list[AlchemicalState],
    *,
    charges: tuple[float, float] = (0.0, 0.0),
    epsilon: float = 0.0,
    ligand: tuple[int, ...] = (0,),
    pair: str = "regular",
    coulomb_one_four_scale: float = 1.0,
    exception: tuple[float, float] | None = None,
    copy: tuple[float, float, float] = (-8.0, 16.0, 0.0),
    **options: object,
) -> np.ndarray:
    """Return reduced energies of a separated pair and of one ``distance`` apart.

    The second frame places atom 1 in the periodic copy of the cubic cell at ``copy``.
    """

    pairs = {"exclusions": [(0, 1)]} if pair == "excluded" else {}
    if pair == "one-four":
        pairs = {"one_four_pairs": [(0, 1)]}
    exceptions = {}
    if exception is not None:
        exceptions = {
            "exception_pairs": [(0, 1)],
            "exception_charge_products": [exception[0]],
            "exception_sigma": [1.0],
            "exception_epsilon": [exception[1]],
        }
    nonbonded = NonbondedPotential(
        sigma=[1.0, 1.0],
        epsilon=[epsilon, epsilon],
        charges=list(charges),
        coulomb_constant=1.0,
        cutoff=3.0,
        lj_shift=False,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(12, 12, 12),
            alpha=_CONTACT_ALPHA,
            real_cutoff=3.0,
            background_policy="uniform_neutralizing_plasma",
        ),
        topology=Topology.from_sequences(n_atoms=2, **pairs),
        coulomb_one_four_scale=coulomb_one_four_scale,
        **exceptions,
    )
    first = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 0.5]])
    second = np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
    second[1] += copy
    return evaluate_alchemical_u_kn(
        np.stack([first, second]),
        Cell.cubic(8.0),
        base_force_terms=[nonbonded],
        alchemical_atoms=list(ligand),
        states=states,
        kbt=1.0,
        **options,
    )


_COUPLED = AlchemicalState(1.0, 1.0)
_DECOUPLED = AlchemicalState(0.0, 0.0)


@pytest.mark.parametrize(
    ("states", "options", "interaction"),
    [
        pytest.param([_COUPLED], {"epsilon": 1.0}, "Lennard-Jones", id="spheres"),
        pytest.param([_COUPLED], {"charges": (1.0, -1.0)}, "Coulomb", id="charges"),
        pytest.param(
            [_DECOUPLED, _COUPLED], {"epsilon": 1.0}, "Lennard-Jones", id="spheres-at-one-end"
        ),
        pytest.param(
            [_DECOUPLED, AlchemicalState(0.2, 0.0)],
            {"charges": (1.0, -1.0)},
            "Coulomb",
            id="charges-at-one-end",
        ),
        pytest.param(
            [AlchemicalState(0.0, 0.5)],
            {"epsilon": 1.0, "softcore_alpha": 0.0},
            "Lennard-Jones",
            id="no-soft-core",
        ),
        pytest.param(
            [_COUPLED],
            {"charges": (1.0, -1.0), "pair": "one-four", "coulomb_one_four_scale": 0.5},
            "Coulomb",
            id="scaled-one-four",
        ),
        pytest.param([_COUPLED], {"exception": (0.3, 0.0)}, "Coulomb", id="exception-charge"),
        pytest.param([_COUPLED], {"exception": (0.0, 0.4)}, "Lennard-Jones", id="exception-sphere"),
        # The exception replaces the 1-4 pair, so a scale of zero cancels nothing.
        pytest.param(
            [_COUPLED],
            {"pair": "one-four", "coulomb_one_four_scale": 0.0, "exception": (0.3, 0.0)},
            "Coulomb",
            id="exception-over-one-four",
        ),
        # Interactions inside a decoupled ligand stay active in every state.
        pytest.param(
            [_DECOUPLED], {"ligand": (0, 1), "epsilon": 1.0}, "Lennard-Jones", id="kept-spheres"
        ),
        pytest.param(
            [_DECOUPLED], {"ligand": (0, 1), "charges": (1.0, 1.0)}, "Coulomb", id="kept-charges"
        ),
        pytest.param(
            [_DECOUPLED],
            {"ligand": (0, 1), "exception": (0.3, 0.0)},
            "Coulomb",
            id="kept-exception",
        ),
        pytest.param(
            [_COUPLED],
            {"ligand": (0, 1), "charges": (1.0, 1.0), "annihilate_electrostatics": True},
            "Coulomb",
            id="annihilated-charges",
        ),
        pytest.param(
            [_COUPLED],
            {"ligand": (0, 1), "epsilon": 1.0, "annihilate_sterics": True},
            "Lennard-Jones",
            id="annihilated-spheres",
        ),
    ],
)
def test_coinciding_atoms_with_an_infinite_energy_are_refused(states, options, interaction):
    with pytest.raises(ValueError, match=f"atoms 0 and 1 coincide in frame 1.*{interaction}"):
        _contact_energies(0.0, states, **options)
    assert np.all(np.isfinite(_contact_energies(0.5, states, **options)))


def _excluded_contact_energy(q_ligand: float, q_environment: float, edge: float = 8.0) -> float:
    """Sum the ligand terms of a periodic excluded pair at zero distance, one wave at a time."""

    alpha, volume = _CONTACT_ALPHA, edge**3
    # Both charges have the same phase, so only their products remain.
    products = q_ligand * q_ligand + 2.0 * q_ligand * q_environment
    waves = 0.0
    for n_x in range(-6, 7):
        for n_y in range(-6, 7):
            for n_z in range(-6, 7):
                k2 = (2.0 * math.pi / edge) ** 2 * (n_x * n_x + n_y * n_y + n_z * n_z)
                if k2 > 0.0:
                    waves += math.exp(-k2 / (4.0 * alpha * alpha)) / k2
    return (
        products * (2.0 * math.pi / volume) * waves
        - products * math.pi / (2.0 * alpha * alpha * volume)
        - q_ligand * q_ligand * alpha / math.sqrt(math.pi)
        - q_ligand * q_environment * 2.0 * alpha / math.sqrt(math.pi)
    )


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"pair": "excluded"}, id="excluded"),
        pytest.param({"pair": "one-four", "coulomb_one_four_scale": 0.0}, id="one-four-of-zero"),
        pytest.param({"exception": (0.0, 0.0)}, id="exception-of-zero"),
    ],
)
def test_pairs_without_a_charge_interaction_have_a_finite_energy_at_contact(options):
    states = [_DECOUPLED, AlchemicalState(0.5, 0.0), AlchemicalState(1.0, 0.0)]
    options = {"charges": (1.0, -1.0), **options, "ewald_reciprocal_tolerance": 1e-15}
    contact = _contact_energies(0.0, states, **options)[:, 1]
    assert contact[2] == pytest.approx(_excluded_contact_energy(1.0, -1.0), abs=1e-11)
    assert contact[1] == pytest.approx(_excluded_contact_energy(0.5, -1.0), abs=1e-11)
    assert contact[0] == 0.0
    # The energy is continuous, so a tiny distance gives the same value.
    np.testing.assert_allclose(
        contact, _contact_energies(1e-6, states, **options)[:, 1], rtol=0.0, atol=1e-9
    )
    # Inside a ligand two opposite charges at one place cancel everywhere.
    for annihilate in (False, True):
        inside = _contact_energies(
            0.0, states, ligand=(0, 1), annihilate_electrostatics=annihilate, **options
        )
        np.testing.assert_allclose(inside[:, 1], 0.0, atol=1e-13)


def test_soft_and_inactive_contacts_keep_their_finite_energy():
    states = [_DECOUPLED, AlchemicalState(0.0, 0.5)]
    # A soft core of 0.5 at half coupling has an offset of 1/8, so x = 8.
    soft = 4.0 * 0.5 * (8.0**2 - 8.0)
    spheres = _contact_energies(0.0, states, epsilon=1.0)
    np.testing.assert_allclose(spheres[:, 1], [0.0, soft], rtol=1e-13)
    exception = _contact_energies(0.0, states, exception=(0.0, 1.0))
    np.testing.assert_allclose(exception[:, 1], [0.0, soft], rtol=1e-13)
    inside = _contact_energies(0.0, states, epsilon=1.0, ligand=(0, 1), annihilate_sterics=True)
    np.testing.assert_allclose(inside[:, 1], [0.0, soft], rtol=1e-13)
    # Nothing acts between the atoms in these states.
    for options in ({"charges": (1.0, -1.0), "epsilon": 1.0}, {"charges": (1.0, 0.0)}):
        np.testing.assert_array_equal(_contact_energies(0.0, [_DECOUPLED], **options), 0.0)
    charged = _contact_energies(0.0, [AlchemicalState(1.0, 1.0)], charges=(1.0, 0.0))
    assert charged[0, 1] == pytest.approx(charged[0, 0], abs=1e-12)


def test_the_first_slab_with_an_infinite_charge_energy_ends_the_search(monkeypatch):
    slabs = []
    original = alchemical_ukn._minimum_image_fp64

    def record(displacements, cell):
        if displacements.ndim == 3:
            slabs.append(displacements.shape[:2])
        return original(displacements, cell)

    monkeypatch.setattr(alchemical_ukn, "_minimum_image_fp64", record)
    monkeypatch.setattr(alchemical_ukn, "_ENV_CHUNK_SIZE", 2)

    def energy(n_one_four: int) -> np.ndarray:
        slabs.clear()
        nonbonded = NonbondedPotential(
            sigma=[1.0] * 7,
            epsilon=[0.0] * 7,
            charges=[1.0, *[-1.0, 1.0] * 3],
            coulomb_constant=1.0,
            cutoff=3.0,
            electrostatics="pme",
            pme_config=PMEConfig(
                mesh_shape=(12, 12, 12),
                alpha=_CONTACT_ALPHA,
                background_policy="uniform_neutralizing_plasma",
            ),
            topology=Topology.from_sequences(
                n_atoms=7, one_four_pairs=[(0, atom) for atom in range(1, n_one_four + 1)]
            ),
            coulomb_one_four_scale=0.0,
        )
        return evaluate_alchemical_u_kn(
            np.zeros((1, 7, 3)),
            Cell.cubic(8.0),
            base_force_terms=[nonbonded],
            alchemical_atoms=[0],
            states=[AlchemicalState(1.0, 0.0)],
            kbt=1.0,
        )

    with pytest.raises(ValueError, match="atoms 0 and 1 coincide in frame 0.*Coulomb"):
        energy(n_one_four=0)
    assert slabs == [(1, 2)]
    # The terms of a 1-4 pair with a scale of zero cancel, so the search goes on.
    with pytest.raises(ValueError, match="atoms 0 and 4 coincide in frame 0.*Coulomb"):
        energy(n_one_four=3)
    assert slabs == [(1, 2)] * 2
    assert np.all(np.isfinite(energy(n_one_four=6)))
    assert slabs == [(1, 2)] * 3


def test_energies_beyond_float64_are_refused():
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="frame 1 .* float64"):
        _contact_energies(1e-60, [_COUPLED], epsilon=1.0, copy=(0.0, 0.0, 0.0))


class _UnreadBatch:
    """A small array with a shape that fails when its values are read."""

    def __init__(self, *shape: int):
        self.shape = shape

    def __array__(self, *args, **kwargs):
        raise AssertionError("values were read before the memory request")


def _replay(frames, cells, *, charge=0.3, restraint=None, states=None, n_environment=6):
    """Reweight a small charged or neutral pair in an uncharged environment."""

    n_atoms = 2 + n_environment
    nonbonded = NonbondedPotential(
        sigma=[1.0] * n_atoms,
        epsilon=[0.2] * n_atoms,
        charges=[charge, -charge] + [0.0] * n_environment,
        coulomb_constant=1.0,
        cutoff=3.0,
        electrostatics="pme",
        pme_config=PMEConfig(mesh_shape=(12, 12, 12), alpha=0.4, real_cutoff=3.0),
        use_dispersion_correction=True,
    )
    return evaluate_alchemical_u_kn(
        frames,
        cells,
        base_force_terms=[nonbonded],
        alchemical_atoms=[0],
        states=states or [_COUPLED, AlchemicalState(0.5, 0.5), _DECOUPLED],
        restraint=restraint,
        kbt=1.0,
    )


def _separated_frames(n_frames: int, n_atoms: int = 8) -> np.ndarray:
    grid = np.stack(np.meshgrid(*[[0.5, 4.0]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    noise = np.random.default_rng(3).uniform(-0.2, 0.2, (n_frames, n_atoms, 3))
    return grid[:n_atoms] + noise


def _record_requests(monkeypatch, *, refuse_from: int | None = None) -> list[int]:
    requests: list[int] = []

    def admit(*, additional_bytes: int) -> int:
        requests.append(additional_bytes)
        if refuse_from is not None and len(requests) > refuse_from:
            raise MemoryError("refused")
        return additional_bytes

    monkeypatch.setattr(_admission, "admit", admit)
    return requests


def test_replay_requests_memory_twice_for_any_number_of_frames_and_states(monkeypatch):
    requests = _record_requests(monkeypatch)
    restraint = COMRestraintPotential([1], [0], masses=[1.0] * 8, spring_constant=2.0)
    boxes = np.array([[8.0, 8.0, 8.0], [9.0, 8.0, 8.0]])
    for n_frames in (2, 6):
        for states in ([_COUPLED], [AlchemicalState(v, v) for v in np.linspace(0.0, 1.0, 9)]):
            requests.clear()
            cells = np.tile(boxes, (n_frames // 2, 1))
            _replay(_separated_frames(n_frames), cells, restraint=restraint, states=states)
            assert len(requests) == 2
    requests.clear()
    restraint.unscaled_energy_fp64(_separated_frames(4), cells=Cell.cubic(8.0))
    assert len(requests) == 1


@pytest.mark.parametrize("n_granted", [0, 1])
def test_refused_replay_reads_no_coordinates_and_builds_nothing(monkeypatch, n_granted):
    def fail(*args, **kwargs):
        raise AssertionError("built before the memory request")

    for name in ("_build_ukn_tables_fp64", "_build_reciprocal_grid_fp64"):
        monkeypatch.setattr(alchemical_ukn, name, fail)
    cells = _UnreadBatch(4, 3) if n_granted == 0 else Cell.cubic(8.0)
    requests = _record_requests(monkeypatch, refuse_from=n_granted)
    with pytest.raises(MemoryError, match="refused"):
        _replay(_UnreadBatch(4, 8, 3), cells)
    assert len(requests) == n_granted + 1


def test_refused_restraint_energy_reads_nothing(monkeypatch):
    com = COMRestraintPotential([1], [0], masses=[1.0] * 8, spring_constant=2.0)
    boresch = BoreschRestraintPotential(
        (0, 1, 2, 3, 4, 5),
        r0=3.0,
        theta_a0=1.4,
        theta_b0=1.7,
        phi_a0=0.4,
        phi_b0=-0.8,
        phi_c0=1.9,
        k_r=2.0,
        k_theta_a=3.0,
        k_theta_b=5.0,
        k_phi_a=7.0,
        k_phi_b=11.0,
        k_phi_c=13.0,
    )
    _record_requests(monkeypatch, refuse_from=0)
    for restraint in (com, boresch):
        with pytest.raises(MemoryError, match="refused"):
            restraint.unscaled_energy_fp64(_UnreadBatch(4, 8, 3), cells=_UnreadBatch(4, 3))
        # A wrong shape needs no memory to be recognized.
        with pytest.raises(ValueError, match="positions"):
            restraint.unscaled_energy_fp64(_UnreadBatch(4, 8, 2), cells=None)


def test_replay_request_follows_the_largest_cell_and_covers_the_measured_peak(monkeypatch):
    requests = _record_requests(monkeypatch)
    frames = _separated_frames(2)
    small, large = np.full(3, 8.0), np.full(3, 20.0)
    # The number of waves grows with the volume, 15.6 times here.
    for cells in ([small, small], [small, large], [large, small]):
        tracemalloc.start()
        _replay(frames, np.array(cells))
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < requests[-1]
        assert requests[-1] < 5 * peak + 200_000
    small_only, large_last, large_first = requests[1::2]
    assert large_last == large_first > small_only
    # A half space of waves needs the vectors and their squares in float64.
    limits = [int(math.floor(0.8 * math.sqrt(-math.log(1e-8)) * 20.0 / (2.0 * math.pi)))] * 3
    n_waves = (limits[0] + 1) * (2 * limits[1] + 1) ** 2
    assert large_last - small_only > 32 * n_waves


def test_waves_are_built_only_for_active_charges(monkeypatch):
    built = []
    original = alchemical_ukn._build_reciprocal_grid_fp64

    def record(*args, **kwargs):
        grid = original(*args, **kwargs)
        built.append(grid.weights.size)
        return grid

    monkeypatch.setattr(alchemical_ukn, "_build_reciprocal_grid_fp64", record)
    frames, cell = _separated_frames(2), Cell.cubic(8.0)
    neutral_states = [AlchemicalState(0.0, 1.0), _DECOUPLED]
    _replay(frames, cell)
    assert built.pop() > 0
    inactive = _replay(frames, cell, states=neutral_states)
    uncharged = _replay(frames, cell, charge=0.0, states=neutral_states)
    assert built == [0, 0]
    # The Lennard-Jones energies and their volume correction do not depend on the charges.
    np.testing.assert_allclose(inactive, uncharged, rtol=1e-14)
    assert inactive[0, 0] != 0.0
    # The cutoff is still compared with the cell.
    with pytest.raises(ValueError, match="exceeds half the minimum"):
        _replay(frames, Cell.cubic(5.0), charge=0.0, states=neutral_states)


def test_evaluate_alchemical_u_kn_env_chunk_boundary_crossing():
    """Chunked L-E direct sweep matches unchunked FP64 reference for n_env > 1024."""

    n_lig = 2
    n_env = 1050
    n_atoms = n_lig + n_env
    box_l = 20.0
    cell_mat = np.diag([box_l, box_l, box_l])
    cell = Cell.cubic(box_l)
    cutoff = 8.0
    alpha = 0.35
    tol = 1.0e-8
    softcore_alpha = 0.5
    lj_14_scale = 0.5
    coul_14_scale = 1.0 / 1.2

    rng = np.random.default_rng(1050)
    pos = np.empty((n_atoms, 3), dtype=np.float64)
    pos[0] = np.array([10.0, 10.0, 10.0])
    pos[1] = np.array([11.4, 10.2, 9.8])

    # Place environment atoms outside a 3.0 Angstrom shell around the ligand.
    filled = 0
    env_coords = np.empty((n_env, 3), dtype=np.float64)
    while filled < n_env:
        cand = rng.uniform(0.0, box_l, size=(n_env * 2, 3))
        d0 = _minimum_image_fp64(cand - pos[0][None, :], cell_mat)
        d1 = _minimum_image_fp64(cand - pos[1][None, :], cell_mat)
        ok = (np.sum(d0 * d0, axis=-1) >= 9.0) & (np.sum(d1 * d1, axis=-1) >= 9.0)
        accepted = cand[ok]
        take = min(n_env - filled, accepted.shape[0])
        env_coords[filled : filled + take] = accepted[:take]
        filled += take
    pos[n_lig:] = env_coords

    # Place specific chunk-0 and chunk-1 (index > 1024) atoms well inside cutoff.
    pos[10] = pos[1] + np.array([0.0, 3.4, 0.2])
    pos[11] = pos[0] + np.array([-3.7, 0.4, 0.3])
    pos[1030] = pos[0] + np.array([0.2, -3.3, 0.4])
    pos[1035] = pos[1] + np.array([3.6, 0.3, -0.5])
    pos[1040] = pos[0] + np.array([0.5, 0.6, 4.1])

    sigma_np = np.full(n_atoms, 3.1, dtype=np.float32)
    sigma_np[:n_lig] = np.array([3.4, 3.2], dtype=np.float32)
    eps_np = np.full(n_atoms, 0.15, dtype=np.float32)
    eps_np[:n_lig] = np.array([0.42, 0.36], dtype=np.float32)
    eps_np[[10, 11, 1030, 1035, 1040]] = np.array([0.5, 0.45, 0.6, 0.55, 0.4], dtype=np.float32)

    charges_np = rng.uniform(-0.2, 0.2, size=n_atoms).astype(np.float32)
    charges_np[:n_lig] = np.array([0.45, -0.20], dtype=np.float32)
    charges_np[[10, 11, 1030, 1035, 1040]] = np.array(
        [0.55, -0.50, -0.70, 0.65, -0.45], dtype=np.float32
    )

    exclusions = [(0, 1), (1, 10), (0, 1030)]
    one_four_pairs = [(0, 11), (1, 1035)]
    topology = Topology.from_sequences(
        n_atoms=n_atoms,
        bonds=[(0, 1)],
        exclusions=exclusions,
        one_four_pairs=one_four_pairs,
    )
    pme_config = PMEConfig(
        mesh_shape=(32, 32, 32),
        alpha=alpha,
        real_cutoff=cutoff,
        background_policy="uniform_neutralizing_plasma",
    )
    nb = NonbondedPotential(
        sigma=sigma_np,
        epsilon=eps_np,
        charges=charges_np,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        electrostatics="pme",
        pme_config=pme_config,
        topology=topology,
        lj_one_four_scale=lj_14_scale,
        coulomb_one_four_scale=coul_14_scale,
        use_dispersion_correction=False,
    )

    states = [
        AlchemicalState(1.0, 1.0),
        AlchemicalState(0.5, 0.7),
        AlchemicalState(0.0, 0.4),
        AlchemicalState(0.0, 0.0),
    ]
    u_kn = evaluate_alchemical_u_kn(
        pos[None, :, :],
        cell,
        base_force_terms=[nb],
        alchemical_atoms=[0, 1],
        states=states,
        kbt=_KBT_300K,
        softcore_alpha=softcore_alpha,
        annihilate_electrostatics=False,
        annihilate_sterics=False,
        ewald_reciprocal_tolerance=tol,
    )

    # Independent unchunked direct FP64 reference over all (n_lig, n_env) pairs.
    q = np.asarray(nb.charges, dtype=np.float64)
    sig = np.asarray(nb.sigma, dtype=np.float64)
    eps = np.asarray(nb.epsilon, dtype=np.float64)
    k_e = COULOMB_CONSTANT_KJ_MOL_ANGSTROM
    vol = box_l**3

    disp_le = _minimum_image_fp64(pos[:n_lig, None, :] - pos[None, n_lig:, :], cell_mat)
    r2_le = np.sum(disp_le * disp_le, axis=-1)
    r_le = np.sqrt(r2_le)
    le_excl_mask = np.zeros((n_lig, n_env), dtype=bool)
    le_14_mask = np.zeros((n_lig, n_env), dtype=bool)
    for l_idx, e_idx in ((1, 10), (0, 1030)):
        le_excl_mask[l_idx, e_idx - n_lig] = True
    for l_idx, e_idx in ((0, 11), (1, 1035)):
        le_14_mask[l_idx, e_idx - n_lig] = True

    q_le = q[:n_lig, None] * q[None, n_lig:]
    coul_dir_mask = (~le_excl_mask) & (r_le < cutoff) & (r_le > 0.0)
    r_dir = r_le[coul_dir_mask]
    r_excl = r_le[le_excl_mask]
    u_dir_le = float(k_e * np.sum(q_le[coul_dir_mask] * sp_erfc(alpha * r_dir) / r_dir))
    u_excl_le = float(-k_e * np.sum(q_le[le_excl_mask] * sp_erf(alpha * r_excl) / r_excl))
    u_14_le = float(k_e * (coul_14_scale - 1.0) * np.sum(q_le[le_14_mask] / r_le[le_14_mask]))

    r01 = float(np.linalg.norm(_minimum_image_fp64(pos[0] - pos[1], cell_mat)))
    u_excl_ll = float(-k_e * q[0] * q[1] * float(sp_erf(alpha * r01)) / r01)

    # Exact cubic reciprocal sum on half-space k-vectors.
    k_cut = 2.0 * alpha * math.sqrt(-math.log(tol))
    n_max = int(math.floor(k_cut * box_l / (2.0 * math.pi)))
    grid_1d = np.arange(-n_max, n_max + 1, dtype=np.int64)
    h_grid = np.arange(0, n_max + 1, dtype=np.int64)
    hh, kk, ll = np.meshgrid(h_grid, grid_1d, grid_1d, indexing="ij")
    half = (hh > 0) | ((hh == 0) & ((kk > 0) | ((kk == 0) & (ll > 0))))
    k_vecs = (2.0 * math.pi / box_l) * np.stack([hh[half], kk[half], ll[half]], axis=-1)
    k2 = np.sum(k_vecs * k_vecs, axis=-1)
    keep = (k2 > 0.0) & (k2 <= k_cut * k_cut)
    k_vecs = k_vecs[keep]
    k2 = k2[keep]
    w_k = k_e * (4.0 * math.pi / vol) * np.exp(-k2 / (4.0 * alpha * alpha)) / k2
    s_l = np.exp(1j * (k_vecs @ pos[:n_lig].T)) @ q[:n_lig]
    s_e = np.exp(1j * (k_vecs @ pos[n_lig:].T)) @ q[n_lig:]
    u_recip_ll = float(np.sum(w_k * (s_l.real**2 + s_l.imag**2)))
    u_recip_le = float(np.sum(w_k * (2.0 * (s_l.real * s_e.real + s_l.imag * s_e.imag))))

    u_self_l = float(-k_e * (alpha / math.sqrt(math.pi)) * np.sum(q[:n_lig] ** 2))
    q_net_l = float(np.sum(q[:n_lig]))
    q_net_e = float(np.sum(q[n_lig:]))
    plasma_pref = -k_e * math.pi / (2.0 * alpha * alpha * vol)
    a_elec = u_dir_le + u_excl_le + u_14_le + u_recip_le + plasma_pref * 2.0 * q_net_e * q_net_l
    b_elec = u_excl_ll + u_recip_ll + u_self_l + plasma_pref * (q_net_l**2)

    sig_le = 0.5 * (sig[:n_lig, None] + sig[None, n_lig:])
    eps_le = np.sqrt(eps[:n_lig, None] * eps[None, n_lig:]) * np.where(le_14_mask, lj_14_scale, 1.0)
    lj_active = (~le_excl_mask) & (r_le < cutoff) & (eps_le > 0.0)
    u2_le = r2_le[lj_active] / (sig_le[lj_active] ** 2)
    u6_le = u2_le**3
    eps_act = eps_le[lj_active]

    u_ref = np.empty_like(u_kn)
    for k_idx, st in enumerate(states):
        lam_e = st.lambda_electrostatics
        lam_lj = st.lambda_lj
        u_el = lam_e * a_elec + (lam_e**2) * b_elec if lam_e > 0.0 else 0.0
        if lam_lj > 0.0:
            offset = softcore_alpha * (1.0 - lam_lj) ** 2
            inv_x = 1.0 / (u6_le + offset)
            u_lj = float(np.sum(4.0 * lam_lj * eps_act * (inv_x * inv_x - inv_x)))
        else:
            u_lj = 0.0
        u_ref[k_idx, 0] = (u_el + u_lj) / _KBT_300K

    np.testing.assert_allclose(u_kn, u_ref, atol=1.0e-10)

    # Confirm chunk-1 exclusion and 1-4 pairs materially contribute (non-trivial check).
    top_no_chunk1 = Topology.from_sequences(
        n_atoms=n_atoms,
        bonds=[(0, 1)],
        exclusions=[(0, 1), (1, 10)],
        one_four_pairs=[(0, 11)],
    )
    nb_no_chunk1 = NonbondedPotential(
        sigma=sigma_np,
        epsilon=eps_np,
        charges=charges_np,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        electrostatics="pme",
        pme_config=pme_config,
        topology=top_no_chunk1,
        lj_one_four_scale=lj_14_scale,
        coulomb_one_four_scale=coul_14_scale,
        use_dispersion_correction=False,
    )
    u_no_chunk1 = evaluate_alchemical_u_kn(
        pos[None, :, :],
        cell,
        base_force_terms=[nb_no_chunk1],
        alchemical_atoms=[0, 1],
        states=[AlchemicalState(1.0, 1.0)],
        kbt=_KBT_300K,
        ewald_reciprocal_tolerance=tol,
    )
    assert abs(float(u_kn[0, 0] - u_no_chunk1[0, 0])) > 1.0


@pytest.mark.reference
@pytest.mark.parametrize("include_counterion", [False, True])
def test_openmm_reference_parity_triclinic_non_neutral_u_kn(include_counterion: bool):
    """Skewed triclinic +1e solvated ligand matches OpenMM Reference within 1e-3."""

    fx = _make_solvated_abfe_fixture(
        charged_ligand=True,
        include_counterion=include_counterion,
        use_dispersion_correction=True,
        n_waters=6,
        n_frames=4,
        triclinic=True,
    )
    states = [
        AlchemicalState(1.0, 1.0),
        AlchemicalState(0.5, 1.0),
        AlchemicalState(0.0, 0.6),
        AlchemicalState(0.0, 0.0),
    ]
    u_kn = evaluate_alchemical_u_kn(
        fx["frames"],
        fx["cell"],
        base_force_terms=[fx["bond_term"], fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        states=states,
        kbt=_KBT_300K,
        softcore_alpha=0.5,
        annihilate_electrostatics=False,
        annihilate_sterics=False,
    )

    omm_u_kn = np.empty_like(u_kn)
    for k_idx, st in enumerate(states):
        for f_idx in range(4):
            e_nb = _evaluate_openmm_alchemical_frame_reference(
                fx,
                fx["frames"][f_idx],
                lam_elec=st.lambda_electrostatics,
                lam_lj=st.lambda_lj,
                softcore_alpha=0.5,
                annihilate=False,
            )
            omm_u_kn[k_idx, f_idx] = e_nb / _KBT_300K

    mlx_diff = u_kn - u_kn[0:1, :]
    omm_diff = omm_u_kn - omm_u_kn[0:1, :]
    assert float(np.max(np.abs(mlx_diff - omm_diff))) <= 1.0e-3


def _place_atom_nerf(
    p_a: np.ndarray,
    p_b: np.ndarray,
    p_c: np.ndarray,
    dist: np.ndarray,
    angle: np.ndarray,
    dihedral: np.ndarray,
) -> np.ndarray:
    """Place atom D for a batch of frames with exact IUPAC dihedral(A, B, C, D)."""

    u_cb = p_b - p_c
    u_cb = u_cb / np.linalg.norm(u_cb, axis=-1, keepdims=True)
    ab_to_a = p_a - p_b
    perp = ab_to_a - np.sum(ab_to_a * u_cb, axis=-1, keepdims=True) * u_cb
    e1 = perp / np.linalg.norm(perp, axis=-1, keepdims=True)
    e2 = np.cross(e1, u_cb)
    return p_c + dist[:, None] * (
        np.cos(angle)[:, None] * u_cb
        + (np.sin(angle) * np.cos(dihedral))[:, None] * e1
        + (np.sin(angle) * np.sin(dihedral))[:, None] * e2
    )


def _sample_r_sq_gaussian(
    rng: np.random.Generator,
    mu: float,
    sigma: float,
    n_samples: int,
) -> np.ndarray:
    """Exact rejection sampler for p(r) proportional to r^2 * exp(-(r - mu)^2 / (2*sigma^2))."""

    sigma_prop = math.sqrt(2.0) * sigma
    r_star = 0.5 * (mu + math.sqrt(mu * mu + 16.0 * sigma * sigma))
    log_m = 2.0 * math.log(r_star) - (r_star - mu) ** 2 / (4.0 * sigma * sigma)
    out = np.empty(n_samples, dtype=np.float64)
    filled = 0
    while filled < n_samples:
        prop = rng.normal(mu, sigma_prop, size=n_samples * 3)
        pos = prop[prop > 0.0]
        log_ratio = 2.0 * np.log(pos) - (pos - mu) ** 2 / (4.0 * sigma * sigma) - log_m
        acc = pos[np.log(rng.uniform(0.0, 1.0, size=pos.shape[0])) < log_ratio]
        take = min(n_samples - filled, acc.shape[0])
        out[filled : filled + take] = acc[:take]
        filled += take
    return out


def _sample_sin_gaussian(
    rng: np.random.Generator,
    mu: float,
    sigma: float,
    n_samples: int,
) -> np.ndarray:
    """Exact rejection sampler for p(theta) proportional to sin(theta) * N(mu, sigma^2)."""

    out = np.empty(n_samples, dtype=np.float64)
    filled = 0
    while filled < n_samples:
        prop = rng.normal(mu, sigma, size=n_samples * 2)
        valid = prop[(prop > 0.0) & (prop < math.pi)]
        acc = valid[rng.uniform(0.0, 1.0, size=valid.shape[0]) < np.sin(valid)]
        take = min(n_samples - filled, acc.shape[0])
        out[filled : filled + take] = acc[:take]
        filled += take
    return out


def _sample_wrapped_gaussian(
    rng: np.random.Generator,
    sigma: float,
    n_samples: int,
) -> np.ndarray:
    """Exact truncated Gaussian sampler on [-pi, pi)."""

    out = np.empty(n_samples, dtype=np.float64)
    filled = 0
    while filled < n_samples:
        prop = rng.normal(0.0, sigma, size=n_samples * 2)
        acc = prop[(prop >= -math.pi) & (prop < math.pi)]
        take = min(n_samples - filled, acc.shape[0])
        out[filled : filled + take] = acc[:take]
        filled += take
    return out


def test_assemble_abfe_cycle_boresch_6dof_pocket_closure_and_symmetry():
    """6-DOF Boresch rigid-body pocket closes exact Delta G_bind at sigma=1 and sigma=2."""

    u0 = -32.0
    r0_p, th_a0_p, th_b0_p = 4.6, 1.35, 1.65
    phi_a0, phi_b0, phi_c0 = 0.4, -0.7, 1.1
    k_r_p, k_tha_p, k_thb_p = 40.0, 35.0, 30.0
    k_pha_p, k_phb_p, k_phc_p = 25.0, 22.0, 20.0

    r0_r, th_a0_r, th_b0_r = 4.5, 1.40, 1.60
    k_r_r, k_tha_r, k_thb_r = 25.0, 20.0, 18.0
    k_pha_r, k_phb_r, k_phc_r = 15.0, 14.0, 12.0

    boresch_rest = BoreschRestraintPotential(
        anchor_atoms=(0, 1, 2, 3, 4, 5),
        r0=r0_r,
        theta_a0=th_a0_r,
        theta_b0=th_b0_r,
        phi_a0=phi_a0,
        phi_b0=phi_b0,
        phi_c0=phi_c0,
        k_r=k_r_r,
        k_theta_a=k_tha_r,
        k_theta_b=k_thb_r,
        k_phi_a=k_pha_r,
        k_phi_b=k_phb_r,
        k_phi_c=k_phc_r,
    )

    # Independent exact 6-DOF pocket integral I_6_pocket via scipy.integrate.quad.
    beta = 1.0 / _KBT_300K
    i_r_p, _ = quad(
        lambda u: (r0_p + u) ** 2 * math.exp(-0.5 * beta * k_r_p * u * u),
        -r0_p,
        6.0,
        epsabs=0.0,
        epsrel=1e-13,
    )
    i_tha_p, _ = quad(
        lambda th: math.sin(th) * math.exp(-0.5 * beta * k_tha_p * (th - th_a0_p) ** 2),
        0.0,
        math.pi,
        epsabs=0.0,
        epsrel=1e-13,
    )
    i_thb_p, _ = quad(
        lambda th: math.sin(th) * math.exp(-0.5 * beta * k_thb_p * (th - th_b0_p) ** 2),
        0.0,
        math.pi,
        epsabs=0.0,
        epsrel=1e-13,
    )
    i_phi_p = 1.0
    for k_ph in (k_pha_p, k_phb_p, k_phc_p):
        val, _ = quad(
            lambda u, k=k_ph: math.exp(-0.5 * beta * k * u * u),
            -math.pi,
            math.pi,
            epsabs=0.0,
            epsrel=1e-13,
        )
        i_phi_p *= val
    i6_pocket = i_r_p * i_tha_p * i_thb_p * i_phi_p

    dg_exact_s1 = u0 - _KBT_300K * math.log(i6_pocket / (8.0 * math.pi * math.pi * _V0_ANGSTROM3))
    dg_exact_s2 = dg_exact_s1 - _KBT_300K * math.log(2.0)

    schedule = [
        (1.0, 0.0),
        (1.0, 0.5),
        (1.0, 1.0),
        (0.5, 1.0),
        (0.0, 1.0),
    ]
    n_per_win = 1500
    rng = np.random.default_rng(202612)

    all_r, all_tha, all_thb = [], [], []
    all_dpha, all_dphb, all_dphc = [], [], []
    for lam_p, lam_r in schedule:
        k_r_eff = lam_p * k_r_p + lam_r * k_r_r
        mu_r = (lam_p * k_r_p * r0_p + lam_r * k_r_r * r0_r) / k_r_eff
        all_r.append(_sample_r_sq_gaussian(rng, mu_r, math.sqrt(_KBT_300K / k_r_eff), n_per_win))

        k_tha_eff = lam_p * k_tha_p + lam_r * k_tha_r
        mu_tha = (lam_p * k_tha_p * th_a0_p + lam_r * k_tha_r * th_a0_r) / k_tha_eff
        sig_tha = math.sqrt(_KBT_300K / k_tha_eff)
        all_tha.append(_sample_sin_gaussian(rng, mu_tha, sig_tha, n_per_win))

        k_thb_eff = lam_p * k_thb_p + lam_r * k_thb_r
        mu_thb = (lam_p * k_thb_p * th_b0_p + lam_r * k_thb_r * th_b0_r) / k_thb_eff
        sig_thb = math.sqrt(_KBT_300K / k_thb_eff)
        all_thb.append(_sample_sin_gaussian(rng, mu_thb, sig_thb, n_per_win))

        sig_pha = math.sqrt(_KBT_300K / (lam_p * k_pha_p + lam_r * k_pha_r))
        sig_phb = math.sqrt(_KBT_300K / (lam_p * k_phb_p + lam_r * k_phb_r))
        sig_phc = math.sqrt(_KBT_300K / (lam_p * k_phc_p + lam_r * k_phc_r))
        all_dpha.append(_sample_wrapped_gaussian(rng, sig_pha, n_per_win))
        all_dphb.append(_sample_wrapped_gaussian(rng, sig_phb, n_per_win))
        all_dphc.append(_sample_wrapped_gaussian(rng, sig_phc, n_per_win))

    r_arr = np.concatenate(all_r)
    tha_arr = np.concatenate(all_tha)
    thb_arr = np.concatenate(all_thb)
    dpha_arr = np.concatenate(all_dpha)
    dphb_arr = np.concatenate(all_dphb)
    dphc_arr = np.concatenate(all_dphc)
    n_total = r_arr.shape[0]

    # Reconstruct 6-anchor Cartesian frames and score via BoreschRestraintPotential.
    p1 = np.broadcast_to(np.array([0.0, 1.5, 0.0]), (n_total, 3))
    p2 = np.broadcast_to(np.array([0.0, 0.0, 0.0]), (n_total, 3))
    p3 = np.broadcast_to(np.array([1.5, 0.0, 0.0]), (n_total, 3))
    l1 = _place_atom_nerf(p1, p2, p3, r_arr, tha_arr, phi_a0 + dpha_arr)
    l2 = _place_atom_nerf(p2, p3, l1, np.full(n_total, 1.5), thb_arr, phi_b0 + dphb_arr)
    l3 = _place_atom_nerf(
        p3, l1, l2, np.full(n_total, 1.5), np.full(n_total, 1.8), phi_c0 + dphc_arr
    )
    frames = np.stack([p1, p2, p3, l1, l2, l3], axis=1)

    u_rest = boresch_rest.unscaled_energy_fp64(frames)
    u_rest_analytic = (
        0.5 * k_r_r * (r_arr - r0_r) ** 2
        + 0.5 * k_tha_r * (tha_arr - th_a0_r) ** 2
        + 0.5 * k_thb_r * (thb_arr - th_b0_r) ** 2
        + 0.5 * k_pha_r * dpha_arr**2
        + 0.5 * k_phb_r * dphb_arr**2
        + 0.5 * k_phc_r * dphc_arr**2
    )
    np.testing.assert_allclose(u_rest, u_rest_analytic, atol=1e-10)

    u_pocket = (
        u0
        + 0.5 * k_r_p * (r_arr - r0_p) ** 2
        + 0.5 * k_tha_p * (tha_arr - th_a0_p) ** 2
        + 0.5 * k_thb_p * (thb_arr - th_b0_p) ** 2
        + 0.5 * k_pha_p * dpha_arr**2
        + 0.5 * k_phb_p * dphb_arr**2
        + 0.5 * k_phc_p * dphc_arr**2
    )

    u_kn_c = np.empty((len(schedule), n_total), dtype=np.float64)
    for idx, (lam_p, lam_r) in enumerate(schedule):
        u_kn_c[idx] = (lam_p * u_pocket + lam_r * u_rest) / _KBT_300K
    n_k_c = np.full(len(schedule), n_per_win, dtype=np.int64)
    solvent_u_kn = np.zeros((2, 200), dtype=np.float64)
    solvent_n_k = np.array([100, 100], dtype=np.int64)

    dg_rest_off_s1 = boresch_rest.standard_state_correction(
        _KBT_300K, _V0_ANGSTROM3, symmetry_number=1
    )
    dg_rest_off_s2 = boresch_rest.standard_state_correction(
        _KBT_300K, _V0_ANGSTROM3, symmetry_number=2
    )
    res_s1 = assemble_abfe_cycle(
        u_kn_c,
        n_k_c,
        solvent_u_kn,
        solvent_n_k,
        restraint_correction_kj_mol=dg_rest_off_s1,
        kbt=_KBT_300K,
    )
    res_s2 = assemble_abfe_cycle(
        u_kn_c,
        n_k_c,
        solvent_u_kn,
        solvent_n_k,
        restraint_correction_kj_mol=dg_rest_off_s2,
        kbt=_KBT_300K,
    )
    assert abs(res_s1.delta_g_bind - dg_exact_s1) <= 2.0 * res_s1.uncertainty
    assert abs(res_s2.delta_g_bind - dg_exact_s2) <= 2.0 * res_s2.uncertainty
    assert res_s2.delta_g_bind - res_s1.delta_g_bind == pytest.approx(
        -_KBT_300K * math.log(2.0), abs=1e-12
    )
