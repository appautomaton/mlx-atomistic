"""Tests for COM and Boresch restraints, FP64 alchemical u_kn, and ABFE cycles."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest
from scipy.integrate import quad

import mlx_atomistic.enhanced_sampling as enhanced_sampling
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

    if charged_ligand:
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
            # Verify 3-frame (3, 3) orthorhombic box-length array disambiguation.
            batch3 = np.stack([positions, positions, positions], axis=0)
            lengths3 = np.array([[12.0, 12.0, 12.0]] * 3, dtype=np.float64)
            np.testing.assert_allclose(
                restraint.unscaled_energy_fp64(batch3, cells=lengths3),
                np.full(3, ref_e / lam),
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
    from scipy.special import erf as sp_erf
    from scipy.special import erfc as sp_erfc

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
    box_nm = np.asarray(fx["cell"].lengths, dtype=np.float64) * 0.1

    exclusions = {(min(i, j), max(i, j)) for i, j in fx["exclusions"]}
    lig_14 = {(min(i, j), max(i, j)) for i, j in fx["lig_14"]}
    lj_14_scale = float(fx["lj_14_scale"])
    coul_14_scale = float(fx["coul_14_scale"])

    system = mm.System()
    for mass in fx["masses_np"]:
        system.addParticle(float(mass) * unit.dalton)
    box_vecs = (
        mm.Vec3(float(box_nm[0]), 0.0, 0.0),
        mm.Vec3(0.0, float(box_nm[1]), 0.0),
        mm.Vec3(0.0, 0.0, float(box_nm[2])),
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
