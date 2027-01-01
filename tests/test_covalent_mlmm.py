"""CPU contract tests for covalent-boundary ML/MM stripping and force projection."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._session.model_contracts import require_model_units
from mlx_atomistic.artifacts import build_mlx_system_from_artifact, load_prepared_mlx_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.dpa4 import DPA4ForceTerm
from mlx_atomistic.mace import MACEForceTerm, MACEModel
from mlx_atomistic.md import (
    LangevinThermostat,
    SimulationConfig,
    simulate_nve,
    simulate_nvt,
)
from mlx_atomistic.mlip import MLIPForceTerm, MLIPGraph
from mlx_atomistic.mlmm import (
    COVALENT_STRIP_SCHEMA,
    DEFAULT_LINK_SCALE_FACTORS,
    CovalentMLMMForceTerm,
    LinkAtomSpec,
    project_link_atoms,
    project_link_forces,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.mlmm import SoluteStripError, strip_covalent_active_region
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.qc.dispersion import D3ForceTerm
from mlx_atomistic.qc.excited_grad import CISForceTerm
from mlx_atomistic.qc.grad import QCForceTerm
from mlx_atomistic.qc.mol_ks_grad import KSForceTerm
from mlx_atomistic.qc.mol_tda_grad import TDAForceTerm
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM
from mlx_atomistic.qc.qmmm import ElectrostaticQMMMForceTerm
from mlx_atomistic.tensornet2 import (
    EV_TO_KJ_MOL_CODATA,
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
)
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.dpa4_synthetic import synthetic_weights
from tests.helpers.mace_cases import small_config
from tests.helpers.tensornet2_numpy_oracle import make_synthetic_tensornet2_fixture

# Synthetic covalently-embedded peptide/chromophore topology (26 atoms total):
#
# Residue 1 (N-term cap, MM environment, atoms 0..4):
#   0: C (CA_prev, M2)  bonded to 1(H), 2(H), 3(C=O)
#   1: H (HA1)
#   2: H (HA2)
#   3: C (C_prev, M1_N) bonded to 0(CA_prev), 4(O_prev), and 5(N_cr2 = Q1_N)
#   4: O (O_prev, M2)
#
# Residue 2 (CR2-like chromophore, active region, atoms 5..12, net charge = 0):
#   5: N (N_cr2, Q1_N)  bonded to 3(M1_N), 6(C1), 10(HN)
#   6: C (C1)           bonded to 5(N), 7(C2), 11(H1)
#   7: C (C2)           bonded to 6(C1), 8(C3), 9(C4)
#   8: C (C3)           bonded to 7(C2), 9(C4), 12(H3) -> 5-ring via 5-6-7-8-9? No,
#      let us make a true 5-membered ring 6-7-8-9-10 so cutting (5,3) and (9,13)
#      never breaks a 3- or 4-ring!
#   Let us lay out Residue 2 cleanly as atoms 5..12:
#   5: N (Q1_N)         bonded to 3(M1_N), 6(CR1), 11(HN)
#   6: C (CR1)          bonded to 5(N), 7(CR2), 10(CR5)
#   7: C (CR2)          bonded to 6(CR1), 8(CR3), 12(H2)
#   8: N (CR3)          bonded to 7(CR2), 9(CR4)
#   9: C (CR4, Q1_C)    bonded to 8(CR3), 10(CR5), 13(M1_C)
#   10: O (CR5)         bonded to 6(CR1), 9(CR4)
#   11: H (HN)          bonded to 5(N)
#   12: H (H2)          bonded to 7(CR2)
#   Ring 6-7-8-9-10 is a 5-membered ring. Cuts are (5, 3) and (9, 13).
#
# Residue 3 (C-term peptide, MM environment, atoms 13..17):
#   13: N (N_next, M1_C) bonded to 9(Q1_C), 14(HN_next, M2), 15(CA_next, M2)
#   14: H (HN_next, M2)
#   15: C (CA_next, M2)  bonded to 13(N_next), 16(C_tail), 17(HA_next)
#   16: C (C_tail)       bonded to 15(CA_next)
#   17: H (HA_next)      bonded to 15(CA_next)
#
# Residue 4 (Adjacent Glu-like sidechain fragment, atoms 18..22, net charge = 0):
#   18: C (CA_glu, M1_G) bonded to 19(HA_glu, M2), 20(N_glu, M2), 21(CB_glu, Q1_G)
#   19: H (HA_glu, M2)
#   20: N (N_glu, M2)
#   21: C (CB_glu, Q1_G) bonded to 18(CA_glu), 22(HB_glu)
#   22: H (HB_glu)       bonded to 21(CB_glu)
#
# Residue 5 (Explicit TIP3P-like water molecule, atoms 23..25):
#   23: O (OW), 24: H (HW1), 25: H (HW2)

CR2_ACTIVE = np.array([5, 6, 7, 8, 9, 10, 11, 12], dtype=np.int64)
CR2_PLUS_GLU_ACTIVE = np.array([5, 6, 7, 8, 9, 10, 11, 12, 21, 22], dtype=np.int64)
BOX = np.array([30.0, 30.0, 30.0], dtype=np.float32)


def _build_peptide_chromophore_system(*, with_pme: bool = True) -> PreparedSystem:
    """Build a synthetic 26-atom peptide-chromophore system with rich terms."""

    symbols = np.array(
        [
            "C", "H", "H", "C", "O",
            "N", "C", "C", "N", "C", "O", "H", "H",
            "N", "H", "C", "C", "H",
            "C", "H", "N", "C", "H",
            "O", "H", "H",
        ],
        dtype=str,
    )
    atom_names = np.array(
        [
            "CA", "HA1", "HA2", "C", "O",
            "N", "CR1", "CR2", "CR3", "CR4", "CR5", "HN", "H2",
            "N", "HN", "CA", "CB", "HA",
            "CA", "HA", "N", "CB", "HB",
            "O", "H1", "H2",
        ],
        dtype=str,
    )
    # Atom types include NBFIX pairs (CR_A, CR_B) active-active and (CT1, OT) env-env
    # plus (CR_A, OT) active-env.
    atom_types = np.array(
        [
            "CT1", "HA", "HA", "C", "O",
            "CR_A", "CR_B", "CR_B", "CR_A", "CR_B", "OR", "H", "H",
            "NH1", "H", "CT1", "CT1", "HA",
            "CT1", "HA", "NH1", "CT2", "HA",
            "OT", "HT", "HT",
        ],
        dtype=str,
    )
    residue_names = np.array(
        ["ACE"] * 5 + ["CR2"] * 8 + ["ALA"] * 5 + ["GLU"] * 5 + ["HOH"] * 3,
        dtype=str,
    )
    residue_ids = np.array(
        [1] * 5 + [2] * 8 + [3] * 5 + [4] * 5 + [5] * 3,
        dtype=np.int32,
    )
    chain_ids = np.array(["A"] * 23 + ["W"] * 3, dtype=str)
    molecule_ids = np.array([0] * 18 + [1] * 5 + [2] * 3, dtype=np.int32)

    positions = np.array(
        [
            # Residue 1 (N-term MM)
            [10.0, 14.0, 15.0],
            [9.4, 13.3, 14.4],
            [9.4, 14.8, 15.4],
            [11.4, 14.2, 15.0],  # 3: M1_N
            [11.9, 15.3, 15.0],  # 4: O_prev (M2)
            # Residue 2 (CR2 active, 5-membered ring 6-7-8-9-10)
            [12.3, 13.1, 15.0],  # 5: Q1_N
            [13.7, 13.3, 15.0],  # 6: CR1
            [14.6, 12.2, 15.1],  # 7: CR2
            [15.9, 12.7, 15.1],  # 8: CR3
            [15.8, 14.1, 15.0],  # 9: Q1_C
            [14.4, 14.5, 14.9],  # 10: CR5
            [11.9, 12.1, 15.0],  # 11: HN
            [14.3, 11.1, 15.2],  # 12: H2
            # Residue 3 (C-term MM)
            [16.9, 14.9, 15.0],  # 13: M1_C
            [16.8, 15.9, 15.0],  # 14: HN_next (M2)
            [18.2, 14.3, 15.1],  # 15: CA_next (M2)
            [19.3, 15.3, 15.2],  # 16: C_tail
            [18.3, 13.5, 15.8],  # 17: HA_next
            # Residue 4 (Glu-like fragment)
            [14.0, 18.2, 15.0],  # 18: CA_glu (M1_G)
            [13.3, 18.8, 14.4],  # 19: HA_glu (M2)
            [15.2, 18.9, 15.4],  # 20: N_glu (M2)
            [14.1, 16.8, 14.6],  # 21: CB_glu (Q1_G)
            [13.2, 16.3, 14.3],  # 22: HB_glu
            # Residue 5 (Water)
            [15.0, 15.0, 19.5],  # 23: OW
            [15.8, 15.0, 20.0],  # 24: HW1
            [14.6, 15.8, 19.9],  # 25: HW2
        ],
        dtype=np.float32,
    )
    velocities = np.zeros_like(positions, dtype=np.float32)
    mass_map = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999}
    masses = np.array([mass_map[str(s)] for s in symbols], dtype=np.float32)

    # Exact neutral charges in each residue so net charge == 0.0.
    charges = np.array(
        [
            # Res 1 (sum = 0.0): M1_N = +0.60, O_prev = -0.50, CA = -0.30, H = +0.10, +0.10
            -0.30, 0.10, 0.10, 0.60, -0.50,
            # Res 2 CR2 (sum = 0.0)
            -0.40, 0.25, -0.10, -0.35, 0.45, -0.30, 0.30, 0.15,
            # Res 3 (sum = 0.0): M1_C = -0.48, HN = +0.30, CA = +0.18, CB = -0.10, HA = +0.10
            -0.48, 0.30, 0.18, -0.10, 0.10,
            # Res 4 Glu fragment (sum = 0.0): M1_G=+0.24, HA=+0.10, N=-0.34, CB=-0.12, HB=+0.12
            0.24, 0.10, -0.34, -0.12, 0.12,
            # Res 5 Water (sum = 0.0)
            -0.834, 0.417, 0.417,
        ],
        dtype=np.float64,
    )
    sigma = np.full((26,), 3.4, dtype=np.float32)
    sigma[symbols == "H"] = 2.4
    sigma[symbols == "O"] = 3.15
    epsilon = np.full((26,), 0.45, dtype=np.float32)
    epsilon[symbols == "H"] = 0.08
    epsilon[symbols == "O"] = 0.65

    bonds = np.array(
        [
            # Res 1 internal
            [0, 1], [0, 2], [0, 3], [3, 4],
            # Boundary N-junction (Q1_N=5, M1_N=3)
            [3, 5],
            # Res 2 CR2 internal (7 bonds)
            [5, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 6], [5, 11], [7, 12],
            # Boundary C-junction (Q1_C=9, M1_C=13)
            [9, 13],
            # Res 3 internal
            [13, 14], [13, 15], [15, 16], [15, 17],
            # Res 4 (M1_G=18, Q1_G=21)
            [18, 19], [18, 20], [18, 21], [21, 22],
            # Water
            [23, 24], [23, 25],
        ],
        dtype=np.int32,
    )
    bond_length = np.linalg.norm(positions[bonds[:, 0]] - positions[bonds[:, 1]], axis=1).astype(
        np.float32
    )
    bond_k = np.full((bonds.shape[0],), 2500.0, dtype=np.float32)

    angles = np.array(
        [
            [0, 3, 4],      # env
            [0, 3, 5],      # boundary (M2-M1-Q1)
            [4, 3, 5],      # boundary (M2-M1-Q1)
            [3, 5, 6],      # boundary (M1-Q1-Q2)
            [3, 5, 11],     # boundary (M1-Q1-Q2)
            [5, 6, 7],      # active internal
            [6, 7, 8],      # active internal
            [8, 9, 10],     # active internal
            [8, 9, 13],     # boundary (Q2-Q1-M1)
            [10, 9, 13],    # boundary (Q2-Q1-M1)
            [9, 13, 14],    # boundary (Q1-M1-M2)
            [9, 13, 15],    # boundary (Q1-M1-M2)
            [14, 13, 15],   # env
            [19, 18, 21],   # res4 boundary if glu active, else env
            [24, 23, 25],   # water
        ],
        dtype=np.int32,
    )
    angle_k = np.full((angles.shape[0],), 400.0, dtype=np.float32)
    angle_theta = np.full((angles.shape[0],), 2.0, dtype=np.float32)

    dihedrals = np.array(
        [
            [0, 3, 5, 6],     # boundary
            [4, 3, 5, 11],    # boundary
            [5, 6, 7, 8],     # active internal
            [6, 7, 8, 9],     # active internal
            [8, 9, 13, 15],   # boundary
            [9, 13, 15, 16],  # boundary
            [14, 13, 15, 17], # env
        ],
        dtype=np.int32,
    )
    dihedral_k = np.full((dihedrals.shape[0],), 8.0, dtype=np.float32)
    dihedral_periodicity = np.full((dihedrals.shape[0],), 2.0, dtype=np.float32)
    dihedral_phase = np.zeros((dihedrals.shape[0],), dtype=np.float32)

    rb_dihedrals = np.array(
        [
            [5, 6, 10, 9],    # active internal
            [3, 5, 6, 10],    # boundary
            [14, 13, 15, 16], # env
        ],
        dtype=np.int32,
    )
    rb_coeffs = {f"rb_c{idx}": np.full((3,), 1.0, dtype=np.float32) for idx in range(6)}

    impropers = np.array(
        [
            [6, 5, 7, 10],    # active internal
            [5, 3, 6, 11],    # boundary
            [13, 9, 14, 15],  # boundary
            [15, 13, 16, 17], # env
        ],
        dtype=np.int32,
    )
    improper_k = np.full((impropers.shape[0],), 12.0, dtype=np.float32)
    improper_periodicity = np.full((impropers.shape[0],), 2.0, dtype=np.float32)
    improper_phase = np.full((impropers.shape[0],), np.pi, dtype=np.float32)

    urey_bradley_terms = np.array(
        [
            [5, 6, 7],   # active internal
            [3, 5, 6],   # boundary
            [14, 13, 15], # env
        ],
        dtype=np.int32,
    )
    urey_bradley_k = np.full((3,), 150.0, dtype=np.float32)
    urey_bradley_distance = np.full((3,), 2.4, dtype=np.float32)

    charmm_cmap_terms = np.array(
        [
            [5, 6, 7, 8, 6, 7, 8, 9],     # active internal
            [0, 3, 5, 6, 3, 5, 6, 7],     # boundary
        ],
        dtype=np.int32,
    )
    charmm_cmap_grid_indices = np.array([0, 0], dtype=np.int32)
    charmm_cmap_grids = np.zeros((1, 4, 4), dtype=np.float32)

    # Constraints: 2 active internal X-H constraints + 3 water SETTLE constraints.
    constraints = np.array(
        [
            [5, 11],   # active internal
            [7, 12],   # active internal
            [23, 24],  # water
            [23, 25],  # water
            [24, 25],  # water
        ],
        dtype=np.int32,
    )
    constraint_distance = np.linalg.norm(
        positions[constraints[:, 0]] - positions[constraints[:, 1]], axis=1
    ).astype(np.float32)

    # Nonbonded exceptions: active internal, boundary 1-2/1-3/1-4, and environment/water.
    exc_pairs_list = [
        # Active internal
        (5, 6, 0.0, 0.0, 0.0),
        (5, 7, 0.0, 0.0, 0.0),
        (5, 8, float(0.8 * charges[5] * charges[8]), 3.0, 0.2),
        # Boundary 1-2 (q1, m1)
        (3, 5, 0.0, 0.0, 0.0),
        (9, 13, 0.0, 0.0, 0.0),
        # Boundary 1-3 (m2, q1) and (m1, q2)
        (0, 5, 0.0, 0.0, 0.0),
        (4, 5, 0.0, 0.0, 0.0),
        (3, 6, 0.0, 0.0, 0.0),
        (9, 14, 0.0, 0.0, 0.0),
        (9, 15, 0.0, 0.0, 0.0),
        (8, 13, 0.0, 0.0, 0.0),
        # Boundary 1-4:
        # (3, 7): M1_N - Q3 -> charge product depends on M1_N (zeroed under shift!)
        (3, 7, float((1.0 / 1.2) * charges[3] * charges[7]), 3.2, 0.15),
        # (4, 6): M2 - Q2 -> charge product depends on M2 (rescaled under shift!)
        (4, 6, float((1.0 / 1.2) * charges[4] * charges[6]), 3.1, 0.18),
        # (9, 16): Q1_C - M3 -> neither atom shifts (preserved bit-for-bit!)
        (9, 16, float((1.0 / 1.2) * charges[9] * charges[16]), 3.3, 0.12),
        # Environment / water exclusions
        (0, 3, 0.0, 0.0, 0.0),
        (3, 4, 0.0, 0.0, 0.0),
        (13, 14, 0.0, 0.0, 0.0),
        (13, 15, 0.0, 0.0, 0.0),
        (15, 16, 0.0, 0.0, 0.0),
        (18, 19, 0.0, 0.0, 0.0),
        (18, 20, 0.0, 0.0, 0.0),
        (18, 21, 0.0, 0.0, 0.0),
        (23, 24, 0.0, 0.0, 0.0),
        (23, 25, 0.0, 0.0, 0.0),
        (24, 25, 0.0, 0.0, 0.0),
    ]
    exc_pairs = np.array([[a, b] for a, b, _, _, _ in exc_pairs_list], dtype=np.int32)
    exc_cp = np.array([cp for _, _, cp, _, _ in exc_pairs_list], dtype=np.float32)
    exc_sigma = np.array([sig for _, _, _, sig, _ in exc_pairs_list], dtype=np.float32)
    exc_eps = np.array([eps for _, _, _, _, eps in exc_pairs_list], dtype=np.float32)

    nbfix_type_pairs = np.array(
        [["CR_A", "CR_B"], ["CT1", "OT"], ["CR_A", "OT"]],
        dtype=str,
    )
    nbfix_type_sigma = np.array([3.6, 3.25, 3.35], dtype=np.float32)
    nbfix_type_epsilon = np.array([1.2, 0.85, 0.55], dtype=np.float32)

    restraint_mask = np.zeros((26,), dtype=bool)
    restraint_mask[[0, 3, 5, 6, 7, 8, 9, 13, 15]] = True
    water_mask = residue_names == "HOH"

    terms = [
        "harmonic_bond",
        "harmonic_angle",
        "periodic_dihedral",
        "rb_dihedral",
        "periodic_improper",
        "urey_bradley",
        "charmm_cmap",
        "distance_constraint",
        "nonbonded_lj_coulomb",
        "nonbonded_exception",
        "nbfix_pair_overrides",
        "water",
    ]
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "charmm", "parser": "synthetic_covalent_fixture"},
        selections={"active_name": "CR2"},
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="charmm36m_covalent_fixture",
        compatibility_report={
            "supported_terms": terms,
            "required_terms": terms,
            "hydrogens_present": True,
            "hydrogen_count": int(np.sum(symbols == "H")),
            "production_force_field": True,
        },
        protocol_metadata={
            "nonbonded": {
                "cutoff": 10.0,
                "electrostatics": "pme" if with_pme else "cutoff",
                "dispersion_correction": False,
            }
        },
    )

    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=atom_names,
        atom_types=atom_types,
        residue_names=residue_names,
        residue_ids=residue_ids,
        chain_ids=chain_ids,
        positions=positions,
        velocities=velocities,
        masses=masses,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        bonds=bonds,
        bond_k=bond_k,
        bond_length=bond_length,
        angles=angles,
        angle_k=angle_k,
        angle_theta=angle_theta,
        dihedrals=dihedrals,
        dihedral_k=dihedral_k,
        dihedral_periodicity=dihedral_periodicity,
        dihedral_phase=dihedral_phase,
        nonbonded_pairs=empty_indices(2),
        ligand_mask=np.isin(np.arange(26), CR2_ACTIVE),
        receptor_mask=~np.isin(np.arange(26), CR2_ACTIVE) & ~water_mask,
        restraint_mask=restraint_mask,
        reference_positions=positions.copy(),
        cell_lengths=BOX.copy() if with_pme else np.asarray([], dtype=np.float32),
        cell_matrix=(
            np.diag(BOX).astype(np.float32) if with_pme else np.asarray([], dtype=np.float32)
        ),
        rb_dihedrals=rb_dihedrals,
        **rb_coeffs,
        constraints=constraints,
        constraint_distance=constraint_distance,
        impropers=impropers,
        improper_k=improper_k,
        improper_periodicity=improper_periodicity,
        improper_phase=improper_phase,
        nonbonded_exception_pairs=exc_pairs,
        nonbonded_exception_charge_product=exc_cp,
        nonbonded_exception_sigma=exc_sigma,
        nonbonded_exception_epsilon=exc_eps,
        water_mask=water_mask,
        charmm_cmap_terms=charmm_cmap_terms,
        charmm_cmap_grid_indices=charmm_cmap_grid_indices,
        charmm_cmap_grids=charmm_cmap_grids,
        urey_bradley_terms=urey_bradley_terms,
        urey_bradley_k=urey_bradley_k,
        urey_bradley_distance=urey_bradley_distance,
        nbfix_type_pairs=nbfix_type_pairs,
        nbfix_type_sigma=nbfix_type_sigma,
        nbfix_type_epsilon=nbfix_type_epsilon,
        molecule_ids=molecule_ids,
    )
    if with_pme:
        prepared = configure_prepared_pme(
            prepared,
            cutoff=10.0,
            alpha=0.28,
            grid_shape=(32, 32, 32),
            interpolation_order=4,
        )
    prepared.validate()
    return prepared


def _build_ethane_system() -> PreparedSystem:
    """Build a non-periodic 8-atom ethane system for QCForceTerm (CH4 capped) tests."""

    # C1(0) bonded to H1(1), H2(2), H3(3) and C2(4)
    # C2(4) bonded to H4(5), H5(6), H6(7)
    # Cutting C1-C2 with active=[0, 1, 2, 3] produces capped CH4!
    positions = np.array(
        [
            [0.000, 0.000, 0.000],     # 0: C1 (Q1)
            [-0.363, 1.028, 0.000],    # 1: H1
            [-0.363, -0.514, 0.890],   # 2: H2
            [-0.363, -0.514, -0.890],  # 3: H3
            [1.530, 0.000, 0.000],     # 4: C2 (M1)
            [1.893, -1.028, 0.000],    # 5: H4 (M2)
            [1.893, 0.514, -0.890],    # 6: H5 (M2)
            [1.893, 0.514, 0.890],     # 7: H6 (M2)
        ],
        dtype=np.float32,
    )
    symbols = np.array(["C", "H", "H", "H", "C", "H", "H", "H"], dtype=str)
    charges = np.array([-0.18, 0.06, 0.06, 0.06, -0.18, 0.06, 0.06, 0.06], dtype=np.float64)
    bonds = np.array([[0, 1], [0, 2], [0, 3], [0, 4], [4, 5], [4, 6], [4, 7]], dtype=np.int32)
    bond_len = np.linalg.norm(positions[bonds[:, 0]] - positions[bonds[:, 1]], axis=1).astype(
        np.float32
    )
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "synthetic", "parser": "ethane_qc_fixture"},
        selections={},
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="synthetic_ethane_ff",
        compatibility_report={
            "supported_terms": ["harmonic_bond", "nonbonded_lj_coulomb"],
            "required_terms": ["harmonic_bond", "nonbonded_lj_coulomb"],
            "hydrogen_count": 6,
        },
    )
    prepared = PreparedSystem(
        metadata=metadata,
        symbols=symbols,
        atom_names=np.array(["C1", "H1", "H2", "H3", "C2", "H4", "H5", "H6"], dtype=str),
        atom_types=np.array(["CT", "HC", "HC", "HC", "CT", "HC", "HC", "HC"], dtype=str),
        residue_names=np.array(["ETH"] * 8, dtype=str),
        residue_ids=np.ones((8,), dtype=np.int32),
        chain_ids=np.array(["A"] * 8, dtype=str),
        positions=positions,
        velocities=np.zeros_like(positions),
        masses=np.array(
            [12.011, 1.008, 1.008, 1.008, 12.011, 1.008, 1.008, 1.008], dtype=np.float32
        ),
        charges=charges,
        sigma=np.full((8,), 3.0, dtype=np.float32),
        epsilon=np.full((8,), 0.2, dtype=np.float32),
        bonds=bonds,
        bond_k=np.full((7,), 2000.0, dtype=np.float32),
        bond_length=bond_len,
        angles=empty_indices(3),
        angle_k=np.asarray([], dtype=np.float32),
        angle_theta=np.asarray([], dtype=np.float32),
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=np.array([True, True, True, True, False, False, False, False]),
        receptor_mask=np.array([False, False, False, False, True, True, True, True]),
        restraint_mask=np.zeros((8,), dtype=bool),
        reference_positions=positions.copy(),
    )
    prepared.validate()
    return prepared


def _smooth_mlip_model(graph: MLIPGraph) -> mx.array:
    """Smooth analytic pairwise plus node-coupled MLX energy model for FD tests."""

    vec = graph.edge_vectors
    dist = mx.sqrt(mx.sum(vec * vec, axis=-1) + 1.0e-8)
    z_src = graph.atomic_numbers[graph.edge_index[0]].astype(mx.float32)
    z_dst = graph.atomic_numbers[graph.edge_index[1]].astype(mx.float32)
    # Cosine cutoff taper smoothly goes to zero at cutoff = 6.0 A.
    rc = 6.0
    taper = 0.5 * (1.0 + mx.cos(np.pi * mx.clip(dist / rc, 0.0, 1.0)))
    r0 = 1.2 + 0.04 * (z_src + z_dst)
    # Smooth centered pair energy plus gentle coordination term (keeps |E| small
    # so even float32 finite differences achieve < 1e-4 precision).
    pair_e = 0.4 * ((1.0 - mx.exp(-0.9 * (dist - r0))) ** 2 - 0.5) * taper
    masked_e = mx.where(graph.edge_mask, pair_e, 0.0)
    coord = mx.zeros((graph.positions.shape[0],), dtype=vec.dtype)
    coord = coord.at[graph.edge_index[0]].add(mx.where(graph.edge_mask, taper, 0.0))
    return 0.5 * mx.sum(masked_e) + 0.02 * mx.sum((coord - 3.0) ** 2)


def _central_fd_forces(
    energy_fn,
    positions: np.ndarray,
    *,
    eps: float = 1.0e-4,
    dtype: mx.Dtype = mx.float64,
) -> np.ndarray:
    """Compute central finite-difference forces ``-dE/dR`` across all atoms."""

    fd = np.zeros_like(positions, dtype=np.float64)
    for atom in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, axis] += eps
            minus[atom, axis] -= eps
            e_plus = float(np.asarray(energy_fn(mx.array(plus, dtype=dtype)), dtype=np.float64))
            e_minus = float(np.asarray(energy_fn(mx.array(minus, dtype=dtype)), dtype=np.float64))
            fd[atom, axis] = -(e_plus - e_minus) / (2.0 * eps)
    return fd


# ---------------------------------------------------------------------------
# 1. strip_covalent_active_region tests
# ---------------------------------------------------------------------------


def test_strip_covalent_multi_cut_detection_charge_shift_and_provenance():
    full = _build_peptide_chromophore_system(with_pme=True)
    orig_charges = np.asarray(full.charges, dtype=np.float64).copy()

    stripped = strip_covalent_active_region(
        full,
        CR2_ACTIVE,
        expected_charge=0,
        link_scale="auto",
        charge_scheme="shift",
    )

    # Input system must remain unmodified.
    np.testing.assert_array_equal(full.charges, orig_charges)

    record = stripped.metadata.protocol_metadata["covalent_mlmm"]
    assert record["schema"] == COVALENT_STRIP_SCHEMA
    assert record["active_indices"] == CR2_ACTIVE.tolist()
    assert record["charge_scheme"] == "shift"
    assert record["active_charge"] == pytest.approx(0.0, abs=1e-12)
    assert record["expected_charge"] == 0
    assert record["real_cutoff"] == pytest.approx(10.0)
    assert len(record["source_arrays_sha256"]) == 64

    # Exact two cut bonds: (5, 3) N-C and (9, 13) C-N.
    link_bonds = record["link_bonds"]
    assert [(b["q1"], b["m1"]) for b in link_bonds] == [(5, 3), (9, 13)]
    assert link_bonds[0]["m2_indices"] == [0, 4]
    assert link_bonds[1]["m2_indices"] == [14, 15]
    assert link_bonds[0]["scale"] == pytest.approx(DEFAULT_LINK_SCALE_FACTORS[("N", "C")])
    assert link_bonds[1]["scale"] == pytest.approx(DEFAULT_LINK_SCALE_FACTORS[("C", "N")])
    assert link_bonds[0]["link_element"] == "H"
    assert link_bonds[0]["original_m1_charge"] == pytest.approx(0.60, abs=1e-12)
    assert link_bonds[1]["original_m1_charge"] == pytest.approx(-0.48, abs=1e-12)

    # Charge shift: M1 zeroed, M2 shifted equally, total charge conserved to FP64 machine precision.
    new_charges = np.asarray(stripped.charges, dtype=np.float64)
    assert new_charges[3] == 0.0
    assert new_charges[13] == 0.0
    assert new_charges[0] == pytest.approx(orig_charges[0] + 0.30, abs=1e-15)
    assert new_charges[4] == pytest.approx(orig_charges[4] + 0.30, abs=1e-15)
    assert new_charges[14] == pytest.approx(orig_charges[14] - 0.24, abs=1e-15)
    assert new_charges[15] == pytest.approx(orig_charges[15] - 0.24, abs=1e-15)
    total_before = float(np.sum(orig_charges, dtype=np.float64))
    total_after = float(np.sum(new_charges, dtype=np.float64))
    assert abs(total_after - total_before) < 1.0e-14

    # Purely internal active terms are stripped while boundary cross-terms stay intact.
    assert record["removed_rows"] == {
        "bonds": 8,
        "angles": 3,
        "dihedrals": 2,
        "rb_dihedrals": 1,
        "impropers": 1,
        "urey_bradley_terms": 1,
        "charmm_cmap_terms": 1,
        "constraints": 2,
    }
    assert record["preserved_boundary_rows"] == {
        "bonds": 2,
        "angles": 8,
        "dihedrals": 4,
        "rb_dihedrals": 1,
        "impropers": 2,
        "urey_bradley_terms": 1,
        "charmm_cmap_terms": 1,
        "constraints": 0,
        "nonbonded_exception_pairs": 11,
    }
    assert len(stripped.bonds) == len(full.bonds) - 8
    assert len(stripped.charmm_cmap_terms) == 1
    assert stripped.charmm_cmap_grids.shape == (1, 4, 4)

    # Restraint mask cleared on active atoms only.
    assert not np.asarray(stripped.restraint_mask)[CR2_ACTIVE].any()
    assert bool(stripped.restraint_mask[0]) and bool(stripped.restraint_mask[3])
    assert bool(stripped.restraint_mask[13]) and bool(stripped.restraint_mask[15])

    # Active-active pairs become zero-parameter exclusions and boundary 1-4 rows stay consistent.
    exc_table = {
        tuple(pair): (float(cp), float(sig), float(eps))
        for pair, cp, sig, eps in zip(
            stripped.nonbonded_exception_pairs.tolist(),
            stripped.nonbonded_exception_charge_product.tolist(),
            stripped.nonbonded_exception_sigma.tolist(),
            stripped.nonbonded_exception_epsilon.tolist(),
            strict=True,
        )
    }
    active_pairs = {
        (int(a), int(b))
        for idx, a in enumerate(CR2_ACTIVE)
        for b in CR2_ACTIVE[idx + 1 :]
    }
    assert len(active_pairs) == 28
    for pair in active_pairs:
        assert exc_table[pair] == (0.0, 0.0, 0.0)
    # Boundary 1-2/1-3 exclusions preserved.
    assert exc_table[(3, 5)] == (0.0, 0.0, 0.0)
    assert exc_table[(9, 13)] == (0.0, 0.0, 0.0)
    assert exc_table[(0, 5)] == (0.0, 0.0, 0.0)
    # Boundary 1-4 (3, 7) had M1_N zeroed -> charge product zeroed, LJ preserved.
    assert exc_table[(3, 7)][0] == 0.0
    assert exc_table[(3, 7)][1] == pytest.approx(3.2)
    assert exc_table[(3, 7)][2] == pytest.approx(0.15)
    # Boundary 1-4 (4, 6) had M2=4 shifted -> charge product rescaled, LJ preserved.
    expected_cp_4_6 = (1.0 / 1.2) * new_charges[4] * new_charges[6]
    assert exc_table[(4, 6)][0] == pytest.approx(expected_cp_4_6, abs=1e-6)
    assert exc_table[(4, 6)][1] == pytest.approx(3.1)
    assert exc_table[(4, 6)][2] == pytest.approx(0.18)
    # Boundary 1-4 (9, 16) untouched -> bit-for-bit original value.
    expected_cp_9_16 = (1.0 / 1.2) * orig_charges[9] * orig_charges[16]
    assert exc_table[(9, 16)][0] == pytest.approx(expected_cp_9_16, abs=1e-6)

    # NBFIX type pairs preserved on the stripped PreparedSystem.
    np.testing.assert_array_equal(stripped.nbfix_type_pairs, full.nbfix_type_pairs)
    np.testing.assert_array_equal(stripped.nbfix_type_sigma, full.nbfix_type_sigma)
    np.testing.assert_array_equal(stripped.nbfix_type_epsilon, full.nbfix_type_epsilon)


def test_strip_covalent_multi_fragment_and_charge_scheme_none():
    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(
        full,
        CR2_PLUS_GLU_ACTIVE,
        expected_charge=0,
        charge_scheme="none",
        link_scale={(5, 3): 0.70, (9, 13): 0.74, (21, 18): 0.723},
    )
    record = stripped.metadata.protocol_metadata["covalent_mlmm"]
    assert [(b["q1"], b["m1"]) for b in record["link_bonds"]] == [(5, 3), (9, 13), (21, 18)]
    assert [b["scale"] for b in record["link_bonds"]] == pytest.approx([0.70, 0.74, 0.723])
    assert record["link_bonds"][2]["m2_indices"] == [19, 20]
    np.testing.assert_array_equal(stripped.charges, full.charges)


def test_strip_covalent_non_periodic_and_cmap_grid_cleanup():
    full = _build_peptide_chromophore_system(with_pme=False)
    # Keep only the purely-internal CMAP row so CMAP becomes empty after stripping.
    only_internal_cmap = replace(
        full,
        charmm_cmap_terms=full.charmm_cmap_terms[:1],
        charmm_cmap_grid_indices=full.charmm_cmap_grid_indices[:1],
    )
    stripped = strip_covalent_active_region(only_internal_cmap, CR2_ACTIVE)
    assert stripped.metadata.protocol_metadata["covalent_mlmm"]["real_cutoff"] is None
    assert stripped.charmm_cmap_terms.shape == (0, 8)
    assert stripped.charmm_cmap_grids.shape == (0, 0, 0)
    assert "charmm_cmap" not in stripped.metadata.compatibility_report["required_terms"]


def test_nbfix_preserved_on_environment_and_excluded_inside_active_runtime(tmp_path):
    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(full, CR2_ACTIVE, expected_charge=0)

    def eval_classical_nb(system: PreparedSystem, subdir: str) -> float:
        out_dir = tmp_path / subdir
        save_prepared_system(system, out_dir)
        artifact = load_prepared_mlx_artifact(out_dir, require_production=True)
        built_system, terms, _ = build_mlx_system_from_artifact(artifact)
        nb = next(term for term in terms if term.name == "nonbonded")
        assert nb.nbfix_type_pairs.shape[0] == 3
        cell = built_system.cell
        mgr = NeighborListManager(cell, cutoff=10.0, skin=1.0)
        nl = mgr.update(built_system.positions)
        energy, _ = nb.energy_forces(built_system.positions, cell, pairs=nl.pairs)
        return float(energy.item())

    base_e = eval_classical_nb(stripped, "base")

    # Perturbing NBFIX on (CR_A, CR_B) which only exists inside active-active must NOT
    # change classical nonbonded energy because every active-active pair is excluded.
    eps_active_only = stripped.nbfix_type_epsilon.copy()
    eps_active_only[0] = 25.0
    perturbed_active = replace(stripped, nbfix_type_epsilon=eps_active_only)
    assert eval_classical_nb(perturbed_active, "active_nbfix") == pytest.approx(base_e, abs=1e-5)

    # Perturbing NBFIX on (CR_A, OT) (active-env) or (CT1, OT) (env-env) MUST change energy.
    eps_env = stripped.nbfix_type_epsilon.copy()
    eps_env[1] = 8.0
    perturbed_env = replace(stripped, nbfix_type_epsilon=eps_env)
    assert abs(eval_classical_nb(perturbed_env, "env_nbfix") - base_e) > 1.0e-3


def test_strip_covalent_fail_closed_boundary_invariants():
    full = _build_peptide_chromophore_system(with_pme=True)

    # 1. Cutting an X-H bond (m1 is H): omit H atom 11 from CR2_ACTIVE so (5, 11) is cut.
    with pytest.raises(SoluteStripError, match="hydrogen"):
        strip_covalent_active_region(full, [5, 6, 7, 8, 9, 10, 12])

    # 2. Cutting an H-X bond (q1 is H): put M1=3 and H=11 with active=[11, 6, ...] ->
    # simpler: add a heavy atom 26? Even cleaner: swap symbol of q1=5 to H.
    bad_q1_h = replace(full, symbols=np.where(np.arange(26) == 5, "H", full.symbols))
    with pytest.raises(SoluteStripError, match="hydrogen"):
        strip_covalent_active_region(bad_q1_h, CR2_ACTIVE)

    # 3. Single m1 bonded to TWO q1 atoms: add bond (6, 3) so M1=3 binds both Q1=5 and Q1=6.
    extra_bonds = np.vstack([full.bonds, np.array([[6, 3]], dtype=np.int32)])
    extra_k = np.concatenate([full.bond_k, np.array([2000.0], dtype=np.float32)])
    extra_l = np.concatenate([full.bond_length, np.array([1.5], dtype=np.float32)])
    double_m1 = replace(full, bonds=extra_bonds, bond_k=extra_k, bond_length=extra_l)
    with pytest.raises(SoluteStripError, match="bonded to multiple active atoms"):
        strip_covalent_active_region(double_m1, CR2_ACTIVE)

    # 4. m1 has NO environment neighbor m2: include atoms 0, 1, 2, 3 in active so O(4) is
    # terminal M1 with no m2 neighbor.
    with pytest.raises(SoluteStripError, match="no environment neighbor m2"):
        strip_covalent_active_region(full, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12])

    # 5. Breaking a 3-membered ring: add bond (5, 4) forming 3-ring 3-4-5!
    ring3_bonds = np.vstack([full.bonds, np.array([[5, 4]], dtype=np.int32)])
    ring3 = replace(full, bonds=ring3_bonds, bond_k=extra_k, bond_length=extra_l)
    with pytest.raises(SoluteStripError, match="3-membered ring"):
        strip_covalent_active_region(ring3, CR2_ACTIVE)

    # 6. Breaking a 4-membered ring: add bond (6, 4) forming 4-ring 3-4-6-5!
    ring4_bonds = np.vstack([full.bonds, np.array([[6, 4]], dtype=np.int32)])
    ring4 = replace(full, bonds=ring4_bonds, bond_k=extra_k, bond_length=extra_l)
    with pytest.raises(SoluteStripError, match="4-membered ring"):
        strip_covalent_active_region(ring4, CR2_ACTIVE)

    # 7. Disconnected dangling single active atom: select only atom [3] (cut from 0, 4, 5).
    with pytest.raises(SoluteStripError, match="dangling single atom"):
        strip_covalent_active_region(full, [3])

    # 8. Charge mismatch against expected_charge.
    with pytest.raises(SoluteStripError, match="active region charge must be 1 e"):
        strip_covalent_active_region(full, CR2_ACTIVE, expected_charge=1)

    # 9. Disallowed element in active region or link_element.
    with pytest.raises(SoluteStripError, match="does not support elements"):
        strip_covalent_active_region(full, CR2_ACTIVE, allowed_elements={"C", "N", "H"})
    with pytest.raises(SoluteStripError, match="link_element"):
        strip_covalent_active_region(
            full,
            CR2_ACTIVE,
            allowed_elements={"C", "N", "O", "H"},
            link_element="F",
            link_scale=0.72,
        )

    # 10. Rejected arrays (nbfix_pairs, gbsa_radius) and invalid link_scale / charge_scheme.
    bad_nbfix = replace(
        full,
        nbfix_pairs=np.array([[0, 23]], dtype=np.int32),
        nbfix_sigma=np.array([3.2], dtype=np.float32),
        nbfix_epsilon=np.array([0.5], dtype=np.float32),
    )
    with pytest.raises(SoluteStripError, match="nbfix_pairs"):
        strip_covalent_active_region(bad_nbfix, CR2_ACTIVE)

    with pytest.raises(SoluteStripError, match="charge_scheme"):
        strip_covalent_active_region(full, CR2_ACTIVE, charge_scheme="invalid")

    with pytest.raises(SoluteStripError, match="strictly in \\(0, 1\\)"):
        strip_covalent_active_region(full, CR2_ACTIVE, link_scale=1.0)

    with pytest.raises(SoluteStripError, match="missing cut bond"):
        strip_covalent_active_region(full, CR2_ACTIVE, link_scale={(5, 3): 0.72})

    with pytest.raises(SoluteStripError, match="not cut bonds"):
        strip_covalent_active_region(
            full, CR2_ACTIVE, link_scale={(5, 3): 0.72, (9, 13): 0.75, (0, 3): 0.72}
        )

    # 11. Two M1 atoms bonded only to each other leave no valid M2 under shift.
    # Replace Res 1 and Res 3 bonds so M1_N(3) and M1_C(13) bond only to Q1 and each other.
    keep_bond = ~np.isin(full.bonds, [3, 13]).any(axis=1)
    m1_pair_bonds = np.vstack(
        [
            full.bonds[keep_bond],
            np.array([[3, 5], [9, 13], [3, 13]], dtype=np.int32),
        ]
    )
    m1_pair_k = np.full((m1_pair_bonds.shape[0],), 2500.0, dtype=np.float32)
    m1_pair_l = np.full((m1_pair_bonds.shape[0],), 1.5, dtype=np.float32)
    m1_pair_sys = replace(full, bonds=m1_pair_bonds, bond_k=m1_pair_k, bond_length=m1_pair_l)
    with pytest.raises(SoluteStripError, match="no non-boundary environment neighbor m2"):
        strip_covalent_active_region(m1_pair_sys, CR2_ACTIVE, charge_scheme="shift")

    # 12. Non-neutral PME total charge fails closed under reject_non_neutral.
    non_neutral_q = np.asarray(full.charges, dtype=np.float64).copy()
    non_neutral_q[0] += 0.5
    with pytest.raises(SoluteStripError, match="exceeds PME tolerance"):
        strip_covalent_active_region(replace(full, charges=non_neutral_q), CR2_ACTIVE)


# ---------------------------------------------------------------------------
# 2. LinkAtomSpec, project_link_atoms, project_link_forces tests
# ---------------------------------------------------------------------------


def test_project_link_atoms_and_forces_match_autograd_exactly():
    rng = np.random.default_rng(17)
    n_atoms = 12
    positions = mx.array(rng.uniform(1.0, 29.0, size=(n_atoms, 3)), dtype=mx.float32)
    active = np.array([2, 5, 7, 9], dtype=np.int64)
    # Include two link atoms sharing the same Q1 (atom 2) plus a third on atom 9.
    specs = (
        LinkAtomSpec(q1_local=0, q1_global=2, m1_global=0, scale=0.723),
        LinkAtomSpec(q1_local=0, q1_global=2, m1_global=1, scale=0.692),
        LinkAtomSpec(q1_local=3, q1_global=9, m1_global=11, scale=0.747),
    )
    cell = Cell.orthorhombic([30.0, 30.0, 30.0])

    # Differentiable scalar function of the projected cluster coordinates.
    weights = mx.array(rng.normal(size=(7, 3)), dtype=mx.float32)

    def cluster_energy(r_qm: mx.array) -> mx.array:
        diffs = r_qm[:, None, :] - r_qm[None, :, :]
        return 0.25 * mx.sum(diffs * diffs) + mx.sum(weights * r_qm)

    def full_energy(pos: mx.array) -> mx.array:
        return cluster_energy(project_link_atoms(pos, active, specs, cell=cell))

    r_qm = project_link_atoms(positions, active, specs, cell=cell)
    assert r_qm.shape == (7, 3)

    _, qm_grad = mx.value_and_grad(cluster_energy)(r_qm)
    qm_forces = -qm_grad
    projected_forces = project_link_forces(qm_forces, active, specs, n_atoms)
    autograd_forces = -mx.grad(full_energy)(positions)

    np.testing.assert_allclose(
        np.asarray(projected_forces, dtype=np.float64),
        np.asarray(autograd_forces, dtype=np.float64),
        atol=1.0e-5,
    )
    # Exact translational invariance / force-sum conservation.
    np.testing.assert_allclose(
        np.sum(np.asarray(projected_forces, dtype=np.float64), axis=0),
        np.sum(np.asarray(qm_forces, dtype=np.float64), axis=0),
        atol=1.0e-5,
    )
    # Atoms outside active | m1 receive identically zero force.
    unaffected = [idx for idx in range(n_atoms) if idx not in {2, 5, 7, 9, 0, 1, 11}]
    assert np.all(np.asarray(projected_forces)[unaffected] == 0.0)


@pytest.mark.parametrize("copy", [(0, 0, 0), (-1, 2, 0)], ids=["same-cell", "other-copy"])
@pytest.mark.parametrize("tilt", [0, 10, -10])
def test_float64_links_and_bonds_do_not_depend_on_the_cell_vectors(tilt, copy):
    # One cube with edge 8. The second row may contain any number of copies of the first.
    rows = np.array([[8.0, 0.0, 0.0], [8.0 * tilt, 8.0, 0.0], [0.0, 0.0, 8.0]])
    cell = Cell(rows)
    bond = np.array([0.125, 1.5, 0.0])
    positions = mx.array(np.stack([np.zeros(3), bond + np.array(copy) @ rows]), dtype=mx.float64)
    spec = LinkAtomSpec(q1_local=0, q1_global=0, m1_global=1, scale=0.7)

    def energy(moved: mx.array) -> mx.array:
        cluster = project_link_atoms(moved, [0], [spec], cell=cell)
        link = cluster[1] - cluster[0]
        return 0.5 * mx.sum(link * link)

    value, gradient = mx.value_and_grad(energy)(positions)
    assert value.dtype == mx.float64
    assert float(value.item()) == pytest.approx(0.555078125, rel=1.0e-14)
    cluster = np.asarray(project_link_atoms(positions, [0], [spec], cell=cell))
    link = 0.7 * bond
    np.testing.assert_allclose(cluster[1] - cluster[0], link, atol=1.0e-14)
    # The force on the link acts on both ends of the bond by the chain rule.
    expected = np.stack([0.7 * link, -0.7 * link])
    np.testing.assert_allclose(-np.asarray(gradient), expected, atol=1.0e-13)
    projected = project_link_forces(mx.array(np.stack([link, -link])), [0], [spec], 2)
    np.testing.assert_allclose(np.asarray(projected), expected, atol=1.0e-13)

    bonded = np.asarray(project_link_atoms(positions, [0, 1], [], cell=cell, active_bonds=[(0, 1)]))
    np.testing.assert_allclose(bonded[1] - bonded[0], bond, atol=1.0e-13)

    # A move of 1e-11 is far below single precision at this distance and still reaches the link.
    step = np.array([[0.0, 0.0, 0.0], [0.0, 1.0e-11, 0.0]])
    moved = np.asarray(project_link_atoms(positions + mx.array(step), [0], [spec], cell=cell))
    assert moved[1, 1] - cluster[1, 1] == pytest.approx(0.7e-11, rel=2.0e-3)


def test_link_atom_spec_validation():
    with pytest.raises(ValueError, match="distinct"):
        LinkAtomSpec(q1_local=0, q1_global=3, m1_global=3, scale=0.7)
    with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
        LinkAtomSpec(q1_local=0, q1_global=3, m1_global=4, scale=1.2)
    with pytest.raises(ValueError, match="does not match element"):
        LinkAtomSpec(q1_local=0, q1_global=3, m1_global=4, scale=0.7, element="H", atomic_number=6)


# ---------------------------------------------------------------------------
# 3. CovalentMLMMForceTerm tests: FD parity, PBC invariance, composability
# ---------------------------------------------------------------------------


def test_covalent_mlmm_mlip_finite_difference_forces_and_weights():
    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(
        full,
        CR2_ACTIVE,
        expected_charge=0,
        link_scale={(5, 3): 0.70, (9, 13): 0.75},
    )
    record = stripped.metadata.protocol_metadata["covalent_mlmm"]
    z_map = {"H": 1, "C": 6, "N": 7, "O": 8}
    qm_z = [z_map[str(full.symbols[i])] for i in CR2_ACTIVE] + [1, 1]
    mlip_term = MLIPForceTerm(_smooth_mlip_model, qm_z, cutoff=6.0, periodic=False)
    term = CovalentMLMMForceTerm.from_prepared(stripped, mlip_term)

    assert term.uses_neighbor_list is False
    assert term.supports_compile is False
    assert term.supports_virial is False
    assert term.supports_npt is False
    assert term._neighbor_tile_diagnostic_policy == "ignore"
    assert len(term.link_specs) == 2

    cell = Cell.orthorhombic(BOX)
    pos_np = np.asarray(stripped.positions, dtype=np.float64)
    pos_mx = mx.array(pos_np, dtype=mx.float32)

    energy, forces = term.energy_forces(pos_mx, cell=cell)
    assert float(term.potential_energy(pos_mx, cell=cell).item()) == pytest.approx(
        float(energy.item()), abs=1e-6
    )

    # Central finite difference check across ALL 26 atoms to < 1e-4 using the
    # optimal float32 central-difference step h ~ eps_mach^(1/3).
    fd_forces = _central_fd_forces(
        lambda r: term.potential_energy(r, cell=cell),
        pos_np,
        eps=5.0e-3,
        dtype=mx.float32,
    )
    analytic = np.asarray(forces, dtype=np.float64)
    np.testing.assert_allclose(analytic, fd_forces, atol=1.0e-4, rtol=1.0e-4)

    # Verify exact (1 - g) and g chain-rule decomposition on Q1 and M1 directly!
    r_qm = term.project_positions(pos_mx, cell=cell)
    _, raw_qm_forces = mlip_term.energy_forces(r_qm, cell=None)
    raw_np = np.asarray(raw_qm_forces, dtype=np.float64)
    g0 = record["link_bonds"][0]["scale"]  # 0.70 on (5, 3)
    g1 = record["link_bonds"][1]["scale"]  # 0.75 on (9, 13)
    np.testing.assert_allclose(analytic[3], g0 * raw_np[8], atol=1e-5)
    np.testing.assert_allclose(analytic[5], raw_np[0] + (1.0 - g0) * raw_np[8], atol=1e-5)
    np.testing.assert_allclose(analytic[13], g1 * raw_np[9], atol=1e-5)
    np.testing.assert_allclose(analytic[9], raw_np[4] + (1.0 - g1) * raw_np[9], atol=1e-5)
    # Non-active and non-M1 atoms must be identically zero.
    zero_atoms = [i for i in range(26) if i not in set(CR2_ACTIVE.tolist()) | {3, 13}]
    assert np.all(analytic[zero_atoms] == 0.0)
    # Non-trivial force magnitude on M1 hosts proves link-atom coupling is active.
    assert np.linalg.norm(analytic[3]) > 0.05
    assert np.linalg.norm(analytic[13]) > 0.05


@pytest.mark.parametrize(
    "shift",
    [
        np.array([15.2, 0.0, 0.0]),
        np.array([0.0, 16.5, 0.0]),
        np.array([14.8, 16.2, 15.1]),
    ],
    ids=["face-x", "face-y", "corner-xyz"],
)
def test_covalent_mlmm_periodic_boundary_crossing_invariance(shift):
    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(full, CR2_PLUS_GLU_ACTIVE, expected_charge=0)
    z_map = {"H": 1, "C": 6, "N": 7, "O": 8}
    qm_z = [z_map[str(full.symbols[i])] for i in CR2_PLUS_GLU_ACTIVE] + [1, 1, 1]
    mlip_term = MLIPForceTerm(_smooth_mlip_model, qm_z, cutoff=6.0, periodic=False)
    term = CovalentMLMMForceTerm.from_prepared(stripped, mlip_term)

    cell = Cell.orthorhombic(BOX)
    # Use binary-exact FP32 coordinates so periodic box translations have zero input quantization.
    base_pos = np.round(np.asarray(stripped.positions, dtype=np.float64) * 2.0**16) / 2.0**16
    base_e, base_f = term.energy_forces(mx.array(base_pos, dtype=mx.float32), cell=cell)

    # Translate whole system across box boundary and wrap into [0, L), splitting both
    # active fragments and the (Q1, M1) covalent junctions across walls.
    wrapped = np.mod(base_pos + shift[None, :], BOX.astype(np.float64))
    assert np.ptp(wrapped[CR2_PLUS_GLU_ACTIVE], axis=0).max() > 0.5 * float(BOX[0])

    moved_e, moved_f = term.energy_forces(mx.array(wrapped, dtype=mx.float32), cell=cell)
    assert float(moved_e.item()) == pytest.approx(float(base_e.item()), abs=1.0e-4)
    np.testing.assert_allclose(
        np.asarray(moved_f, dtype=np.float64),
        np.asarray(base_f, dtype=np.float64),
        atol=1.0e-4,
    )

    # Random per-atom integer lattice shifts must give bit-for-bit identical energy and forces.
    rng = np.random.default_rng(42)
    lattice_shifts = rng.integers(-2, 3, size=base_pos.shape) * BOX.astype(np.float64)
    shifted_e, shifted_f = term.energy_forces(
        mx.array(base_pos + lattice_shifts, dtype=mx.float32), cell=cell
    )
    assert float(shifted_e.item()) == float(base_e.item())
    np.testing.assert_array_equal(np.asarray(shifted_f), np.asarray(base_f))


def test_covalent_mlmm_qc_force_term_fd_and_unit_conversion():
    ethane = _build_ethane_system()
    stripped = strip_covalent_active_region(
        ethane,
        active_indices=[0, 1, 2, 3],
        expected_charge=0,
        link_scale=0.723,
    )
    # Active [C1, H1, H2, H3] + link H => CH4!
    qc_kj_ang = QCForceTerm(
        ["C", "H", "H", "H", "H"],
        "sto-3g",
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    qc_ha_bohr = QCForceTerm(
        ["C", "H", "H", "H", "H"],
        "sto-3g",
        unit="bohr",
        energy_unit="hartree",
    )
    term_kj = CovalentMLMMForceTerm.from_prepared(stripped, qc_kj_ang)
    term_au = CovalentMLMMForceTerm.from_prepared(stripped, qc_ha_bohr)

    # Perturb slightly off equilibrium so all gradients on C1, H1..H3, and M1=C2 are nonzero.
    pos_f64 = np.asarray(stripped.positions, dtype=np.float64).copy()
    pos_f64[4, 0] += 0.12
    pos_f64[1, 1] += 0.05
    pos_f64[2, 2] -= 0.04
    pos_mx = mx.array(pos_f64, dtype=mx.float64)

    e_kj, f_kj = term_kj.energy_forces(pos_mx, cell=None)
    e_au, f_au = term_au.energy_forces(pos_mx, cell=None)

    # Hartree/Bohr QCForceTerm must auto-convert to exact kJ/mol and kJ/mol/A parity!
    assert float(e_au.item()) == pytest.approx(float(e_kj.item()), rel=1e-12, abs=1e-9)
    np.testing.assert_allclose(
        np.asarray(f_au, dtype=np.float64),
        np.asarray(f_kj, dtype=np.float64),
        rtol=1e-10,
        atol=1e-8,
    )

    # Central finite-difference verification across ALL 8 atoms in FP64!
    fd = _central_fd_forces(
        lambda r: term_au.potential_energy(r, cell=None),
        pos_f64,
        eps=1.0e-4,
        dtype=mx.float64,
    )
    analytic = np.asarray(f_au, dtype=np.float64)
    np.testing.assert_allclose(analytic, fd, atol=1.0e-4, rtol=1.0e-5)
    # Nonzero forces on active atoms and M1=C2(4), identically zero on M2 hydrogens 5, 6, 7.
    assert np.linalg.norm(analytic[0]) > 5.0
    assert np.linalg.norm(analytic[4]) > 5.0
    assert np.all(analytic[5:] == 0.0)


def test_covalent_mlmm_composable_with_callable_and_aceff_and_artifact(tmp_path):
    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(full, CR2_ACTIVE, expected_charge=0)
    save_prepared_system(stripped, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)

    # 1. Raw callable (qm_positions, atomic_numbers) -> (energy, forces).
    def raw_callable(qm_pos: mx.array, atomic_numbers: mx.array) -> tuple[mx.array, mx.array]:
        def fn(pos: mx.array) -> mx.array:
            z = atomic_numbers.astype(pos.dtype)
            d = pos[:, None, :] - pos[None, :, :]
            r2 = mx.sum(d * d, axis=-1)
            return 0.1 * mx.sum((z[:, None] + z[None, :]) * r2)

        val, grad = mx.value_and_grad(fn)(qm_pos)
        return val, -grad

    term_prep = CovalentMLMMForceTerm.from_prepared(stripped, raw_callable)
    term_art = CovalentMLMMForceTerm.from_artifact(artifact, raw_callable)
    cell = Cell.orthorhombic(BOX)
    pos = mx.array(stripped.positions, dtype=mx.float32)
    e1, f1 = term_prep.energy_forces(pos, cell=cell)
    e2, f2 = term_art.energy_forces(pos, cell=cell)
    assert float(e1.item()) == pytest.approx(float(e2.item()), abs=1e-6)
    np.testing.assert_allclose(np.asarray(f1), np.asarray(f2), atol=1e-6)

    # 2. AceFFForceTerm with synthetic weights (auto eV -> kJ/mol conversion!).
    raw_cfg, state = make_synthetic_tensornet2_fixture(seed=7, coulomb_cutoff=None)
    cfg = TensorNet2Config.from_mapping(raw_cfg)
    weights = TensorNet2Weights.from_state_dict(
        {k: mx.array(np.asarray(v, np.float32)) for k, v in state.items()}, cfg
    )
    z_map = {"H": 1, "C": 6, "N": 7, "O": 8}
    qm_z = np.array([z_map[str(full.symbols[i])] for i in CR2_ACTIVE] + [1, 1], dtype=np.int32)
    aceff = AceFFForceTerm(weights, cfg, qm_z, coulomb_cutoff=None, remove_ref_energy=True)
    term_aceff = CovalentMLMMForceTerm.from_artifact(artifact, aceff)
    assert term_aceff.energy_scale == pytest.approx(EV_TO_KJ_MOL_CODATA)

    e_aceff, f_aceff = term_aceff.energy_forces(pos, cell=cell)
    raw_e, _ = aceff.energy_forces(term_aceff.project_positions(pos, cell=cell), cell=None)
    assert float(e_aceff.item()) == pytest.approx(
        EV_TO_KJ_MOL_CODATA * float(raw_e.item()), rel=1e-6, abs=1e-4
    )
    assert np.all(np.isfinite(np.asarray(f_aceff)))

    # 3. Fail-closed checks on unstripped system and mismatched active terms.
    with pytest.raises(ValueError, match="no covalent ML/MM stripping record"):
        CovalentMLMMForceTerm.from_prepared(full, raw_callable)
    with pytest.raises(ValueError, match="periodic=False"):
        bad_mlip = MLIPForceTerm(_smooth_mlip_model, qm_z, cutoff=6.0, periodic=True)
        CovalentMLMMForceTerm.from_prepared(stripped, bad_mlip)
    with pytest.raises(ValueError, match="expects 5 atoms"):
        wrong_size = MLIPForceTerm(_smooth_mlip_model, [6, 1, 1, 1, 1], cutoff=6.0, periodic=False)
        CovalentMLMMForceTerm.from_prepared(stripped, wrong_size)
    with pytest.raises(ValueError, match="atomic numbers do not match"):
        wrong_z = MLIPForceTerm(_smooth_mlip_model, [6] * len(qm_z), cutoff=6.0, periodic=False)
        CovalentMLMMForceTerm.from_prepared(stripped, wrong_z)


def test_covalent_mlmm_aceff_energy_scale_and_validation(tmp_path):
    from mlx_atomistic.mlmm import _resolve_active_term_adapter

    full = _build_peptide_chromophore_system(with_pme=True)
    stripped = strip_covalent_active_region(full, CR2_ACTIVE, expected_charge=0)
    save_prepared_system(stripped, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    cell = Cell.orthorhombic(BOX)
    pos = mx.array(stripped.positions, dtype=mx.float32)

    raw_cfg, state = make_synthetic_tensornet2_fixture(seed=7, coulomb_cutoff=None)
    cfg = TensorNet2Config.from_mapping(raw_cfg)
    weights = TensorNet2Weights.from_state_dict(
        {k: mx.array(np.asarray(v, np.float32)) for k, v in state.items()}, cfg
    )
    z_map = {"H": 1, "C": 6, "N": 7, "O": 8}
    qm_z = np.array([z_map[str(full.symbols[i])] for i in CR2_ACTIVE] + [1, 1], dtype=np.int32)

    kcal_scale = EV_TO_KJ_MOL_CODATA / 4.184
    aceff_ev = AceFFForceTerm(
        weights, cfg, qm_z, coulomb_cutoff=None, remove_ref_energy=True, energy_scale=1.0
    )
    aceff_kcal = AceFFForceTerm(
        weights, cfg, qm_z, coulomb_cutoff=None, remove_ref_energy=True, energy_scale=kcal_scale
    )
    aceff_kj = AceFFForceTerm(
        weights,
        cfg,
        qm_z,
        coulomb_cutoff=None,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )

    term_ev = CovalentMLMMForceTerm.from_artifact(artifact, aceff_ev)
    term_kcal = CovalentMLMMForceTerm.from_artifact(artifact, aceff_kcal)
    term_kj = CovalentMLMMForceTerm.from_artifact(artifact, aceff_kj)
    assert term_ev.energy_scale == pytest.approx(EV_TO_KJ_MOL_CODATA)
    assert term_kcal.energy_scale == pytest.approx(4.184)
    assert term_kj.energy_scale == pytest.approx(1.0)

    e_ev, f_ev = term_ev.energy_forces(pos, cell=cell)
    e_kcal, f_kcal = term_kcal.energy_forces(pos, cell=cell)
    raw_kcal_e, raw_kcal_f = aceff_kcal.energy_forces(
        term_kcal.project_positions(pos, cell=cell), cell=None
    )
    assert float(e_kcal.item()) == pytest.approx(
        4.184 * float(raw_kcal_e.item()), rel=1e-6, abs=1e-4
    )
    assert float(e_kcal.item()) == pytest.approx(float(e_ev.item()), rel=1e-5, abs=1e-3)
    np.testing.assert_allclose(np.asarray(f_kcal), np.asarray(f_ev), rtol=1e-4, atol=1e-3)
    assert float(np.max(np.abs(np.asarray(raw_kcal_f)))) > 0.0

    # Explicit caller energy_scale continues to override auto scaling.
    term_override = CovalentMLMMForceTerm.from_artifact(artifact, aceff_kcal, energy_scale=2.5)
    assert term_override.energy_scale == pytest.approx(2.5)
    e_override, _ = term_override.energy_forces(pos, cell=cell)
    assert float(e_override.item()) == pytest.approx(
        2.5 * float(raw_kcal_e.item()), rel=1e-6, abs=1e-4
    )

    for bad_scale in (True, False, 0.0, -1.0, float("nan"), float("inf"), np.complex128(1.0)):
        aceff_kcal.energy_scale = bad_scale
        with pytest.raises(ValueError, match="AceFFForceTerm\\.energy_scale"):
            CovalentMLMMForceTerm.from_artifact(artifact, aceff_kcal)
        with pytest.raises(ValueError, match="AceFFForceTerm\\.energy_scale"):
            _resolve_active_term_adapter(
                aceff_kcal,
                n_qm=len(qm_z),
                qm_atomic_numbers=qm_z,
                sys_to_angstrom=1.0,
            )


# ---------------------------------------------------------------------------
# 4. End-to-end hybrid classical + CovalentMLMMForceTerm CPU MD (NVT & NVE)
# ---------------------------------------------------------------------------


def test_covalent_mlmm_cpu_nvt_and_nve_energy_conservation(tmp_path):
    # Remove water constraints for clean unconstrained NVE energy conservation check,
    # keeping all bonded, boundary cross-terms, CMAP, UB, NBFIX, and PME active!
    full = _build_peptide_chromophore_system(with_pme=True)
    report = dict(full.metadata.compatibility_report)
    for key in ("supported_terms", "required_terms"):
        report[key] = [t for t in report[key] if t != "distance_constraint"]
    unconstrained = replace(
        full,
        metadata=replace(full.metadata, compatibility_report=report),
        constraints=empty_indices(2),
        constraint_distance=np.asarray([], dtype=np.float32),
    )
    stripped = strip_covalent_active_region(unconstrained, CR2_ACTIVE, expected_charge=0)
    save_prepared_system(stripped, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    built_system, classical_terms, constraints = build_mlx_system_from_artifact(artifact)
    assert constraints is None

    z_map = {"H": 1, "C": 6, "N": 7, "O": 8}
    qm_z = [z_map[str(full.symbols[i])] for i in CR2_ACTIVE] + [1, 1]
    mlip_term = MLIPForceTerm(_smooth_mlip_model, qm_z, cutoff=6.0, periodic=False)
    covalent_term = CovalentMLMMForceTerm.from_artifact(artifact, mlip_term)
    force_terms = [*classical_terms, covalent_term]

    cell = built_system.cell
    units = MDUnitSystem()
    nbr_mgr = NeighborListManager(cell, cutoff=10.0, skin=1.5)

    # 1. Short NVT thermalization (15 steps at 200 K).
    nvt = simulate_nvt(
        built_system.positions,
        built_system.velocities,
        masses=built_system.masses,
        force_terms=force_terms,
        thermostat=LangevinThermostat(temperature=200.0, friction=1.0, seed=11),
        config=SimulationConfig(
            dt=0.0005,
            steps=15,
            sample_interval=5,
            kinetic_energy_scale=units.kinetic_energy_scale,
            force_to_acceleration_scale=units.force_to_acceleration_scale,
            boltzmann_constant=units.boltzmann_constant,
        ),
        cell=cell,
        neighbor_manager=nbr_mgr,
    )
    assert np.all(np.isfinite(np.asarray(nvt.final_state.positions)))
    assert np.all(np.isfinite(np.asarray(nvt.potential_energy)))
    assert np.all(np.isfinite(np.asarray(nvt.temperature)))
    assert float(np.asarray(nvt.temperature)[-1]) > 0.0

    # 2. Short NVE trajectory starting from the NVT final state (30 steps, dt = 0.00025 ps).
    nve = simulate_nve(
        nvt.final_state.positions,
        nvt.final_state.velocities,
        masses=built_system.masses,
        force_terms=force_terms,
        config=SimulationConfig(
            dt=0.00025,
            steps=30,
            sample_interval=5,
            kinetic_energy_scale=units.kinetic_energy_scale,
            force_to_acceleration_scale=units.force_to_acceleration_scale,
            boltzmann_constant=units.boltzmann_constant,
        ),
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=10.0, skin=1.5),
    )
    total_e = np.asarray(nve.total_energy, dtype=np.float64)
    assert np.all(np.isfinite(total_e))
    # Energy drift over 30 NVE steps must be very small (conservative boundary forces).
    max_drift = float(np.max(np.abs(total_e - total_e[0])))
    scale = max(1.0, float(np.max(np.abs(np.asarray(nve.kinetic_energy, dtype=np.float64)))))
    assert max_drift / scale < 5.0e-3


def test_covalent_mlmm_triclinic_fp64_finite_difference_and_pbc():
    full = _build_peptide_chromophore_system(with_pme=False)
    stripped = strip_covalent_active_region(full, CR2_ACTIVE, expected_charge=0)

    def fp64_energy_forces(qm_pos: mx.array, atomic_numbers: mx.array) -> tuple[mx.array, mx.array]:
        def fn(pos: mx.array) -> mx.array:
            z = atomic_numbers.astype(mx.float64)
            diff = pos[:, None, :] - pos[None, :, :]
            r = mx.sqrt(mx.sum(diff * diff, axis=-1) + 1.0e-6)
            return 0.05 * mx.sum((z[:, None] + z[None, :]) * (r - 1.5) ** 2)

        val, grad = mx.value_and_grad(fn)(qm_pos)
        return val, -grad

    term = CovalentMLMMForceTerm.from_prepared(stripped, fp64_energy_forces)
    triclinic_matrix = np.array(
        [[30.0, 0.0, 0.0], [4.5, 29.0, 0.0], [2.0, 3.0, 28.5]], dtype=np.float32
    )
    cell = Cell.triclinic(triclinic_matrix)
    pos_f64 = np.asarray(stripped.positions, dtype=np.float64)
    energy, forces = term.energy_forces(mx.array(pos_f64, dtype=mx.float64), cell=cell)
    fd = _central_fd_forces(
        lambda r: term.potential_energy(r, cell=cell),
        pos_f64,
        eps=1.0e-5,
        dtype=mx.float64,
    )
    np.testing.assert_allclose(np.asarray(forces, dtype=np.float64), fd, atol=1.0e-7, rtol=1.0e-7)

    # Shifting atoms by integer triclinic lattice vectors leaves energy and forces invariant.
    rng = np.random.default_rng(99)
    n_shifts = rng.integers(-2, 3, size=(pos_f64.shape[0], 3))
    shifted_pos = pos_f64 + n_shifts @ triclinic_matrix.astype(np.float64)
    shifted_e, shifted_f = term.energy_forces(mx.array(shifted_pos, dtype=mx.float64), cell=cell)
    assert float(shifted_e.item()) == pytest.approx(float(energy.item()), abs=1.0e-11)
    np.testing.assert_allclose(
        np.asarray(shifted_f, dtype=np.float64),
        np.asarray(forces, dtype=np.float64),
        atol=1.0e-11,
    )

    # So does another choice of vectors for the same lattice.
    index = np.array([[1, 0, 0], [6, 1, 0], [-5, -4, 1]], dtype=np.float32)
    sheared_e, sheared_f = term.energy_forces(
        mx.array(shifted_pos, dtype=mx.float64), cell=Cell.triclinic(index @ triclinic_matrix)
    )
    assert float(sheared_e.item()) == pytest.approx(float(energy.item()), abs=1.0e-11)
    np.testing.assert_allclose(
        np.asarray(sheared_f, dtype=np.float64),
        np.asarray(forces, dtype=np.float64),
        atol=1.0e-11,
    )


def test_end_to_end_prepare_pdb_to_covalent_mlmm(tmp_path):
    """Chain zero-OpenMM prepare_pdb -> strip_covalent_active_region -> CovalentMLMMForceTerm."""

    from mlx_atomistic.prep.builder import prepare_pdb

    # Minimal 3-residue ALA-GLY-ALA peptide with backbone heavy atoms.
    pdb_text = "\n".join(
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ALA A   1       1.986  -0.773  -1.209  1.00 20.00           C",
            "ATOM      6  N   GLY A   2       3.326   1.545   0.000  1.00 20.00           N",
            "ATOM      7  CA  GLY A   2       4.000   2.838   0.000  1.00 20.00           C",
            "ATOM      8  C   GLY A   2       5.510   2.670   0.000  1.00 20.00           C",
            "ATOM      9  O   GLY A   2       6.030   1.550   0.000  1.00 20.00           O",
            "ATOM     10  N   ALA A   3       6.210   3.800   0.000  1.00 20.00           N",
            "ATOM     11  CA  ALA A   3       7.665   3.830   0.000  1.00 20.00           C",
            "ATOM     12  C   ALA A   3       8.215   5.250   0.000  1.00 20.00           C",
            "ATOM     13  O   ALA A   3       7.460   6.220   0.000  1.00 20.00           O",
            "ATOM     14  CB  ALA A   3       8.190   3.060  -1.210  1.00 20.00           C",
            "TER",
            "END",
        ]
    )
    pdb_file = tmp_path / "tripeptide.pdb"
    pdb_file.write_text(pdb_text + "\n", encoding="utf-8")

    prepared = prepare_pdb(
        pdb_file,
        solvate=True,
        padding=6.0,
        ionic_strength_m=0.0,
        nonbonded_cutoff=6.0,
        seed=7,
    )
    gly2_indices = np.flatnonzero(
        (prepared.residue_names == "GLY") & (prepared.residue_ids == 2)
    )
    assert gly2_indices.size == 7

    stripped = strip_covalent_active_region(
        prepared,
        gly2_indices,
        charge_scheme="shift",
    )
    meta = stripped.metadata.protocol_metadata["covalent_mlmm"]
    assert meta["schema"] == COVALENT_STRIP_SCHEMA
    assert len(meta["link_bonds"]) == 2
    assert abs(float(np.sum(stripped.charges, dtype=np.float64))) < 1.0e-4

    def simple_ml_fn(qm_pos: mx.array, atomic_numbers: mx.array) -> tuple[mx.array, mx.array]:
        def fn(pos: mx.array) -> mx.array:
            z = atomic_numbers.astype(pos.dtype)
            diff = pos[:, None, :] - pos[None, :, :]
            r2 = mx.sum(diff * diff, axis=-1) + 1.0
            return 0.01 * mx.sum((z[:, None] + z[None, :]) * r2)

        val, grad = mx.value_and_grad(fn)(qm_pos)
        return val, -grad

    mlmm_term = CovalentMLMMForceTerm.from_prepared(stripped, simple_ml_fn)
    assert len(mlmm_term.link_specs) == 2
    cell = Cell.orthorhombic(stripped.cell_lengths)
    pos = mx.array(stripped.positions, dtype=mx.float32)
    energy, forces = mlmm_term.energy_forces(pos, cell=cell)
    mx.eval(energy, forces)
    assert np.isfinite(float(energy.item()))
    assert np.all(np.isfinite(np.asarray(forces)))
    # Non-zero forces only on active region and boundary M1 atoms.
    active_and_m1 = set(gly2_indices.tolist()) | {
        link.m1_global for link in mlmm_term.link_specs
    }
    forces_np = np.asarray(forces, dtype=np.float64)
    for idx in range(stripped.atom_count):
        if idx not in active_and_m1:
            assert np.all(forces_np[idx] == 0.0)
        else:
            assert np.linalg.norm(forces_np[idx]) > 0.0


def test_covalent_charge_shift_updates_14_exception_when_m2_starts_zero():
    """Verify M2 atoms starting with q=0 receive updated 1-4 Coulomb exception products."""

    full = _build_peptide_chromophore_system(with_pme=False)
    # Zero out M2 atom 0 (CA_prev, bonded to M1=3 -> 1-4 with active atom 6 via 0-3-5-6).
    charges = full.charges.copy()
    orig_q0 = float(charges[0])
    # Move atom 0 charge onto distant water oxygen (atom 23, no 1-4 rows) to keep net charge.
    charges[0] = 0.0
    charges[23] = float(charges[23]) + orig_q0
    # Zero out any existing 1-4 charge products involving atom 0 (since q0 == 0.0),
    # and include 1-4 pair (0, 6) via bond path 0-3-5-6 with initial q_prod == 0.0.
    exc_pairs = np.asarray(full.nonbonded_exception_pairs, dtype=np.int32)
    exc_cp = np.asarray(full.nonbonded_exception_charge_product, dtype=np.float32).copy()
    exc_sig = np.asarray(full.nonbonded_exception_sigma, dtype=np.float32).copy()
    exc_eps = np.asarray(full.nonbonded_exception_epsilon, dtype=np.float32).copy()
    # Normalize all existing nonzero 1-4 rows to a uniform 1/1.2 scale for homogeneous test.
    scale_14 = 1.0 / 1.2
    for idx, (a, b) in enumerate(exc_pairs.tolist()):
        if a == 0 or b == 0:
            exc_cp[idx] = 0.0
        elif float(exc_cp[idx]) != 0.0:
            exc_cp[idx] = np.float32(scale_14 * float(charges[a]) * float(charges[b]))
    if (0, 6) not in {tuple(int(x) for x in row) for row in exc_pairs.tolist()}:
        exc_pairs = np.vstack([exc_pairs, np.asarray([[0, 6]], dtype=np.int32)])
        exc_cp = np.concatenate([exc_cp, np.asarray([0.0], dtype=np.float32)])
        exc_sig = np.concatenate([exc_sig, np.asarray([3.4], dtype=np.float32)])
        exc_eps = np.concatenate([exc_eps, np.asarray([0.2], dtype=np.float32)])
    modified_full = replace(
        full,
        charges=charges,
        nonbonded_exception_pairs=exc_pairs,
        nonbonded_exception_charge_product=exc_cp,
        nonbonded_exception_sigma=exc_sig,
        nonbonded_exception_epsilon=exc_eps,
    )

    stripped = strip_covalent_active_region(
        modified_full,
        CR2_ACTIVE,
        charge_scheme="shift",
        expected_charge=0,
    )
    assert float(stripped.charges[0]) != 0.0
    stripped_pairs = [
        tuple(int(x) for x in row) for row in stripped.nonbonded_exception_pairs.tolist()
    ]
    assert (0, 6) in stripped_pairs
    pair_idx = stripped_pairs.index((0, 6))
    expected_cp = scale_14 * float(stripped.charges[0]) * float(stripped.charges[6])
    assert float(stripped.nonbonded_exception_charge_product[pair_idx]) == pytest.approx(
        expected_cp, rel=1e-5, abs=1e-6
    )

    # Heterogeneous 1-4 scales must fail closed when a zero-charge M2 pair needs inference.
    ambig_cp = exc_cp.copy()
    for idx, (a, b) in enumerate(exc_pairs.tolist()):
        if (a, b) == (4, 6):
            ambig_cp[idx] = np.float32(0.5 * float(charges[a]) * float(charges[b]))
    ambig_full = replace(modified_full, nonbonded_exception_charge_product=ambig_cp)
    with pytest.raises(SoluteStripError, match="heterogeneous 1-4 scales"):
        strip_covalent_active_region(
            ambig_full,
            CR2_ACTIVE,
            charge_scheme="shift",
            expected_charge=0,
        )


def test_covalent_charge_shift_preserves_explicit_14_zero_exclusion_and_rejects_ambiguous_scale():
    full = _build_peptide_chromophore_system(with_pme=False)
    # Atom 0 (M2) and atom 6 (active) form a 1-4 pair where both have nonzero original charges.
    assert float(full.charges[0]) != 0.0
    assert float(full.charges[6]) != 0.0
    exc_pairs = np.vstack(
        [np.asarray(full.nonbonded_exception_pairs, dtype=np.int32), np.asarray([[0, 6]])]
    ).astype(np.int32)
    exc_cp = np.concatenate(
        [np.asarray(full.nonbonded_exception_charge_product, dtype=np.float32), [0.0]]
    ).astype(np.float32)
    exc_sig = np.concatenate(
        [np.asarray(full.nonbonded_exception_sigma, dtype=np.float32), [3.4]]
    ).astype(np.float32)
    exc_eps = np.concatenate(
        [np.asarray(full.nonbonded_exception_epsilon, dtype=np.float32), [0.2]]
    ).astype(np.float32)
    explicit_excl_full = replace(
        full,
        nonbonded_exception_pairs=exc_pairs,
        nonbonded_exception_charge_product=exc_cp,
        nonbonded_exception_sigma=exc_sig,
        nonbonded_exception_epsilon=exc_eps,
    )
    stripped = strip_covalent_active_region(
        explicit_excl_full,
        CR2_ACTIVE,
        charge_scheme="shift",
        expected_charge=0,
    )
    pairs_list = [
        tuple(int(x) for x in row) for row in stripped.nonbonded_exception_pairs.tolist()
    ]
    # Explicit 1-4 exclusion (old_cp == 0.0 with nonzero old_prod) must stay strictly 0.0!
    assert float(stripped.nonbonded_exception_charge_product[pairs_list.index((0, 6))]) == 0.0


def test_covalent_mlmm_rejects_duplicate_link_specs_and_subset_mlip():
    def dummy_fn(pos: mx.array, z: mx.array):
        del z
        return mx.sum(pos * pos), -2.0 * pos

    dup_spec = LinkAtomSpec(q1_local=0, q1_global=5, m1_global=3, scale=0.723)
    with pytest.raises(ValueError, match="duplicate link spec"):
        CovalentMLMMForceTerm(
            dummy_fn,
            CR2_ACTIVE,
            [dup_spec, dup_spec],
            atom_count=26,
            atomic_numbers=[7, 6, 6, 7, 6, 8, 1, 1, 1, 1],
        )

    # MLIPForceTerm with subset active_indices must be rejected fail-closed.
    n_qm = CR2_ACTIVE.size + 1
    z_qm = np.array([7, 6, 6, 7, 6, 8, 1, 1, 1], dtype=np.int32)
    subset_mlip = MLIPForceTerm(
        lambda graph: mx.array(0.0, dtype=mx.float32),
        atomic_numbers=z_qm,
        active_indices=np.arange(n_qm - 1, dtype=np.int32),
        cutoff=5.0,
        periodic=False,
    )
    with pytest.raises(ValueError, match="subset"):
        CovalentMLMMForceTerm(
            subset_mlip,
            CR2_ACTIVE,
            [dup_spec],
            atom_count=26,
            atomic_numbers=z_qm,
        )


@pytest.mark.parametrize("length_unit", ["angstrom", "nanometer"])
def test_covalent_cut_recovers_constrained_hydrogens_and_ignores_13_springs(length_unit):
    from mlx_atomistic.prep.mlmm import _covalent_edges

    full = _build_peptide_chromophore_system(with_pme=False)
    expected = strip_covalent_active_region(full, CR2_ACTIVE)
    # Move one active N-H and one environment N-H out of the bond force.
    # The first is already constrained. Store the second with reversed indices.
    keep = [tuple(pair) not in {(5, 11), (13, 14)} for pair in full.bonds]
    unit = 0.1 if length_unit == "nanometer" else 1.0
    original = np.linalg.norm(full.positions[13] - full.positions[14])
    # The angle 9-13-14 crosses the cut. 14-13-15 and 5-6-7 stay on one side.
    modified = replace(
        full,
        metadata=replace(
            full.metadata,
            units={**full.metadata.units, "coordinates": length_unit, "length": length_unit},
        ),
        bonds=np.vstack([full.bonds[keep], [[9, 14], [14, 15], [5, 7]]]).astype(np.int32),
        bond_length=np.r_[full.bond_length[keep], 2.12, 2.10, 2.35] * unit,
        bond_k=np.r_[full.bond_k[keep], 100., 100., 100.],
        constraints=np.vstack([full.constraints, [[14, 13]]]).astype(np.int32),
        constraint_distance=np.r_[full.constraint_distance, original] * unit,
    )
    stripped = strip_covalent_active_region(modified, CR2_ACTIVE)
    saved = stripped.metadata.protocol_metadata["covalent_mlmm"]
    baseline = expected.metadata.protocol_metadata["covalent_mlmm"]
    assert saved["link_bonds"] == baseline["link_bonds"]
    assert saved["link_bonds"][1]["m2_indices"] == [14, 15]
    np.testing.assert_array_equal(stripped.charges, expected.charges)
    np.testing.assert_allclose(
        stripped.nonbonded_exception_charge_product,
        expected.nonbonded_exception_charge_product,
    )
    edge_set = {tuple(sorted(edge)) for edge in _covalent_edges(modified)}
    assert edge_set == {tuple(sorted(edge)) for edge in full.bonds}
    assert (24, 25) not in edge_set
    assert (5, 11) in {tuple(sorted(edge)) for edge in saved["active_bonds"]}
    # Filtering the graph must not delete actual classical boundary force rows.
    assert [9, 14] in stripped.bonds.tolist()
    assert [14, 15] in stripped.bonds.tolist()
    assert [5, 7] not in stripped.bonds.tolist()
    with pytest.raises(SoluteStripError, match="hydrogen"):
        strip_covalent_active_region(modified, CR2_ACTIVE[CR2_ACTIVE != 11])


def test_covalent_cut_does_not_double_count_a_constrained_bond_or_invent_long_contacts():
    full = _build_peptide_chromophore_system(with_pme=False)
    modified = replace(
        full,
        constraints=np.vstack([full.constraints, [[14, 13], [13, 17]]]).astype(np.int32),
        constraint_distance=np.r_[full.constraint_distance, 1.0, 2.4],
    )
    stripped = strip_covalent_active_region(modified, CR2_ACTIVE)
    assert stripped.metadata.protocol_metadata["covalent_mlmm"]["link_bonds"][1][
        "m2_indices"
    ] == [14, 15]
    np.testing.assert_array_equal(
        stripped.charges, strip_covalent_active_region(full, CR2_ACTIVE).charges
    )


# ---------------------------------------------------------------------------
# 5. Units and cluster checks of the built-in active-region terms
# ---------------------------------------------------------------------------

NANOMETER = MDUnitSystem(coordinates="nanometer")
HARTREE_TO_KJ_MOL = 27.211386245988 * EV_TO_KJ_MOL_CODATA
# O-H is active and stored out of order. Silicon carries the link atom, and one atom is
# in the environment. The cell wall at x = 0 cuts the bond with the link atom. A `Cell`
# is FP32, and these vectors are exact in both length units.
CAPPED_ACTIVE = (2, 0)
CAPPED_NUMBERS = (8, 1, 1)
CAPPED_CELL = np.array([[8.75, 0.0, 0.0], [1.25, 8.75, 0.0], [-0.625, 1.25, 9.375]])
CAPPED_POSITIONS = np.array(
    [[0.93, 0.2, 0.1], [8.1, 1.45, 0.3], [0.05, 0.1, 0.0], [4.0, 4.0, 4.0]]
)


@pytest.mark.parametrize(
    ("units", "other"),
    [
        ({}, None),
        ({"energy": "kJ/mol"}, None),
        ({"coordinates": "angstrom"}, NANOMETER),
        ({"length": "nm"}, MDUnitSystem()),
        ("complete", NANOMETER),
    ],
)
def test_metadata_names_the_outer_units_only_with_a_length(units, other, tmp_path):
    stripped = strip_covalent_active_region(_build_peptide_chromophore_system(), CR2_ACTIVE)
    save_prepared_system(stripped, tmp_path)
    artifact = load_prepared_mlx_artifact(tmp_path, require_production=True)
    if units != "complete":
        prepared_metadata = replace(stripped.metadata, units=units)
        stripped = replace(stripped, metadata=prepared_metadata)
        artifact = replace(
            artifact, unit_system=None, metadata={**artifact.metadata, "units": units}
        )
    for term in (
        CovalentMLMMForceTerm.from_prepared(stripped, lambda *_: None),
        CovalentMLMMForceTerm.from_artifact(artifact, lambda *_: None),
    ):
        for system in (MDUnitSystem(), NANOMETER):
            if system == other:
                with pytest.raises(ValueError, match="'covalent_mlmm' reads positions in"):
                    require_model_units([term], system)
            else:
                require_model_units([term], system)


def _capped(active_term, *, numbers=CAPPED_NUMBERS, **options) -> CovalentMLMMForceTerm:
    link = LinkAtomSpec(q1_local=0, q1_global=2, m1_global=1, scale=0.6)
    return CovalentMLMMForceTerm(
        active_term,
        CAPPED_ACTIVE,
        [link],
        atom_count=4,
        atomic_numbers=numbers,
        active_bonds=[[2, 0]],
        **options,
    )


def _random_mace(numbers=CAPPED_NUMBERS, **options) -> MACEForceTerm:
    return MACEForceTerm(MACEModel(small_config(), seed=2027, dtype=mx.float64), numbers, **options)


def _in_cell(term, positions, length=1.0):
    """Evaluate Angstrom positions in the periodic cell, both scaled to the system's unit."""

    cell = Cell.triclinic(CAPPED_CELL * length)
    return term.energy_forces(mx.array(positions * length, dtype=mx.float64), cell=cell)


def test_mace_cluster_is_the_same_in_angstrom_and_nanometers() -> None:
    angstrom = _capped(_random_mace(), units=MDUnitSystem())
    nanometer = _capped(_random_mace(), units=NANOMETER)
    energy, forces = _in_cell(angstrom, CAPPED_POSITIONS)
    energy_nm, forces_nm = _in_cell(nanometer, CAPPED_POSITIONS, 0.1)

    # The model itself, on the cluster built by hand in Angstrom.
    oxygen = CAPPED_POSITIONS[2]
    silicon = CAPPED_POSITIONS[1] - CAPPED_CELL[0]
    cluster = np.array([oxygen, CAPPED_POSITIONS[0], oxygen + 0.6 * (silicon - oxygen)])
    direct, direct_forces = _random_mace().energy_forces(mx.array(cluster, dtype=mx.float64))
    expected = np.zeros((4, 3))
    f = np.asarray(direct_forces)
    expected[[2, 0, 1]] = f[0] + 0.4 * f[2], f[1], 0.6 * f[2]

    assert energy.item() == pytest.approx(direct.item(), rel=0, abs=1e-9)
    np.testing.assert_allclose(np.asarray(forces), expected, rtol=0, atol=1e-9)
    assert np.linalg.norm(expected[1]) > 1.0
    assert (nanometer.length_scale, nanometer.energy_scale) == (10.0, 1.0)
    assert energy_nm.item() == pytest.approx(energy.item(), rel=0, abs=1e-9)
    np.testing.assert_allclose(np.asarray(forces_nm), 10.0 * expected, rtol=0, atol=1e-8)


def test_mace_cluster_forces_match_energy_differences_through_the_link_atom() -> None:
    term = _capped(_random_mace(), units=NANOMETER)
    cell = Cell.triclinic(0.1 * CAPPED_CELL)
    _, forces = _in_cell(term, CAPPED_POSITIONS, 0.1)
    differences = _central_fd_forces(
        lambda r: term.potential_energy(r, cell=cell), 0.1 * CAPPED_POSITIONS, eps=1e-5
    )
    np.testing.assert_allclose(np.asarray(forces), differences, rtol=0, atol=1e-4)
    # Atom 1 only carries the link atom, and atom 3 is not part of the cluster.
    assert np.linalg.norm(differences[1]) > 10.0
    np.testing.assert_array_equal(np.asarray(forces)[3], 0.0)


def test_mace_cluster_must_match_the_capped_atoms_and_be_isolated() -> None:
    with pytest.raises(ValueError, match="expects 2 atoms.*has 3.*link atoms"):
        _capped(_random_mace((8, 1)))
    with pytest.raises(ValueError, match="expects 4 atoms.*has 3"):
        _capped(_random_mace((8, 1, 1, 14)))
    with pytest.raises(ValueError, match=r"do not match.*\[8, 1, 1\], got \[1, 8, 1\].*order"):
        _capped(_random_mace((1, 8, 1)))
    with pytest.raises(ValueError, match="MACEForceTerm.*periodic pbc.*isolated"):
        _capped(_random_mace(pbc=(True, True, False)))
    assert _capped(_random_mace(pbc=(False, False, False))).length_scale == 1.0


def test_dpa_cluster_uses_its_units_elements_and_isolation() -> None:
    def dpa(numbers=CAPPED_NUMBERS, **options):
        weights = synthetic_weights()
        options = {"task": weights.config.tasks[0], "dtype": mx.float64, **options}
        return DPA4ForceTerm(weights, numbers, **options)

    energy, forces = _in_cell(_capped(dpa(), units=MDUnitSystem()), CAPPED_POSITIONS)
    nanometer = _capped(dpa(), units=NANOMETER)
    energy_nm, forces_nm = _in_cell(nanometer, CAPPED_POSITIONS, 0.1)
    assert np.linalg.norm(np.asarray(forces)) > 1.0
    assert energy_nm.item() == pytest.approx(energy.item(), rel=1e-9)
    np.testing.assert_allclose(forces_nm, 10.0 * np.asarray(forces), rtol=1e-7, atol=1e-6)

    with pytest.raises(ValueError, match="expects 2 atoms.*has 3"):
        _capped(dpa((8, 1)))
    with pytest.raises(ValueError, match=r"do not match.*order"):
        _capped(dpa((1, 8, 1)))
    with pytest.raises(ValueError, match="DPA4ForceTerm.*periodic pbc.*isolated"):
        _capped(dpa(pbc=(True, True, False)))


def test_link_elements_are_checked_without_atomic_numbers() -> None:
    def aceff(numbers):
        raw, state = make_synthetic_tensornet2_fixture(seed=7, coulomb_cutoff=None)
        config = TensorNet2Config.from_mapping(raw)
        arrays = {name: mx.array(np.asarray(v, np.float32)) for name, v in state.items()}
        return AceFFForceTerm(TensorNet2Weights.from_state_dict(arrays, config), config, numbers)

    def mlip(numbers):
        return MLIPForceTerm(_smooth_mlip_model, numbers, cutoff=6.0, periodic=False)

    # Only the link hydrogen at the end is known. The elements of the active atoms are not.
    for build in (_random_mace, D3ForceTerm, aceff, mlip):
        _capped(build((1, 8, 1)), numbers=None)
        with pytest.raises(ValueError, match=r"do not match.*link atoms \[1\] at the end"):
            _capped(build((1, 1, 8)), numbers=None)


MOLECULAR_UNITS = [
    (kind, energy_unit)
    for kind in (QCForceTerm, KSForceTerm, TDAForceTerm, CISForceTerm, D3ForceTerm)
    for energy_unit in ("kJ/mol", "eV", "hartree", "kcal/mol")
    # Only the Kohn-Sham terms accept kcal/mol.
    if energy_unit != "kcal/mol" or kind in (KSForceTerm, TDAForceTerm)
]


@pytest.mark.parametrize("unit", ["angstrom", "bohr"])
@pytest.mark.parametrize(("kind", "energy_unit"), MOLECULAR_UNITS)
def test_molecular_terms_state_their_units(kind, energy_unit, unit) -> None:
    options = {"unit": unit, "energy_unit": energy_unit}
    if kind is D3ForceTerm:
        term = kind(CAPPED_NUMBERS, **options)
    else:
        term = kind(CAPPED_NUMBERS, "sto-3g", **options)

    for units, angstrom in ((None, 1.0), (MDUnitSystem(), 1.0), (NANOMETER, 10.0)):
        adapter = _capped(term, units=units)
        # The term's own factors convert Hartree and Hartree/Bohr to its units.
        assert adapter.energy_scale * term._energy_scale == pytest.approx(HARTREE_TO_KJ_MOL)
        assert adapter.energy_scale * adapter.length_scale * term._force_scale == pytest.approx(
            HARTREE_TO_KJ_MOL * angstrom / BOHR_TO_ANGSTROM
        )

    with pytest.raises(ValueError, match=f"{kind.__name__}.*do not match"):
        _capped(term, numbers=(1, 8, 1))


def test_qmmm_term_uses_the_units_of_its_quantum_term() -> None:
    quantum = KSForceTerm([1, 1], "sto-3g", unit="bohr", energy_unit="kcal/mol")
    term = ElectrostaticQMMMForceTerm(quantum, [1, 2], [0], [0.1], atom_count=3)
    adapter = _capped(term, units=NANOMETER)
    assert adapter.length_scale == pytest.approx(10.0 / BOHR_TO_ANGSTROM)
    assert adapter.energy_scale == pytest.approx(4.184)


def test_explicit_scales_replace_the_known_units() -> None:
    hartree = KSForceTerm(CAPPED_NUMBERS, "sto-3g", unit="bohr", energy_unit="hartree")
    for term in (_random_mace(), hartree):
        adapter = _capped(term, units=NANOMETER, length_scale=3.0, energy_scale=0.5)
        assert (adapter.length_scale, adapter.energy_scale) == (3.0, 0.5)
    explicit = _capped(_random_mace(), units=NANOMETER, length_scale=5.0, energy_scale=2.0)
    energy, forces = _in_cell(explicit, CAPPED_POSITIONS, 0.2)
    reference, reference_forces = _in_cell(_capped(_random_mace()), CAPPED_POSITIONS)
    assert energy.item() == pytest.approx(2.0 * reference.item(), rel=1e-12)
    np.testing.assert_allclose(
        np.asarray(forces), 10.0 * np.asarray(reference_forces), rtol=0, atol=1e-8
    )


def test_custom_term_keeps_unit_scales() -> None:
    class Custom:
        unit, energy_unit = "bohr", "hartree"

        def energy_forces(self, positions, cell=None, pairs=None):
            return mx.sum(positions), -mx.ones_like(positions)

    adapter = _capped(Custom(), units=NANOMETER)
    assert (adapter.length_scale, adapter.energy_scale) == (1.0, 1.0)


def test_kohn_sham_cluster_is_the_same_in_other_units() -> None:
    def evaluate(length, units, **options):
        term = KSForceTerm([1, 1], "sto-3g", grid_level="coarse", backend="cpu", **options)
        adapter = CovalentMLMMForceTerm(
            term,
            [0],
            [LinkAtomSpec(q1_local=0, q1_global=0, m1_global=1, scale=0.6)],
            atom_count=2,
            atomic_numbers=[1, 1],
            units=units,
        )
        positions = length * np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.35]])
        energy, forces = adapter.energy_forces(mx.array(positions, dtype=mx.float64))
        return energy.item(), np.asarray(forces)

    energy, forces = evaluate(1.0, MDUnitSystem())
    assert np.max(np.abs(forces)) > 10.0
    energy_nm, forces_nm = evaluate(0.1, NANOMETER, unit="bohr", energy_unit="hartree")
    assert energy_nm == pytest.approx(energy, rel=0, abs=1e-7)
    np.testing.assert_allclose(forces_nm, 10.0 * forces, rtol=0, atol=1e-5)
