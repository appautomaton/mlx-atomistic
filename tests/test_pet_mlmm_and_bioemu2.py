"""CPU tests for PET-MAD ML/MM coupling and general-sequence BioEmu-2 entry."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._bioemu2_features import (
    CANONICAL_AMINO_ACIDS,
    CANONICAL_RESIDUE_TEMPLATES,
    CHIGNOLIN_SEQUENCE,
    LETTER_TO_RESNAME,
    LETTER_TO_TOKEN_ID,
    MSA_GAP_TOKEN_ID,
    MSA_UNK_TOKEN_ID,
    build_bioemu2_features,
    build_chignolin_features,
    evaluate_protein_geometry,
    load_a3m_msa,
    validate_protein_sequence,
)
from mlx_atomistic._bioemu2_model import (
    compute_static_context,
    compute_trunk_embeddings,
    denoise_step,
    run_edm_sampler,
    sample_bioemu2_ensemble,
)
from mlx_atomistic._bioemu2_weights import BioEmu2Config, expected_bioemu2_tensor_specs
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LangevinThermostat, simulate_nve, simulate_nvt
from mlx_atomistic.minimize import minimize_energy
from mlx_atomistic.mlmm import (
    _ALL_SYMBOL_TO_Z,
    COVALENT_STRIP_SCHEMA,
    PET_ELEMENT_SYMBOLS,
    CovalentMLMMForceTerm,
    _normalize_element_symbol,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.pet import PETConfig, PETForceTerm
from mlx_atomistic.pet_weights import PET_CHECKPOINTS, PETWeights, _energy_shapes
from mlx_atomistic.prep.builder import (
    ATOM37_NAMES,
    BACKBONE_ATOM_NAMES,
    bioemu2_sample_to_structure,
    prepare_pdb,
    write_bioemu2_pdb,
)
from mlx_atomistic.prep.builder._chemistry import CANONICAL_HEAVY_ATOMS
from mlx_atomistic.prep.mlmm import (
    ACEFF2_ELEMENT_SYMBOLS,
    CovalentMLMMSystem,
    SoluteStripError,
    build_covalent_mlmm_system,
    strip_covalent_active_region,
    strip_solute_internal_terms,
)
from mlx_atomistic.prep.mlmm import (
    PET_ELEMENT_SYMBOLS as PREP_PET_ELEMENT_SYMBOLS,
)
from mlx_atomistic.prep.runner import build_mlx_simulation_bundle, configure_prepared_pme
from mlx_atomistic.prep.schema import (
    ARTIFACT_VERSION,
    PreparedSystem,
    PreparedSystemMetadata,
    empty_indices,
)
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.pet_synthetic import SETTINGS as PET_BASE_SETTINGS

# ---------------------------------------------------------------------------
# Helpers for synthetic PET-MAD weights and metal/covalent MM test systems
# ---------------------------------------------------------------------------

_SYNTHETIC_PET_ATOMIC_TYPES = (1, 6, 7, 8, 16, 26, 30)  # H, C, N, O, S, Fe, Zn


def _make_synthetic_pet_weights(
    atomic_types: tuple[int, ...] = _SYNTHETIC_PET_ATOMIC_TYPES,
    *,
    seed: int = 11,
) -> PETWeights:
    """Build lightweight synthetic PETWeights supporting organic and metal elements."""
    rng = np.random.default_rng(seed)
    settings = {
        **PET_BASE_SETTINGS,
        "cutoff": 5.5,
        "cutoff_width": 0.8,
        "cutoff_width_adaptive": 1.0,
        "num_neighbors_adaptive": 8,
        "d_pet": 16,
        "d_node": 24,
        "d_head": 12,
        "d_feedforward": 20,
        "num_heads": 4,
        "num_gnn_layers": 2,
        "num_attention_layers": 1,
        "long_range": dict(PET_BASE_SETTINGS["long_range"]),
    }
    config = PETConfig.from_settings(settings, atomic_types)
    arrays: dict[str, np.ndarray] = {}
    for name, shape in sorted(_energy_shapes(config).items()):
        if "norm" in name and name.endswith("weight"):
            values = rng.uniform(0.6, 1.4, shape)
        elif "embedder.weight" in name and len(shape) == 2 and shape[1] != 4:
            values = rng.standard_normal(shape) * 0.5
        else:
            values = rng.uniform(-0.6, 0.6, shape) / np.sqrt(max(shape[-1], 1))
        arrays[name] = values.astype(np.float32)
    composition = rng.uniform(-2.0, 2.0, size=(len(atomic_types),)).astype(np.float64)
    return PETWeights("synthetic-pet-mlmm", config, arrays, 0.25, composition)


def _central_fd_forces(
    energy_fn,
    positions_f64: np.ndarray,
    *,
    eps: float = 1.0e-5,
) -> np.ndarray:
    """Compute central finite-difference forces in FP64."""
    n_atoms = positions_f64.shape[0]
    fd = np.zeros((n_atoms, 3), dtype=np.float64)
    for atom_idx in range(n_atoms):
        for axis in range(3):
            plus = positions_f64.copy()
            minus = positions_f64.copy()
            plus[atom_idx, axis] += eps
            minus[atom_idx, axis] -= eps
            e_plus = float(energy_fn(mx.array(plus, dtype=mx.float64)).item())
            e_minus = float(energy_fn(mx.array(minus, dtype=mx.float64)).item())
            fd[atom_idx, axis] = -(e_plus - e_minus) / (2.0 * eps)
    return fd


def _build_metal_solute_in_water_system(
    *,
    metal_symbol: str = "Zn",
    with_pme: bool = True,
) -> PreparedSystem:
    """Build a neutral metal complex (Zn or Fe + NH3 + H2O ligands) in explicit water."""
    # Active whole molecule (atoms 0..7): metal center bonded to N-H2 and O-H ligands.
    # Solvent (atoms 8..13): two explicit TIP3P-like water molecules.
    symbols = np.array(
        [
            metal_symbol, "N", "H", "H", "O", "H", "C", "H",
            "O", "H", "H",
            "O", "H", "H",
        ],
        dtype=str,
    )
    atom_names = np.array(
        [
            "M1", "N1", "HN1", "HN2", "O1", "HO1", "C1", "HC1",
            "OW", "HW1", "HW2",
            "OW", "HW1", "HW2",
        ],
        dtype=str,
    )
    atom_types = np.array(
        [
            "MET", "NT", "HT", "HT", "OT", "HT", "CT", "HC",
            "OW", "HW", "HW",
            "OW", "HW", "HW",
        ],
        dtype=str,
    )
    residue_names = np.array(["MCX"] * 8 + ["HOH"] * 6, dtype=str)
    residue_ids = np.array([1] * 8 + [2] * 3 + [3] * 3, dtype=np.int32)
    chain_ids = np.array(["A"] * 8 + ["W"] * 6, dtype=str)
    molecule_ids = np.array([0] * 8 + [1] * 3 + [2] * 3, dtype=np.int32)

    positions = np.array(
        [
            # Whole metal complex around box center
            [12.0, 12.0, 12.0],  # 0: Metal (Zn or Fe)
            [14.0, 12.1, 12.0],  # 1: N1
            [14.5, 12.9, 12.4],  # 2: HN1
            [14.5, 11.4, 12.5],  # 3: HN2
            [10.1, 12.3, 12.2],  # 4: O1
            [9.5, 11.6, 12.5],   # 5: HO1
            [12.1, 14.0, 11.7],  # 6: C1
            [12.2, 14.9, 12.3],  # 7: HC1
            # Water 1
            [12.0, 12.0, 16.5],  # 8: OW
            [12.8, 12.0, 17.0],  # 9: HW1
            [11.6, 12.8, 16.9],  # 10: HW2
            # Water 2
            [16.8, 15.8, 12.0],  # 11: OW
            [17.5, 16.3, 12.4],  # 12: HW1
            [16.2, 16.5, 11.8],  # 13: HW2
        ],
        dtype=np.float32,
    )
    mass_map = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "ZN": 65.38, "FE": 55.845}
    masses = np.array([mass_map[str(s).upper()] for s in symbols], dtype=np.float32)

    # Exact zero net charge on active complex and each water molecule.
    charges = np.array(
        [
            0.80, -0.45, 0.25, 0.25, -0.60, 0.35, -0.75, 0.15,
            -0.834, 0.417, 0.417,
            -0.834, 0.417, 0.417,
        ],
        dtype=np.float64,
    )
    sigma = np.full((14,), 3.2, dtype=np.float32)
    sigma[symbols == "H"] = 2.2
    epsilon = np.full((14,), 0.45, dtype=np.float32)
    epsilon[symbols == "H"] = 0.08

    bonds = np.array(
        [
            [0, 1], [1, 2], [1, 3], [0, 4], [4, 5], [0, 6], [6, 7],
            [8, 9], [8, 10],
            [11, 12], [11, 13],
        ],
        dtype=np.int32,
    )
    bond_length = np.linalg.norm(positions[bonds[:, 0]] - positions[bonds[:, 1]], axis=1).astype(
        np.float32
    )
    bond_k = np.full((bonds.shape[0],), 2000.0, dtype=np.float32)

    angles = np.array(
        [
            [1, 0, 4],
            [1, 0, 6],
            [2, 1, 3],
            [9, 8, 10],
            [12, 11, 13],
        ],
        dtype=np.int32,
    )
    angle_k = np.full((angles.shape[0],), 350.0, dtype=np.float32)
    angle_theta = np.full((angles.shape[0],), 1.82, dtype=np.float32)

    exc_pairs = np.array(
        [
            [0, 1], [0, 4], [0, 6], [1, 2], [1, 3], [4, 5], [6, 7],
            [8, 9], [8, 10], [9, 10],
            [11, 12], [11, 13], [12, 13],
        ],
        dtype=np.int32,
    )
    exc_zeros = np.zeros((exc_pairs.shape[0],), dtype=np.float32)

    box = np.array([24.0, 24.0, 24.0], dtype=np.float32)
    terms = [
        "harmonic_bond",
        "harmonic_angle",
        "nonbonded_lj_coulomb",
        "nonbonded_exception",
        "water",
    ]
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "synthetic", "parser": "metal_solute_fixture"},
        selections={"active_name": "MCX"},
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="synthetic_pet_mlmm_fixture",
        compatibility_report={
            "supported_terms": terms,
            "required_terms": terms,
            "hydrogens_present": True,
            "hydrogen_count": int(np.sum(symbols == "H")),
            "production_force_field": True,
        },
        protocol_metadata={
            "nonbonded": {
                "cutoff": 9.0,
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
        velocities=np.zeros_like(positions, dtype=np.float32),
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
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=residue_names == "MCX",
        receptor_mask=np.zeros((14,), dtype=bool),
        restraint_mask=np.zeros((14,), dtype=bool),
        water_mask=residue_names == "HOH",
        reference_positions=positions.copy(),
        molecule_ids=molecule_ids,
        cell_lengths=box,
        cell_matrix=np.diag(box).astype(np.float32),
        nonbonded_exception_pairs=exc_pairs,
        nonbonded_exception_charge_product=exc_zeros.copy(),
        nonbonded_exception_sigma=exc_zeros.copy(),
        nonbonded_exception_epsilon=exc_zeros.copy(),
    )
    if with_pme:
        prepared = configure_prepared_pme(prepared, cutoff=9.0, ewald_error_tolerance=5.0e-4)
    prepared.validate()
    return prepared


def _build_metalloenzyme_covalent_system(*, with_pme: bool = True) -> PreparedSystem:
    """Build a 19-atom synthetic metalloenzyme active site with two covalent cuts."""
    # Residue 1 (MM backbone + M1_A=2): atoms 0..3
    #   0: C (M2_A), 1: H (M2_A), 2: C (M1_A, bonded to Q1_A=4), 3: O (M2_A)
    # Active site (atoms 4..10, net charge = 0, Fe-S-C + N-C fragments):
    #   4: C (Q1_A) bonded to 2(M1_A), 5(S), 6(H)
    #   5: S bonded to 4(C), 7(Fe)
    #   6: H bonded to 4(C)
    #   7: Fe bonded to 5(S), 8(N)
    #   8: N bonded to 7(Fe), 9(C, Q1_B), 10(H)
    #   9: C (Q1_B) bonded to 8(N), 11(M1_B)
    #   10: H bonded to 8(N)
    # Residue 2 (MM backbone + M1_B=11): atoms 11..15
    #   11: C (M1_B) bonded to 9(Q1_B), 12(N, M2_B), 13(C, M2_B)
    #   12: N (M2_B), 13: C (M2_B), 14: H, 15: O
    # Water (atoms 16..18): O, H, H
    symbols = np.array(
        [
            "C", "H", "C", "O",
            "C", "S", "H", "Fe", "N", "C", "H",
            "C", "N", "C", "H", "O",
            "O", "H", "H",
        ],
        dtype=str,
    )
    atom_names = np.array(
        [
            "CA", "HA", "CB", "O",
            "CG", "SG", "HG", "FE", "ND", "CE", "HE",
            "CA", "N", "C", "HA", "O",
            "OW", "HW1", "HW2",
        ],
        dtype=str,
    )
    atom_types = np.array(
        [
            "CT", "HC", "CT", "O",
            "CT", "S", "HC", "FE", "NB", "CT", "HN",
            "CT", "N", "C", "HC", "O",
            "OW", "HW", "HW",
        ],
        dtype=str,
    )
    residue_names = np.array(["MM1"] * 4 + ["ACT"] * 7 + ["MM2"] * 5 + ["HOH"] * 3, dtype=str)
    residue_ids = np.array([1] * 4 + [2] * 7 + [3] * 5 + [4] * 3, dtype=np.int32)
    chain_ids = np.array(["A"] * 16 + ["W"] * 3, dtype=str)
    molecule_ids = np.array([0] * 16 + [1] * 3, dtype=np.int32)

    positions = np.array(
        [
            # MM1
            [8.2, 12.0, 12.0],   # 0: M2_A
            [7.6, 12.9, 11.8],   # 1: H
            [9.7, 12.1, 12.0],   # 2: M1_A
            [10.2, 13.2, 12.0],  # 3: O (M2_A)
            # Active site (atoms 4..10)
            [10.5, 10.8, 12.1],  # 4: Q1_A (C)
            [12.3, 10.9, 12.0],  # 5: S
            [10.1, 10.2, 12.9],  # 6: H
            [13.4, 12.6, 12.0],  # 7: Fe
            [15.2, 12.2, 12.1],  # 8: N
            [16.1, 13.4, 12.0],  # 9: Q1_B (C)
            [15.5, 11.2, 12.3],  # 10: H
            # MM2
            [17.6, 13.2, 12.0],  # 11: M1_B
            [18.2, 14.4, 12.2],  # 12: N (M2_B)
            [18.2, 12.1, 12.6],  # 13: C (M2_B)
            [17.8, 11.2, 12.2],  # 14: H
            [19.2, 12.1, 13.3],  # 15: O
            # Water
            [13.5, 16.5, 14.5],  # 16: OW
            [14.3, 16.5, 15.0],  # 17: HW1
            [13.0, 17.3, 14.7],  # 18: HW2
        ],
        dtype=np.float32,
    )
    mass_map = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06, "FE": 55.845}
    masses = np.array([mass_map[str(s).upper()] for s in symbols], dtype=np.float32)

    # Zero net charge per group (total charge == 0.0).
    charges = np.array(
        [
            -0.20, 0.10, 0.40, -0.30,
            -0.15, -0.50, 0.15, 0.70, -0.40, 0.05, 0.15,
            0.30, -0.35, 0.25, 0.10, -0.30,
            -0.834, 0.417, 0.417,
        ],
        dtype=np.float64,
    )
    sigma = np.full((19,), 3.3, dtype=np.float32)
    sigma[symbols == "H"] = 2.3
    epsilon = np.full((19,), 0.4, dtype=np.float32)
    epsilon[symbols == "H"] = 0.08

    bonds = np.array(
        [
            [0, 1], [0, 2], [2, 3],
            [2, 4],  # Cut A: (Q1_A=4, M1_A=2)
            [4, 5], [4, 6], [5, 7], [7, 8], [8, 9], [8, 10],
            [9, 11],  # Cut B: (Q1_B=9, M1_B=11)
            [11, 12], [11, 13], [13, 14], [13, 15],
            [16, 17], [16, 18],
        ],
        dtype=np.int32,
    )
    bond_length = np.linalg.norm(positions[bonds[:, 0]] - positions[bonds[:, 1]], axis=1).astype(
        np.float32
    )
    bond_k = np.full((bonds.shape[0],), 2000.0, dtype=np.float32)

    angles = np.array(
        [
            [0, 2, 3],
            [0, 2, 4],
            [3, 2, 4],
            [2, 4, 5],
            [4, 5, 7],
            [5, 7, 8],
            [7, 8, 9],
            [8, 9, 11],
            [9, 11, 12],
            [9, 11, 13],
            [12, 11, 13],
            [17, 16, 18],
        ],
        dtype=np.int32,
    )
    angle_k = np.full((angles.shape[0],), 350.0, dtype=np.float32)
    angle_theta = np.full((angles.shape[0],), 1.9, dtype=np.float32)

    exc_pairs = np.array(
        [
            [0, 1], [0, 2], [2, 3], [0, 3],
            [2, 4], [0, 4], [3, 4], [2, 5], [2, 6],
            [4, 5], [4, 6], [5, 7], [7, 8], [8, 9], [8, 10],
            [9, 11], [8, 11], [9, 12], [9, 13],
            [11, 12], [11, 13], [12, 13], [13, 14], [13, 15],
            [16, 17], [16, 18], [17, 18],
        ],
        dtype=np.int32,
    )
    exc_zeros = np.zeros((exc_pairs.shape[0],), dtype=np.float32)

    box = np.array([26.0, 26.0, 26.0], dtype=np.float32)
    terms = [
        "harmonic_bond",
        "harmonic_angle",
        "nonbonded_lj_coulomb",
        "nonbonded_exception",
        "water",
    ]
    metadata = PreparedSystemMetadata(
        artifact_version=ARTIFACT_VERSION,
        source={"kind": "synthetic", "parser": "metalloenzyme_covalent_fixture"},
        selections={"active_name": "ACT"},
        units={
            "coordinates": "angstrom",
            "mass": "dalton",
            "charge": "elementary_charge",
            "energy": "kilojoule_per_mole",
            "time": "picosecond",
            "temperature": "kelvin",
        },
        parameter_source="synthetic_metalloenzyme_fixture",
        compatibility_report={
            "supported_terms": terms,
            "required_terms": terms,
            "hydrogens_present": True,
            "hydrogen_count": int(np.sum(symbols == "H")),
            "production_force_field": True,
        },
        protocol_metadata={
            "nonbonded": {
                "cutoff": 9.0,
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
        velocities=np.zeros_like(positions, dtype=np.float32),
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
        dihedrals=empty_indices(4),
        dihedral_k=np.asarray([], dtype=np.float32),
        dihedral_periodicity=np.asarray([], dtype=np.float32),
        dihedral_phase=np.asarray([], dtype=np.float32),
        nonbonded_pairs=empty_indices(2),
        ligand_mask=residue_names == "ACT",
        receptor_mask=(residue_names == "MM1") | (residue_names == "MM2"),
        restraint_mask=np.zeros((19,), dtype=bool),
        water_mask=residue_names == "HOH",
        reference_positions=positions.copy(),
        molecule_ids=molecule_ids,
        cell_lengths=box,
        cell_matrix=np.diag(box).astype(np.float32),
        nonbonded_exception_pairs=exc_pairs,
        nonbonded_exception_charge_product=exc_zeros.copy(),
        nonbonded_exception_sigma=exc_zeros.copy(),
        nonbonded_exception_epsilon=exc_zeros.copy(),
    )
    if with_pme:
        prepared = configure_prepared_pme(prepared, cutoff=9.0, ewald_error_tolerance=5.0e-4)
    prepared.validate()
    return prepared


# ---------------------------------------------------------------------------
# Helpers for synthetic BioEmu-2 model and extended chain coordinates
# ---------------------------------------------------------------------------


def _tiny_bioemu2_config() -> BioEmu2Config:
    """Return a compact BioEmu-2 configuration for fast CPU end-to-end tests."""
    return BioEmu2Config(
        token_s=16,
        token_z=8,
        s_input_dim=87,
        msa_s=8,
        msa_blocks=1,
        pairmixer_blocks=1,
        atom_s=8,
        atom_z=4,
        a_s=16,
        a_z=8,
        atoms_per_window_queries=4,
        atoms_per_window_keys=8,
        atom_attention_heads=2,
        token_attention_heads=2,
        dim_fourier=8,
        diffusion_transformer_depth=1,
        conditioning_transition_layers=1,
        num_token_types=33,
        num_msa_tokens=33,
        num_pocket_classes=4,
        num_bins_distogram=8,
        sigma_min=0.0004,
        sigma_max=160.0,
        sigma_data=16.0,
        use_contact_conditioning=True,
        use_method_conditioning=True,
        embed_method_into_pairs=True,
        use_paired_feature=True,
        use_unconditional_branch=True,
        use_lns=False,
        use_dynamics_conditioning=True,
        downscale_condition_contrib=True,
        dt_embed_num_timescales=4,
        atom_encoder_depth=1,
        atom_encoder_heads=2,
        r_max=4,
        s_max=2,
        num_method_types=17,
        num_contact_classes=5,
        coupling_transition_expansion_factor=2,
    )


def _make_tiny_bioemu2_weights(config: BioEmu2Config, seed: int = 29) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)
    weights: dict[str, mx.array] = {}
    for key, (shape, _dtype) in expected_bioemu2_tensor_specs(config).items():
        if key.endswith(".taus"):
            arr = np.exp(np.linspace(-2.0, 1.0, shape[0], dtype=np.float64)).astype(np.float32)
        elif key.endswith(".quality_factors"):
            arr = np.linspace(0.5, 2.0, shape[0], dtype=np.float64).astype(np.float32)
        else:
            arr = rng.normal(0.0, 0.10, size=shape).astype(np.float32)
        weights[key] = mx.array(arr, dtype=mx.float32)
    return weights


def _rotation_between(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    u = src / np.linalg.norm(src)
    v = dst / np.linalg.norm(dst)
    cross = np.cross(u, v)
    dot = float(np.dot(u, v))
    if np.linalg.norm(cross) < 1.0e-12:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(u[1]) > 0.9:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = axis - np.dot(axis, u) * u
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + skew + skew @ skew / (1.0 + dot)


def _build_extended_chain_coords(sequence: str) -> np.ndarray:
    """Place canonical heavy-atom templates in a clash-free trans-extended chain."""
    clean_seq = validate_protein_sequence(sequence)
    blocks: list[np.ndarray] = []
    prev_c: np.ndarray | None = None
    for res_idx, letter in enumerate(clean_seq):
        res_name = LETTER_TO_RESNAME[letter]
        tmpl = CANONICAL_RESIDUE_TEMPLATES[res_name]
        raw = np.asarray(tmpl.coords, dtype=np.float64)
        n_idx = tmpl.atom_names.index("N")
        c_idx = tmpl.atom_names.index("C")
        rot = _rotation_between(raw[c_idx] - raw[n_idx], np.array([1.0, 0.0, 0.0]))
        rotated = raw @ rot.T
        if res_idx % 2 == 1:
            rotated = rotated @ np.diag([1.0, -1.0, -1.0]).T
        if prev_c is None:
            shift = -rotated[n_idx]
        else:
            shift = prev_c + np.array([1.33, 0.0, 0.0]) - rotated[n_idx]
        placed = rotated + shift[None, :]
        blocks.append(placed)
        prev_c = placed[c_idx]
    return np.concatenate(blocks, axis=0)


# ===========================================================================
# DELIVERABLE A: PET-MAD Classical MM Coupling Tests
# ===========================================================================


def test_pet_element_symbols_cover_all_pet_mad_atomic_types() -> None:
    assert PET_ELEMENT_SYMBOLS == PREP_PET_ELEMENT_SYMBOLS
    assert isinstance(PET_ELEMENT_SYMBOLS, frozenset)
    assert len(PET_ELEMENT_SYMBOLS) == 102

    checkpoint_types = PET_CHECKPOINTS["pet-mad-xs-v1.6.0"].atomic_types
    assert checkpoint_types == tuple(range(1, 103))
    observed_z = {_ALL_SYMBOL_TO_Z[sym] for sym in PET_ELEMENT_SYMBOLS}
    assert observed_z == set(checkpoint_types)

    for heavy in ("Fe", "Zn", "Mg", "Ca", "Cu", "Mn", "Se", "Pt", "Au", "U", "No"):
        assert heavy in PET_ELEMENT_SYMBOLS
        assert _normalize_element_symbol(heavy.upper()) == heavy
        assert _normalize_element_symbol(heavy.lower()) == heavy
    assert "Lr" not in PET_ELEMENT_SYMBOLS


def test_strippers_support_pet_elements_including_transition_metals() -> None:
    zn_sys = _build_metal_solute_in_water_system(metal_symbol="ZN", with_pme=True)
    solute = np.arange(8, dtype=np.int64)

    with pytest.raises(SoluteStripError, match="elements"):
        strip_solute_internal_terms(zn_sys, solute, allowed_elements=ACEFF2_ELEMENT_SYMBOLS)
    with pytest.raises(SoluteStripError, match="elements"):
        strip_covalent_active_region(zn_sys, solute, allowed_elements=ACEFF2_ELEMENT_SYMBOLS)

    stripped_solute = strip_solute_internal_terms(
        zn_sys,
        solute,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
    )
    assert stripped_solute.metadata.protocol_metadata["mlmm"]["solute_indices"] == solute.tolist()

    stripped_cov = strip_covalent_active_region(
        zn_sys,
        solute,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
    )
    meta = stripped_cov.metadata.protocol_metadata["covalent_mlmm"]
    assert meta["schema"] == COVALENT_STRIP_SCHEMA
    assert meta["link_bonds"] == []

    metallo = _build_metalloenzyme_covalent_system(with_pme=True)
    active = np.arange(4, 11, dtype=np.int64)
    with pytest.raises(SoluteStripError, match="elements"):
        strip_covalent_active_region(metallo, active, allowed_elements=ACEFF2_ELEMENT_SYMBOLS)
    stripped_metallo = strip_covalent_active_region(
        metallo,
        active,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
    )
    assert len(stripped_metallo.metadata.protocol_metadata["covalent_mlmm"]["link_bonds"]) == 2


@pytest.mark.parametrize("pbc_opt", [None, [False, False, False]])
def test_pet_whole_molecule_metal_mlmm_fd_fp64_fp32_and_units(pbc_opt) -> None:
    weights = _make_synthetic_pet_weights(seed=13)
    full = _build_metal_solute_in_water_system(metal_symbol="Zn", with_pme=True)
    active = np.arange(8, dtype=np.int64)
    active_z = np.array([30, 7, 1, 1, 8, 1, 6, 1], dtype=np.int32)

    pet_f64 = PETForceTerm(weights, active_z, pbc=pbc_opt, dtype=mx.float64)
    mlmm_f64 = build_covalent_mlmm_system(
        full,
        active,
        pet_f64,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        require_production=True,
    )
    assert isinstance(mlmm_f64, CovalentMLMMSystem)
    assert len(mlmm_f64.mlmm_force_term.link_specs) == 0
    assert mlmm_f64.force_terms == (*mlmm_f64.classical_force_terms, mlmm_f64.mlmm_force_term)
    assert mlmm_f64.mlmm_force_term.energy_scale == 1.0
    assert mlmm_f64.mlmm_force_term.length_scale == 1.0

    cell = mlmm_f64.system.cell
    pos_f64 = np.asarray(mlmm_f64.stripped_prepared.positions, dtype=np.float64)
    e_f64, f_f64 = mlmm_f64.mlmm_force_term.energy_forces(mx.array(pos_f64, dtype=mx.float64), cell)
    fd_f64 = _central_fd_forces(
        lambda r: mlmm_f64.mlmm_force_term.potential_energy(r, cell=cell),
        pos_f64,
        eps=1.0e-5,
    )
    analytic_f64 = np.asarray(f_f64, dtype=np.float64)
    assert float(np.max(np.abs(analytic_f64 - fd_f64))) < 1.0e-6
    assert np.all(analytic_f64[8:] == 0.0)
    assert float(np.linalg.norm(analytic_f64[0])) > 1.0e-2
    # Translational invariance (total force sum vanishes).
    assert float(np.max(np.abs(np.sum(analytic_f64, axis=0)))) < 1.0e-10

    # Periodic wrapping across the box boundary preserves energy and forces.
    box = np.asarray(full.cell_lengths, dtype=np.float64)
    wrapped = np.mod(pos_f64 + np.array([12.4, -11.9, 13.1]), box)
    e_wrap, f_wrap = mlmm_f64.mlmm_force_term.energy_forces(
        mx.array(wrapped, dtype=mx.float64), cell
    )
    assert float(e_wrap.item()) == pytest.approx(float(e_f64.item()), abs=1.0e-10)
    np.testing.assert_allclose(np.asarray(f_wrap, dtype=np.float64), analytic_f64, atol=1.0e-10)

    # FP32 sanity matches FP64 closely.
    pet_f32 = PETForceTerm(weights, active_z, pbc=pbc_opt, dtype=mx.float32)
    mlmm_f32 = build_covalent_mlmm_system(
        full,
        active,
        pet_f32,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        require_production=True,
    )
    e_f32, f_f32 = mlmm_f32.mlmm_force_term.energy_forces(mx.array(pos_f64, dtype=mx.float32), cell)
    assert float(e_f32.item()) == pytest.approx(float(e_f64.item()), rel=1.0e-4, abs=1.0e-3)
    np.testing.assert_allclose(
        np.asarray(f_f32, dtype=np.float64), analytic_f64, rtol=1.0e-3, atol=1.0e-3
    )

    # Nanometer system units auto-scale positions (x10) and forces (x10) with energy unchanged.
    nm_units = MDUnitSystem(coordinates="nanometer", energy="kilojoule_per_mole")
    term_nm = CovalentMLMMForceTerm(
        PETForceTerm(weights, active_z, pbc=pbc_opt, dtype=mx.float64),
        active,
        (),
        atom_count=full.atom_count,
        atomic_numbers=active_z,
        active_bonds=mlmm_f64.stripped_prepared.metadata.protocol_metadata["covalent_mlmm"][
            "active_bonds"
        ],
        units=nm_units,
    )
    assert term_nm.energy_scale == 1.0
    assert term_nm.length_scale == pytest.approx(10.0)
    cell_nm = Cell.orthorhombic(box / 10.0)
    e_nm, f_nm = term_nm.energy_forces(mx.array(pos_f64 / 10.0, dtype=mx.float64), cell=cell_nm)
    assert float(e_nm.item()) == pytest.approx(float(e_f64.item()), rel=1.0e-12, abs=1.0e-10)
    np.testing.assert_allclose(
        np.asarray(f_nm, dtype=np.float64), 10.0 * analytic_f64, rtol=1.0e-10, atol=1.0e-9
    )


def test_pet_covalent_bonded_metalloenzyme_fd_fp64_fp32_and_fail_closed() -> None:
    weights = _make_synthetic_pet_weights(seed=23)
    full = _build_metalloenzyme_covalent_system(with_pme=True)
    active = np.arange(4, 11, dtype=np.int64)
    # Active [C, S, H, Fe, N, C, H] + two capping H link atoms on cuts (4, 2) and (9, 11).
    qm_z = np.array([6, 16, 1, 26, 7, 6, 1, 1, 1], dtype=np.int32)

    pet_f64 = PETForceTerm(weights, qm_z, pbc=[False, False, False], dtype=mx.float64)
    mlmm_f64 = build_covalent_mlmm_system(
        full,
        active,
        pet_f64,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        link_scale=0.723,
        charge_scheme="shift",
        require_production=True,
    )
    assert len(mlmm_f64.mlmm_force_term.link_specs) == 2
    assert {spec.m1_global for spec in mlmm_f64.mlmm_force_term.link_specs} == {2, 11}
    assert abs(float(np.sum(mlmm_f64.stripped_prepared.charges, dtype=np.float64))) < 1.0e-6

    cell = mlmm_f64.system.cell
    pos_f64 = np.asarray(mlmm_f64.stripped_prepared.positions, dtype=np.float64)
    e_f64, f_f64 = mlmm_f64.mlmm_force_term.energy_forces(mx.array(pos_f64, dtype=mx.float64), cell)
    fd_f64 = _central_fd_forces(
        lambda r: mlmm_f64.mlmm_force_term.potential_energy(r, cell=cell),
        pos_f64,
        eps=1.0e-5,
    )
    analytic_f64 = np.asarray(f_f64, dtype=np.float64)
    assert float(np.max(np.abs(analytic_f64 - fd_f64))) < 1.0e-6

    # Nonzero forces on active atoms and both M1 boundary hosts (2 and 11), zero elsewhere.
    active_and_m1 = set(active.tolist()) | {2, 11}
    for idx in range(full.atom_count):
        if idx in active_and_m1:
            assert float(np.linalg.norm(analytic_f64[idx])) > 1.0e-2
        else:
            assert np.all(analytic_f64[idx] == 0.0)
    assert float(np.max(np.abs(np.sum(analytic_f64, axis=0)))) < 1.0e-10

    # FP32 sanity matches FP64 closely.
    pet_f32 = PETForceTerm(weights, qm_z, pbc=None, dtype=mx.float32)
    mlmm_f32 = build_covalent_mlmm_system(
        full,
        active,
        pet_f32,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        require_production=True,
    )
    e_f32, f_f32 = mlmm_f32.mlmm_force_term.energy_forces(mx.array(pos_f64, dtype=mx.float32), cell)
    assert float(e_f32.item()) == pytest.approx(float(e_f64.item()), rel=1.0e-4, abs=1.0e-3)
    np.testing.assert_allclose(
        np.asarray(f_f32, dtype=np.float64), analytic_f64, rtol=1.0e-3, atol=1.0e-3
    )

    # Periodic PETForceTerm must fail closed inside CovalentMLMMForceTerm.
    periodic_pet = PETForceTerm(weights, qm_z, pbc=[True, True, True], dtype=mx.float32)
    with pytest.raises(ValueError, match="periodic pbc"):
        build_covalent_mlmm_system(
            full,
            active,
            periodic_pet,
            allowed_elements=PET_ELEMENT_SYMBOLS,
            expected_charge=0,
        )


@pytest.mark.parametrize("kind", ["whole_molecule", "covalent_bonded"])
def test_pet_mlmm_minimize_nvt_and_nve_energy_conservation(kind: str) -> None:
    weights = _make_synthetic_pet_weights(seed=37)
    if kind == "whole_molecule":
        full = _build_metal_solute_in_water_system(metal_symbol="Zn", with_pme=True)
        active = np.arange(8, dtype=np.int64)
        qm_z = np.array([30, 7, 1, 1, 8, 1, 6, 1], dtype=np.int32)
    else:
        full = _build_metalloenzyme_covalent_system(with_pme=True)
        active = np.arange(4, 11, dtype=np.int64)
        qm_z = np.array([6, 16, 1, 26, 7, 6, 1, 1, 1], dtype=np.int32)

    pet_term = PETForceTerm(weights, qm_z, pbc=None, dtype=mx.float32)
    mlmm = build_covalent_mlmm_system(
        full,
        active,
        pet_term,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        require_production=True,
    )
    assert mlmm.constraints is None
    cell = mlmm.system.cell
    assert cell is not None

    # 1. Energy minimization lowers total potential energy.
    min_res = minimize_energy(
        mlmm.system.positions,
        mlmm.force_terms,
        cell=cell,
        max_steps=10,
        neighbor_manager=NeighborListManager(cell, cutoff=9.0, skin=1.5),
        method="l-bfgs",
    )
    e_hist = np.asarray(min_res.energy_history, dtype=np.float64)
    assert np.all(np.isfinite(e_hist))
    assert float(e_hist[-1]) <= float(e_hist[0]) + 1.0e-3

    # 2. Short NVT thermalization (150 K).
    nvt = simulate_nvt(
        min_res.positions,
        mlmm.system.velocities,
        masses=mlmm.system.masses,
        force_terms=mlmm.force_terms,
        thermostat=LangevinThermostat(temperature=150.0, friction=2.0, seed=19),
        config=mlmm.simulation_config(dt=0.0004, steps=15, sample_interval=5),
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=9.0, skin=1.5),
    )
    assert np.all(np.isfinite(np.asarray(nvt.final_state.positions)))
    assert float(np.asarray(nvt.temperature)[-1]) > 0.0

    # 3. Short NVE trajectory verifies conservative hybrid energy.
    nve = simulate_nve(
        nvt.final_state.positions,
        nvt.final_state.velocities,
        masses=mlmm.system.masses,
        force_terms=mlmm.force_terms,
        config=mlmm.simulation_config(dt=0.00025, steps=30, sample_interval=5),
        cell=cell,
        neighbor_manager=NeighborListManager(cell, cutoff=9.0, skin=1.5),
    )
    total_e = np.asarray(nve.total_energy, dtype=np.float64)
    kin_e = np.asarray(nve.kinetic_energy, dtype=np.float64)
    assert np.all(np.isfinite(total_e))
    max_drift = float(np.max(np.abs(total_e - total_e[0])))
    scale = max(1.0, float(np.max(np.abs(kin_e))))
    assert max_drift / scale < 5.0e-3


# ===========================================================================
# DELIVERABLE B: BioEmu-2 General Sequence Entry & Builder Bridge Tests
# ===========================================================================


def test_bioemu2_features_all_20_amino_acids_validation_and_chignolin_parity() -> None:
    all_20 = "ACDEFGHIKLMNPQRSTVWY"
    feats = build_bioemu2_features(all_20, mode="structure", window_size=32)
    assert feats.sequence == all_20
    assert feats.num_tokens == 20
    assert len(CANONICAL_AMINO_ACIDS) == 20
    assert len(CANONICAL_RESIDUE_TEMPLATES) == 20
    assert feats.num_atoms == sum(
        len(CANONICAL_HEAVY_ATOMS[LETTER_TO_RESNAME[ch]]) for ch in all_20
    )
    assert feats.num_atoms_padded % 32 == 0
    assert feats.num_atoms_padded >= feats.num_atoms
    # Verify sulfur atoms present for CYS and MET and Boltz token IDs cover 2..21.
    assert set(feats.atom_elements) == {6, 7, 8, 16}
    assert set(feats.res_type[0].tolist()) == set(range(2, 22))
    assert feats.msa.shape == (1, 1, 20, 33)
    assert np.array_equal(feats.profile, feats.msa[:, 0, :, :])

    # Geometry diagnostics succeed across all 20 canonical amino acids including C-S bonds.
    ext_coords = _build_extended_chain_coords(all_20)
    geom = evaluate_protein_geometry(feats, ext_coords)
    assert geom["all_finite"] is True
    assert geom["bonds_out_of_window"] == 0
    assert geom["severe_clashes_lt_1_2A"] == 0
    assert geom["geometry_windows_passed"] is True

    # Chignolin parity: build_bioemu2_features matches build_chignolin_features bit-for-bit.
    chig_old = build_chignolin_features(mode="equilibrium", padded_atoms=128)
    chig_new = build_bioemu2_features(CHIGNOLIN_SEQUENCE, mode="equilibrium", padded_atoms=128)
    for field in fields(chig_old):
        v1 = getattr(chig_old, field.name)
        v2 = getattr(chig_new, field.name)
        if isinstance(v1, np.ndarray):
            assert np.array_equal(v1, v2), f"mismatch on {field.name}"
        else:
            assert v1 == v2, f"mismatch on {field.name}"

    # Sequence validation rejects empty, whitespace, unknown, gap, digit, and non-string inputs.
    for bad_seq in ("", "   ", "AEGLX", "AEG-KV", "AEGLK1", "AEG*KV", "AEG LKV", "AEGBKV"):
        with pytest.raises(ValueError):
            build_bioemu2_features(bad_seq)
    with pytest.raises(ValueError):
        validate_protein_sequence(123)  # type: ignore[arg-type]


def test_load_a3m_msa_and_multi_row_msa_features(tmp_path: Path) -> None:
    a3m_text = "\n".join(
        [
            "#6\t1",
            "",
            ">query",
            "AEG",
            "LKV",
            ">homolog_with_insertions",
            "AEggGL.KggVtt",
            ">homolog_gap_and_unknown",
            "A-GXKV",
            ">homolog_ambiguous_B",
            "AEBLKV",
            ">extra_row",
            "AEGLKI",
        ]
    )
    a3m_path = tmp_path / "sample.a3m"
    a3m_path.write_text(a3m_text + "\n", encoding="utf-8")

    query, msa_rows = load_a3m_msa(a3m_path)
    assert query == "AEGLKV"
    assert msa_rows == ["AEGLKV", "AEggGLKggVtt", "A-GXKV", "AEXLKV", "AEGLKI"]

    query_stripped, msa_stripped = load_a3m_msa(a3m_path, preserve_insertions=False)
    assert query_stripped == "AEGLKV"
    assert msa_stripped == ["AEGLKV", "AEGLKV", "A-GXKV", "AEXLKV", "AEGLKI"]

    query_capped, msa_capped = load_a3m_msa(a3m_path, max_sequences=3)
    assert query_capped == "AEGLKV"
    assert msa_capped == ["AEGLKV", "AEggGLKggVtt", "A-GXKV"]

    feats = build_bioemu2_features(
        query_capped,
        msa_sequences=msa_capped,
        mode="equilibrium",
        window_size=4,
    )
    assert feats.msa.shape == (1, 3, 6, 33)
    assert feats.msa_mask.shape == (1, 3, 6)
    assert np.all(feats.msa_mask)
    assert feats.msa[0, 2, 1, MSA_GAP_TOKEN_ID] == 1.0
    assert feats.msa[0, 2, 3, MSA_UNK_TOKEN_ID] == 1.0
    assert feats.msa[0, 0, 0, LETTER_TO_TOKEN_ID["A"]] == 1.0
    np.testing.assert_allclose(
        feats.profile,
        np.mean(feats.msa, axis=1, dtype=np.float64).astype(np.float32),
        atol=1.0e-7,
    )
    # Lowercase A3M insertions preserved by load_a3m_msa populate deletion features directly.
    assert feats.has_deletion[0, 1, 2] == 1.0
    assert feats.has_deletion[0, 1, 5] == 1.0
    assert feats.has_deletion[0, 0, 2] == 0.0
    expected_del_2 = (2.0 / np.pi) * np.arctan(2.0 / 3.0)
    expected_mean_2 = (2.0 / np.pi) * np.arctan((2.0 / 3.0) / 3.0)
    assert float(feats.deletion_value[0, 1, 2]) == pytest.approx(expected_del_2, rel=1e-6)
    assert float(feats.deletion_mean[0, 2]) == pytest.approx(expected_mean_2, rel=1e-6)

    feats_stripped = build_bioemu2_features(
        query_stripped,
        msa_sequences=msa_stripped,
        mode="equilibrium",
        window_size=4,
    )
    assert np.all(feats_stripped.has_deletion == 0.0)

    # Raw A3M rows passed directly to build_bioemu2_features populate deletion features.
    feats_raw = build_bioemu2_features(
        "AEGLKV",
        msa_sequences=["AEGLKV", "AEGgggLKV"],
        mode="structure",
        window_size=4,
    )
    assert feats_raw.has_deletion[0, 1, 3] == 1.0
    assert feats_raw.has_deletion[0, 0, 3] == 0.0
    expected_del_val = (2.0 / np.pi) * np.arctan(3.0 / 3.0)
    expected_del_mean = (2.0 / np.pi) * np.arctan(1.5 / 3.0)
    assert float(feats_raw.deletion_value[0, 1, 3]) == pytest.approx(expected_del_val, rel=1.0e-6)
    assert float(feats_raw.deletion_mean[0, 3]) == pytest.approx(expected_del_mean, rel=1.0e-6)

    # Malformed A3M inputs fail closed.
    bad_len = tmp_path / "bad_len.a3m"
    bad_len.write_text(">q\nAEGLKV\n>short\nAEGL\n", encoding="utf-8")
    with pytest.raises(ValueError, match="aligned length"):
        load_a3m_msa(bad_len)

    bad_char = tmp_path / "bad_char.a3m"
    bad_char.write_text(">q\nAEGLKV\n>bad\nAEG?KV\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid aligned character"):
        load_a3m_msa(bad_char)

    no_header = tmp_path / "no_header.a3m"
    no_header.write_text("AEGLKV\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_a3m_msa(no_header)

    with pytest.raises(ValueError, match="max_sequences"):
        load_a3m_msa(a3m_path, max_sequences=0)


@pytest.mark.parametrize("sequence", ["A", "AEGLKV", "MKTAYIAKQRQISF"])
def test_bioemu2_synthetic_model_arbitrary_lengths_and_msa_sensitivity(
    sequence: str,
    tmp_path: Path,
) -> None:
    cfg = _tiny_bioemu2_config()
    weights = _make_tiny_bioemu2_weights(cfg, seed=41)
    win = cfg.atoms_per_window_queries

    feats_q = build_bioemu2_features(sequence, mode="equilibrium", window_size=win)
    trunk_q = compute_trunk_embeddings(feats_q, weights, cfg, num_steps_recycle=1)
    ctx_q = compute_static_context(feats_q, trunk_q, weights, cfg)
    assert trunk_q.s_trunk.shape == (1, len(sequence), cfg.token_s)
    assert trunk_q.z_trunk.shape == (1, len(sequence), len(sequence), cfg.token_z)
    assert ctx_q.c_atom.shape == (1, feats_q.num_atoms_padded, cfg.atom_s)

    diag = run_edm_sampler(
        feats_q,
        trunk_q,
        ctx_q,
        weights,
        cfg,
        num_samples=2,
        seed=5,
        num_steps=3,
        mode="equilibrium",
    )
    assert diag.coords.shape == (2, feats_q.num_atoms_padded, 3)
    assert np.all(np.isfinite(np.asarray(diag.coords)))

    # Padding invariance across padded_atoms increments.
    feats_padded = build_bioemu2_features(
        sequence,
        mode="equilibrium",
        window_size=win,
        padded_atoms=feats_q.num_atoms_padded + 2 * win,
    )
    trunk_p = compute_trunk_embeddings(feats_padded, weights, cfg, num_steps_recycle=1)
    assert float(np.max(np.abs(np.asarray(trunk_q.s_trunk) - np.asarray(trunk_p.s_trunk)))) < 1e-4

    # Multi-row A3M MSA alters trunk embeddings vs query-only and runs ensemble cleanly.
    if len(sequence) >= 6:
        homolog_1 = sequence[0] + "-" + sequence[2:-1] + "X"
        homolog_2 = "G" + sequence[1:]
        a3m_file = tmp_path / f"{sequence}.a3m"
        a3m_file.write_text(
            f">query\n{sequence}\n>h1\n{homolog_1[:2]}aa{homolog_1[2:]}\n>h2\n{homolog_2}\n",
            encoding="utf-8",
        )
        q_seq, msa_rows = load_a3m_msa(a3m_file)
        assert q_seq == sequence
        feats_msa = build_bioemu2_features(
            q_seq, msa_sequences=msa_rows, mode="equilibrium", window_size=win
        )
        trunk_msa = compute_trunk_embeddings(feats_msa, weights, cfg, num_steps_recycle=1)
        assert float(
            np.max(np.abs(np.asarray(trunk_msa.s_trunk) - np.asarray(trunk_q.s_trunk)))
        ) > 1.0e-4

        ens = sample_bioemu2_ensemble(
            feats_msa,
            weights,
            cfg,
            total_samples=2,
            batch_size=1,
            mode="equilibrium",
            num_steps=2,
            num_recycles=0,
            seed=9,
        )
        assert ens.coords.shape == (2, feats_msa.num_atoms_padded, 3)
        assert np.all(np.isfinite(ens.coords))

    # Reusing a mismatched-length trunk fails closed cleanly.
    if len(sequence) != 6:
        feats_other = build_bioemu2_features("AEGLKV", mode="equilibrium", window_size=win)
        with pytest.raises(ValueError, match="token length"):
            compute_static_context(feats_other, trunk_q, weights, cfg)


def test_bioemu2_bridge_all_layouts_and_prepare_pdb_end_to_end(tmp_path: Path) -> None:
    cfg = _tiny_bioemu2_config()
    weights = _make_tiny_bioemu2_weights(cfg, seed=53)
    win = cfg.atoms_per_window_queries

    # 1. Run synthetic BioEmu-2 model on an arbitrary non-Chignolin sequence with A3M MSA.
    a3m_path = tmp_path / "aeglkv.a3m"
    a3m_path.write_text(
        ">query\nAEGLKV\n>h1\nAEgg-LKV\n>h2\nADGXKI\n",
        encoding="utf-8",
    )
    query_seq, msa_rows = load_a3m_msa(a3m_path)
    feats = build_bioemu2_features(
        query_seq, msa_sequences=msa_rows, mode="structure", window_size=win
    )
    trunk = compute_trunk_embeddings(feats, weights, cfg, num_steps_recycle=0)
    ctx = compute_static_context(feats, trunk, weights, cfg)

    # Full reverse diffusion sample converts cleanly to Structure and PDB.
    sampled = run_edm_sampler(
        feats, trunk, ctx, weights, cfg, num_samples=1, seed=7, num_steps=3, mode="structure"
    )
    sampled_struct = bioemu2_sample_to_structure(
        query_seq,
        np.asarray(sampled.coords[0]),
        atom_mask=feats.atom_mask[0],
        chain_id="B",
    )
    assert sampled_struct.residue_count == 6
    assert sampled_struct.atom_count == feats.num_atoms
    assert sampled_struct.chains[0].chain_id == "B"
    assert tuple(res.name for res in sampled_struct.residues()) == (
        "ALA", "GLU", "GLY", "LEU", "LYS", "VAL",
    )

    # Low-noise denoise_step from an extended chain preserves intact peptide geometry
    # while routing real synthetic BioEmu-2 model outputs straight into prepare_pdb!
    ext_coords = _build_extended_chain_coords(query_seq)
    padded_in = np.zeros((1, feats.num_atoms_padded, 3), dtype=np.float32)
    padded_in[0, : feats.num_atoms] = ext_coords.astype(np.float32)
    denoised = denoise_step(
        feats,
        trunk,
        ctx,
        mx.array(padded_in, dtype=mx.float32),
        mx.array([0.02], dtype=mx.float32),
        weights,
        cfg,
    ).denoised_coords
    mx.eval(denoised)
    heavy_sample = np.asarray(denoised[0], dtype=np.float64)

    # 2. Heavy flat layout -> Structure -> write_bioemu2_pdb -> prepare_pdb(solvate=True).
    heavy_struct = bioemu2_sample_to_structure(
        query_seq,
        heavy_sample,
        atom_mask=feats.atom_mask[0],
        atom_layout="heavy",
    )
    assert heavy_struct.atom_count == feats.num_atoms
    assert len(heavy_struct.bonds) > 0
    heavy_pdb = write_bioemu2_pdb(
        query_seq,
        heavy_sample,
        tmp_path / "aeglkv_heavy.pdb",
        atom_mask=feats.atom_mask[0],
    )
    assert heavy_pdb.is_file()
    prepared_heavy = prepare_pdb(
        heavy_pdb,
        solvate=True,
        padding=6.0,
        ionic_strength_m=0.0,
        nonbonded_cutoff=6.0,
        seed=7,
    )
    prepared_heavy.validate()
    assert int(np.sum(prepared_heavy.water_mask)) > 0
    assert int(np.sum(prepared_heavy.symbols == "H")) > 0
    assert abs(float(np.sum(prepared_heavy.charges, dtype=np.float64))) < 1.0e-4
    bundle_heavy = build_mlx_simulation_bundle(prepared_heavy, require_production=True)
    assert bundle_heavy.system.cell is not None
    assert len(bundle_heavy.force_terms) >= 2

    # 3. Atom37 layout -> Structure -> write_bioemu2_pdb -> prepare_pdb(solvate=True).
    atom37_idx = {name: idx for idx, name in enumerate(ATOM37_NAMES)}
    atom37_pos = np.zeros((len(query_seq), 37, 3), dtype=np.float64)
    atom37_mask = np.zeros((len(query_seq), 37), dtype=bool)
    offset = 0
    for res_idx, letter in enumerate(query_seq):
        res_name = LETTER_TO_RESNAME[letter]
        for atom_name in CANONICAL_HEAVY_ATOMS[res_name]:
            slot = atom37_idx[atom_name]
            atom37_pos[res_idx, slot] = heavy_sample[offset]
            atom37_mask[res_idx, slot] = True
            offset += 1

    struct_37 = bioemu2_sample_to_structure(
        query_seq,
        atom37_pos,
        atom_mask=atom37_mask,
        atom_layout="atom37",
    )
    assert struct_37.atom_count == feats.num_atoms
    assert len(struct_37.bonds) == len(heavy_struct.bonds)
    pdb_37 = write_bioemu2_pdb(
        query_seq,
        atom37_pos,
        tmp_path / "aeglkv_atom37.pdb",
        atom_mask=atom37_mask,
    )
    prepared_37 = prepare_pdb(
        pdb_37,
        solvate=True,
        padding=6.0,
        ionic_strength_m=0.0,
        nonbonded_cutoff=6.0,
        seed=7,
    )
    prepared_37.validate()
    assert prepared_37.atom_count == prepared_heavy.atom_count

    # 4. Backbone-only layout (L, 4, 3) -> Structure -> write_bioemu2_pdb -> prepare_pdb rebuilds!
    backbone_pos = np.zeros((len(query_seq), 4, 3), dtype=np.float64)
    for res_idx in range(len(query_seq)):
        for bb_idx, bb_name in enumerate(BACKBONE_ATOM_NAMES):
            backbone_pos[res_idx, bb_idx] = atom37_pos[res_idx, atom37_idx[bb_name]]

    struct_bb = bioemu2_sample_to_structure(
        query_seq,
        backbone_pos,
        atom_layout="backbone",
    )
    assert struct_bb.atom_count == 4 * len(query_seq)
    assert len(struct_bb.bonds) == 3 * len(query_seq) + (len(query_seq) - 1)
    pdb_bb = write_bioemu2_pdb(
        query_seq,
        backbone_pos,
        tmp_path / "aeglkv_backbone.pdb",
        atom_layout="backbone",
    )
    prepared_bb = prepare_pdb(
        pdb_bb,
        rebuild_missing_atoms=True,
        solvate=True,
        padding=6.0,
        ionic_strength_m=0.0,
        nonbonded_cutoff=6.0,
        seed=7,
    )
    prepared_bb.validate()
    assert int(np.sum(prepared_bb.water_mask)) > 0
    assert prepared_bb.metadata.source["builder_summary"]["rebuilt_heavy_residue_count"] == 5
    bundle_bb = build_mlx_simulation_bundle(prepared_bb, require_production=True)
    assert len(bundle_bb.force_terms) >= 2

    # 5. Longer L=14 sequence end-to-end write_bioemu2_pdb -> prepare_pdb(solvate=True).
    seq14 = "MKTAYIAKQRQISF"
    coords14 = _build_extended_chain_coords(seq14)
    pdb14 = write_bioemu2_pdb(seq14, coords14, tmp_path / "seq14.pdb", atom_layout="heavy")
    prep14 = prepare_pdb(
        pdb14,
        solvate=True,
        padding=6.0,
        ionic_strength_m=0.0,
        nonbonded_cutoff=6.0,
        seed=7,
    )
    prep14.validate()
    assert int(np.sum(prep14.water_mask)) > 0
    assert abs(float(np.sum(prep14.charges, dtype=np.float64))) < 1.0e-4

    # 6. Bridge validation fails closed on malformed layouts, masks, and bounds.
    with pytest.raises(ValueError, match="Unsupported atom_layout"):
        bioemu2_sample_to_structure(query_seq, backbone_pos, atom_layout="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Non-finite"):
        bad_bb = backbone_pos.copy()
        bad_bb[0, 0, 0] = np.nan
        bioemu2_sample_to_structure(query_seq, bad_bb, atom_layout="backbone")
    with pytest.raises(ValueError, match="bounds"):
        write_bioemu2_pdb(query_seq, backbone_pos + 20000.0, tmp_path / "oob.pdb")

    # 7. Auto and heavy layouts reject malformed 4D (1, 1, N, 3) consistently.
    heavy_4d = np.zeros((1, 1, len(query_seq) * 4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="heavy"):
        bioemu2_sample_to_structure(query_seq, heavy_4d, atom_layout="heavy")
    with pytest.raises(ValueError, match="Cannot infer atom_layout"):
        bioemu2_sample_to_structure(query_seq, heavy_4d, atom_layout="auto")


def test_bioemu2_template_chirality_and_static_context_guards() -> None:
    """Verify L-amino-acid CA, (2S,3S)-ILE CB, (2S,3R)-THR CB chirality and z_cond guards."""

    for res_name, tpl in CANONICAL_RESIDUE_TEMPLATES.items():
        coord_map = {
            name: np.asarray(xyz, dtype=np.float64)
            for name, xyz in zip(tpl.atom_names, tpl.coords, strict=True)
        }
        if "CB" in coord_map:
            det_ca = float(
                np.linalg.det(
                    np.stack(
                        [
                            coord_map["N"] - coord_map["CA"],
                            coord_map["C"] - coord_map["CA"],
                            coord_map["CB"] - coord_map["CA"],
                        ]
                    )
                )
            )
            assert det_ca > 2.0, f"{res_name} has inverted D-amino-acid CA chirality"

    ile = {
        name: np.asarray(xyz, dtype=np.float64)
        for name, xyz in zip(
            CANONICAL_RESIDUE_TEMPLATES["ILE"].atom_names,
            CANONICAL_RESIDUE_TEMPLATES["ILE"].coords,
            strict=True,
        )
    }
    det_ile_cb = float(
        np.linalg.det(
            np.stack(
                [
                    ile["CA"] - ile["CB"],
                    ile["CG1"] - ile["CB"],
                    ile["CG2"] - ile["CB"],
                ]
            )
        )
    )
    assert det_ile_cb > 2.0

    thr = {
        name: np.asarray(xyz, dtype=np.float64)
        for name, xyz in zip(
            CANONICAL_RESIDUE_TEMPLATES["THR"].atom_names,
            CANONICAL_RESIDUE_TEMPLATES["THR"].coords,
            strict=True,
        )
    }
    det_thr_cb = float(
        np.linalg.det(
            np.stack(
                [
                    thr["OG1"] - thr["CB"],
                    thr["CA"] - thr["CB"],
                    thr["CG2"] - thr["CB"],
                ]
            )
        )
    )
    assert det_thr_cb < -2.0

    # StaticContext.z_cond token-length mismatch fails closed.
    cfg = _tiny_bioemu2_config()
    weights = _make_tiny_bioemu2_weights(cfg, seed=71)
    feats_short = build_bioemu2_features(
        "AEGL",
        mode="structure",
        window_size=cfg.atoms_per_window_queries,
    )
    feats_long = build_bioemu2_features(
        "AEGLKV",
        mode="structure",
        window_size=cfg.atoms_per_window_queries,
    )
    trunk_long = compute_trunk_embeddings(feats_long, weights, cfg, num_steps_recycle=1)
    ctx_short = compute_static_context(
        feats_short,
        compute_trunk_embeddings(feats_short, weights, cfg, num_steps_recycle=1),
        weights,
        cfg,
    )
    # Match c_atom atom count while keeping wrong z_cond token dimension.
    bad_ctx = type(ctx_short)(
        z_cond=ctx_short.z_cond,
        c_atom=mx.zeros((1, feats_long.num_atoms_padded, cfg.atom_s), dtype=mx.float32),
        q_init=ctx_short.q_init,
        p_atom=ctx_short.p_atom,
    )
    with pytest.raises(ValueError, match="z_cond"):
        denoise_step(
            feats_long,
            trunk_long,
            bad_ctx,
            mx.zeros((1, feats_long.num_atoms_padded, 3), dtype=mx.float32),
            mx.array([1.0], dtype=mx.float32),
            weights,
            cfg,
        )


@pytest.mark.gpu
def test_pet_covalent_mlmm_and_bioemu2_general_sequence_metal_parity(monkeypatch) -> None:
    from tests.helpers.metal import metal_device

    # 1. Covalent PET-MAD ML/MM Metal parity against CPU.
    weights = _make_synthetic_pet_weights(seed=29)
    full = _build_metalloenzyme_covalent_system(with_pme=True)
    active = np.arange(4, 11, dtype=np.int64)
    qm_z = np.array([6, 16, 1, 26, 7, 6, 1, 1, 1], dtype=np.int32)
    pos = mx.array(np.asarray(full.positions, dtype=np.float32))

    pet_cpu = PETForceTerm(weights, qm_z, pbc=None, dtype=mx.float32)
    mlmm_cpu = build_covalent_mlmm_system(
        full,
        active,
        pet_cpu,
        allowed_elements=PET_ELEMENT_SYMBOLS,
        expected_charge=0,
        require_production=True,
    )
    e_cpu, f_cpu = mlmm_cpu.mlmm_force_term.energy_forces(pos, mlmm_cpu.system.cell)
    mx.eval(e_cpu, f_cpu)
    e_cpu_val = float(np.asarray(e_cpu))
    f_cpu_np = np.asarray(f_cpu, dtype=np.float64)

    # 2. General-sequence BioEmu-2 Metal parity against CPU.
    cfg = _tiny_bioemu2_config()
    bio_weights = _make_tiny_bioemu2_weights(cfg, seed=53)
    feats = build_bioemu2_features(
        "AEGLKV",
        mode="equilibrium",
        window_size=cfg.atoms_per_window_queries,
    )
    trunk_cpu = compute_trunk_embeddings(feats, bio_weights, cfg, num_steps_recycle=1)
    mx.eval(trunk_cpu.s_trunk, trunk_cpu.z_trunk)
    s_cpu = np.asarray(trunk_cpu.s_trunk, dtype=np.float64)

    with metal_device(monkeypatch):
        pet_gpu = PETForceTerm(weights, qm_z, pbc=None, dtype=mx.float32)
        mlmm_gpu = build_covalent_mlmm_system(
            full,
            active,
            pet_gpu,
            allowed_elements=PET_ELEMENT_SYMBOLS,
            expected_charge=0,
            require_production=True,
        )
        e_gpu, f_gpu = mlmm_gpu.mlmm_force_term.energy_forces(
            mx.array(np.asarray(full.positions, dtype=np.float32)),
            mlmm_gpu.system.cell,
        )
        mx.eval(e_gpu, f_gpu)
        e_gpu_val = float(np.asarray(e_gpu))
        f_gpu_np = np.asarray(f_gpu, dtype=np.float64)

        trunk_gpu = compute_trunk_embeddings(feats, bio_weights, cfg, num_steps_recycle=1)
        mx.eval(trunk_gpu.s_trunk, trunk_gpu.z_trunk)
        s_gpu = np.asarray(trunk_gpu.s_trunk, dtype=np.float64)

    np.testing.assert_allclose(e_gpu_val, e_cpu_val, rtol=1e-4, atol=5e-3)
    np.testing.assert_allclose(f_gpu_np, f_cpu_np, rtol=1e-3, atol=5e-3)
    np.testing.assert_allclose(s_gpu, s_cpu, rtol=1e-3, atol=5e-3)
