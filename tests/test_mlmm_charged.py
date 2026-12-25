"""Charged-solute ML/MM support and compile-safety tests.

Default tests run on CPU with fast synthetic TensorNet2 weights and require no
external checkpoints. One opt-in ``@pytest.mark.reference`` test verifies the
charged periodic Ewald coupling against OpenMM Reference.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlmm import (
    AceFFRespSoluteForceTerm,
    AceFFSoluteForceTerm,
    conformer_averaged_charges,
)
from mlx_atomistic.mm import molecule_identity_sha256
from mlx_atomistic.prep.mlmm import SoluteStripError, strip_solute_internal_terms
from mlx_atomistic.prep.runner import configure_prepared_pme
from mlx_atomistic.tensornet2 import AceFFForceTerm, TensorNet2Config, TensorNet2Weights
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.mlmm_alanine import (
    ALPHA,
    MESH,
    ORDER,
    REAL_CUTOFF,
    SOLUTE,
    artifact_from_disk,
    load_full_system,
)
from tests.helpers.mlmm_resp import (
    EV,
    OpenMMEwaldCoupling,
    direct_potential,
    reciprocal_potential,
)
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
    tensornet2_numpy_forces_fd,
    tensornet2_resp_numpy_forces,
    tensornet2_resp_numpy_forward,
)

BOX = np.array([30.0, 32.0, 34.0], dtype=np.float64)
ENERGY_LIMIT_EV = 2.0e-5
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
EWALD_DIFF_LIMIT_KJ_MOL = 2.0e-4
CHARGE_SUM_LIMIT_E = 1.0e-5


def _small_solute():
    """Return a connected 8-atom organic solute centered at the origin."""

    atomic_numbers = np.array([6, 6, 8, 8, 6, 8, 8, 1], dtype=np.int32)
    positions = np.array(
        [
            [0.00, 0.00, 0.00],
            [-1.50, 0.25, 0.10],
            [-2.15, 1.32, 0.15],
            [-2.08, -0.88, -0.02],
            [1.50, -0.22, -0.08],
            [2.16, -1.28, -0.14],
            [2.05, 0.90, 0.06],
            [0.02, 0.35, 1.04],
        ],
        dtype=np.float64,
    )
    positions -= positions.mean(axis=0)
    bonds = np.array(
        [[0, 1], [1, 2], [1, 3], [0, 4], [4, 5], [4, 6], [0, 7]],
        dtype=np.int64,
    )
    return positions, atomic_numbers, bonds


def _build_solvated_charged_box(total_charge: int, *, seed: int = 11):
    """Build a small periodic box with a charged solute, waters and counterions."""

    solute_pos, atomic_numbers, local_bonds = _small_solute()
    n_solute = solute_pos.shape[0]
    n_ions = abs(total_charge)
    ion_charge = -1.0 if total_charge > 0 else 1.0
    n_waters = 4
    atom_count = n_solute + n_ions + 3 * n_waters

    rng = np.random.default_rng(seed)
    active = rng.permutation(atom_count)[:n_solute]
    others = np.setdiff1d(np.arange(atom_count), active)

    positions = np.zeros((atom_count, 3), dtype=np.float64)
    positions[active] = solute_pos
    placed = [solute_pos]

    def _sample_point(min_dist: float) -> np.ndarray:
        for _ in range(5000):
            candidate = rng.uniform(-9.0, 9.0, size=(3,))
            existing = np.vstack(placed)
            if np.linalg.norm(existing - candidate, axis=1).min() > min_dist:
                return candidate
        raise RuntimeError("could not place non-overlapping atom")

    other_cursor = 0
    charges = np.zeros(atom_count, dtype=np.float64)
    for _ in range(n_ions):
        pt = _sample_point(2.8)
        idx = int(others[other_cursor])
        positions[idx] = pt
        charges[idx] = ion_charge
        placed.append(pt[None])
        other_cursor += 1

    oh_offsets = np.array(
        [[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]],
        dtype=np.float64,
    )
    water_charges = np.array([-0.834, 0.417, 0.417], dtype=np.float64)
    for _ in range(n_waters):
        center = _sample_point(3.2)
        water_pts = center + oh_offsets
        for offset_idx in range(3):
            idx = int(others[other_cursor])
            positions[idx] = water_pts[offset_idx]
            charges[idx] = water_charges[offset_idx]
            other_cursor += 1
        placed.append(water_pts)

    raw_solute_q = rng.normal(0.0, 0.25, size=n_solute)
    raw_solute_q += (float(total_charge) - raw_solute_q.sum()) / n_solute
    charges[active] = raw_solute_q
    # Round to FP32 and absorb the rounding residual on the first solute atom so
    # the stored FP32 charges still sum cleanly to total_charge.
    charges = charges.astype(np.float32).astype(np.float64)
    charges[active[0]] += float(total_charge) - charges[active].sum()
    charges = charges.astype(np.float32).astype(np.float64)

    wrapped = np.mod(positions + 0.5 * BOX, BOX).astype(np.float32)
    return {
        "positions": wrapped,
        "charges": charges,
        "solute_pos": solute_pos,
        "atomic_numbers": atomic_numbers,
        "active": active,
        "others": others,
        "bonds": active[local_bonds],
        "atom_count": atom_count,
    }


def _prepared_with_charged_solute(
    base,
    solute_charge: int,
    *,
    add_counterions: bool = True,
    reconfigure_pme: bool = True,
):
    """Clone the alanine explicit-water fixture with a charged solute and counterions."""

    n_base = base.atom_count
    n_ions = abs(solute_charge) if add_counterions else 0
    ion_charge = -1.0 if solute_charge > 0 else 1.0
    ion_symbol = "Cl" if solute_charge > 0 else "Na"
    ion_name = "CL" if solute_charge > 0 else "NA"
    ion_mass = 35.45 if solute_charge > 0 else 22.98977
    ion_sigma = 4.477 if solute_charge > 0 else 2.439
    ion_epsilon = 0.1489 if solute_charge > 0 else 0.3658

    charges = np.asarray(base.charges, dtype=np.float64).copy()
    charges[SOLUTE] += (float(solute_charge) - charges[SOLUTE].sum()) / SOLUTE.size
    charges = charges.astype(np.float32)
    residual = float(solute_charge) - float(np.sum(charges[SOLUTE], dtype=np.float64))
    charges[SOLUTE[0]] = np.float32(float(charges[SOLUTE[0]]) + residual)

    if n_ions == 0:
        updated = replace(base, charges=charges)
        if reconfigure_pme:
            return configure_prepared_pme(
                updated,
                cutoff=REAL_CUTOFF,
                alpha=ALPHA,
                grid_shape=MESH,
                interpolation_order=ORDER,
            )
        return updated

    box = np.asarray(base.cell_lengths, dtype=np.float64)
    existing = np.asarray(base.positions, dtype=np.float64)
    rng = np.random.default_rng(100 + solute_charge)
    ion_positions = []
    for _ in range(n_ions):
        for _ in range(5000):
            cand = rng.uniform(2.0, box - 2.0)
            all_pts = existing if not ion_positions else np.vstack([existing, *ion_positions])
            delta = all_pts - cand
            delta -= box * np.round(delta / box)
            if np.linalg.norm(delta, axis=1).min() > 2.2:
                ion_positions.append(cand[None])
                break
        else:
            raise RuntimeError("failed to place counterion without overlap")
    ion_pos_arr = np.vstack(ion_positions).astype(np.float32)

    def _append(arr, extra, dtype=None):
        arr_np = np.asarray(arr)
        out_dtype = arr_np.dtype if dtype is None else dtype
        return np.concatenate([arr_np.astype(out_dtype), np.asarray(extra, dtype=out_dtype)])

    max_res = int(np.asarray(base.residue_ids).max())
    max_mol = int(np.asarray(base.molecule_ids).max())
    water_mask = (
        np.asarray(base.water_mask, dtype=bool)
        if np.asarray(base.water_mask).size
        else np.zeros(n_base, dtype=bool)
    )
    ion_mask = (
        np.asarray(base.ion_mask, dtype=bool)
        if np.asarray(base.ion_mask).size
        else np.zeros(n_base, dtype=bool)
    )
    lipid_mask = (
        np.asarray(base.lipid_mask, dtype=bool)
        if np.asarray(base.lipid_mask).size
        else np.zeros(n_base, dtype=bool)
    )

    new_molecule_ids = _append(
        base.molecule_ids, np.arange(max_mol + 1, max_mol + 1 + n_ions), dtype=np.int32
    )
    new_atom_count = n_base + n_ions
    new_mol_count = int(new_molecule_ids.max()) + 1
    new_mol_hash = molecule_identity_sha256(new_molecule_ids, atom_count=new_atom_count)

    report = dict(base.metadata.compatibility_report)
    for key in ("supported_terms", "required_terms"):
        terms = list(report.get(key, ()))
        if "ion" not in terms:
            terms.append("ion")
        report[key] = terms
    selections = dict(base.metadata.selections)
    selections["molecule_count"] = new_mol_count
    selections["molecule_identity_sha256"] = new_mol_hash
    selections["ion_atom_count"] = int(ion_mask.sum()) + n_ions
    protocol_meta = dict(base.metadata.protocol_metadata)
    if "molecules" in protocol_meta:
        protocol_meta["molecules"] = {
            **protocol_meta["molecules"],
            "count": new_mol_count,
            "identity_sha256": new_mol_hash,
        }
    metadata = replace(
        base.metadata,
        compatibility_report=report,
        selections=selections,
        protocol_metadata=protocol_meta,
    )

    updated = replace(
        base,
        metadata=metadata,
        symbols=_append(base.symbols, [ion_symbol] * n_ions, dtype=str),
        atom_names=_append(base.atom_names, [ion_name] * n_ions, dtype=str),
        atom_types=_append(base.atom_types, [ion_name] * n_ions, dtype=str),
        residue_names=_append(base.residue_names, [ion_name] * n_ions, dtype=str),
        residue_ids=_append(base.residue_ids, np.arange(max_res + 1, max_res + 1 + n_ions)),
        chain_ids=_append(base.chain_ids, ["I"] * n_ions, dtype=str),
        positions=np.vstack([np.asarray(base.positions, dtype=np.float32), ion_pos_arr]),
        velocities=np.vstack(
            [np.asarray(base.velocities, dtype=np.float32), np.zeros((n_ions, 3), np.float32)]
        ),
        reference_positions=np.vstack(
            [np.asarray(base.reference_positions, dtype=np.float32), ion_pos_arr]
        ),
        masses=_append(base.masses, [ion_mass] * n_ions, dtype=np.float32),
        charges=_append(charges, [ion_charge] * n_ions, dtype=np.float32),
        sigma=_append(base.sigma, [ion_sigma] * n_ions, dtype=np.float32),
        epsilon=_append(base.epsilon, [ion_epsilon] * n_ions, dtype=np.float32),
        ligand_mask=_append(base.ligand_mask, [False] * n_ions, dtype=bool),
        receptor_mask=_append(base.receptor_mask, [False] * n_ions, dtype=bool),
        restraint_mask=_append(base.restraint_mask, [False] * n_ions, dtype=bool),
        water_mask=np.concatenate([water_mask, np.zeros(n_ions, dtype=bool)]),
        ion_mask=np.concatenate([ion_mask, np.ones(n_ions, dtype=bool)]),
        lipid_mask=np.concatenate([lipid_mask, np.zeros(n_ions, dtype=bool)]),
        molecule_ids=new_molecule_ids,
    )
    if reconfigure_pme:
        return configure_prepared_pme(
            updated,
            cutoff=REAL_CUTOFF,
            alpha=ALPHA,
            grid_shape=MESH,
            interpolation_order=ORDER,
        )
    return updated


@pytest.fixture(scope="module")
def alanine():
    return load_full_system()


@pytest.fixture(scope="module")
def synthetic_aceff():
    raw, state = make_synthetic_tensornet2_fixture(seed=17, coulomb_cutoff=None)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    return config, TensorNet2Weights.from_state_dict(arrays, config), raw, state


@pytest.fixture(scope="module")
def synthetic_resp():
    raw, state = make_synthetic_resp_fixture(seed=23)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    return config, TensorNet2Weights.from_state_dict(arrays, config), raw, state


@pytest.fixture(scope="module")
def resp_oracle(synthetic_resp):
    """Return a bounded FP64 RESP forward cache keyed on charge, active indices, and geometry."""

    _, _, raw, state = synthetic_resp

    @functools.lru_cache(maxsize=512)
    def evaluate(
        total_charge: int,
        active_bytes: bytes,
        atomic_numbers_bytes: bytes,
        coordinates_bytes: bytes,
    ) -> tuple[np.ndarray, np.ndarray]:
        del active_bytes
        atomic_numbers = np.frombuffer(atomic_numbers_bytes, dtype=np.int32)
        molecule = np.frombuffer(coordinates_bytes, dtype=np.float64).reshape(-1, 3)
        energy, charges = tensornet2_resp_numpy_forward(
            raw,
            state,
            atomic_numbers,
            molecule,
            q=np.array([float(total_charge)]),
        )
        energy_arr = np.asarray(energy, dtype=np.float64)
        charges_arr = np.asarray(charges, dtype=np.float64)
        energy_arr.setflags(write=False)
        charges_arr.setflags(write=False)
        return energy_arr, charges_arr

    def call(
        atomic_numbers: np.ndarray,
        active_indices: np.ndarray,
        molecule: np.ndarray,
        total_charge: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        z_arr = np.ascontiguousarray(atomic_numbers, dtype=np.int32)
        active_arr = np.ascontiguousarray(active_indices, dtype=np.int64)
        pos_arr = np.ascontiguousarray(molecule, dtype=np.float64)
        return evaluate(int(total_charge), active_arr.tobytes(), z_arr.tobytes(), pos_arr.tobytes())

    call.cache_info = evaluate.cache_info
    return call


@pytest.fixture(scope="module")
def charged_alanine_fixtures(alanine, tmp_path_factory):
    """Cache prepared, stripped, and on-disk alanine fixtures once per net solute charge."""

    base_dir = tmp_path_factory.mktemp("charged_alanine")
    cache: dict[int, tuple[object, object, object]] = {}

    def get(solute_charge: int):
        if solute_charge not in cache:
            charged = (
                alanine
                if solute_charge == 0
                else _prepared_with_charged_solute(alanine, solute_charge)
            )
            stripped = strip_solute_internal_terms(
                charged, SOLUTE, expected_charge=solute_charge
            )
            artifact = artifact_from_disk(stripped, base_dir / f"q_{solute_charge}")
            cache[solute_charge] = (charged, stripped, artifact)
        return cache[solute_charge]

    return get


# --- 1. prep/mlmm.py: strip_solute_internal_terms with charged solutes -------------------


@pytest.mark.parametrize("expected_charge", [-2, 1])
def test_strip_charged_solute_with_counterions(charged_alanine_fixtures, expected_charge):
    charged, stripped, artifact = charged_alanine_fixtures(expected_charge)
    assert str(np.asarray(charged.pme_background_policy)[0]) == "reject_non_neutral"
    record = stripped.metadata.protocol_metadata["mlmm"]
    assert record["solute_charge"] == expected_charge
    assert type(record["solute_charge"]) is int
    assert int(np.asarray(stripped.ion_mask, dtype=bool).sum()) == abs(expected_charge)
    assert float(np.sum(np.asarray(stripped.charges, dtype=np.float64))) == pytest.approx(
        0.0, abs=1.0e-4
    )

    system, terms, _ = build_mlx_system_from_artifact(artifact)
    assert system.atom_count == charged.atom_count
    assert any(term.name == "nonbonded" for term in terms)


def test_strip_default_records_zero_solute_charge(alanine):
    stripped = strip_solute_internal_terms(alanine, SOLUTE)
    record = stripped.metadata.protocol_metadata["mlmm"]
    assert record["solute_charge"] == 0
    assert type(record["solute_charge"]) is int


def test_strip_rejects_mismatched_and_invalid_charges(alanine, charged_alanine_fixtures):
    charged_m2, _, _ = charged_alanine_fixtures(-2)
    with pytest.raises(SoluteStripError, match="solute charge must be zero"):
        strip_solute_internal_terms(charged_m2, SOLUTE)
    with pytest.raises(SoluteStripError, match="solute charge must be -1 e"):
        strip_solute_internal_terms(charged_m2, SOLUTE, expected_charge=-1)

    unbalanced = _prepared_with_charged_solute(
        alanine, -2, add_counterions=False, reconfigure_pme=False
    )
    with pytest.raises(SoluteStripError, match="total system charge"):
        strip_solute_internal_terms(unbalanced, SOLUTE, expected_charge=-2)

    nan_charges = np.asarray(charged_m2.charges, dtype=np.float32).copy()
    nan_charges[SOLUTE[0]] = np.nan
    with pytest.raises(SoluteStripError, match="solute charge must be -2 e"):
        strip_solute_internal_terms(
            replace(charged_m2, charges=nan_charges), SOLUTE, expected_charge=-2
        )

    for bad in (3, -3, True, False, np.bool_(True), 0.0, -2.0, 1.5, float("nan"), "0", None):
        with pytest.raises(ValueError, match="expected_charge"):
            strip_solute_internal_terms(alanine, SOLUTE, expected_charge=bad)


# --- 2. AceFFSoluteForceTerm: supports_compile=False and charged solute ------------------


def test_supports_compile_is_false_and_nve_runs_without_neighbor_manager(
    synthetic_aceff, synthetic_resp
):
    assert AceFFSoluteForceTerm.supports_compile is False
    assert AceFFRespSoluteForceTerm.supports_compile is False

    box_data = _build_solvated_charged_box(-2, seed=31)
    config, weights, _, _ = synthetic_aceff
    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    term = AceFFSoluteForceTerm(
        model,
        box_data["active"],
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        total_charge=-2,
    )
    assert term.supports_compile is False

    # Running NVE without a neighbor manager relies on supports_compile = False
    # so the MD loop does not attempt mx.compile over the host cutoff check.
    positions = mx.array(box_data["positions"])
    masses = np.full(box_data["atom_count"], 12.0, dtype=np.float32)
    result = simulate_nve(
        positions,
        mx.zeros_like(positions),
        masses=masses,
        cell=Cell.orthorhombic(BOX),
        force_terms=(term,),
        config=SimulationConfig(
            steps=2,
            dt=5.0e-4,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
        ),
    )
    assert np.all(np.isfinite(np.asarray(result.final_state.positions)))
    assert np.all(np.isfinite(np.asarray(result.final_state.velocities)))

    r_cfg, r_weights, _, _ = synthetic_resp
    r_model = AceFFForceTerm(
        r_weights,
        r_cfg,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    resp_term = AceFFRespSoluteForceTerm(
        r_model,
        box_data["active"],
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=box_data["charges"],
        alpha=ALPHA,
        arm="dynamic",
        total_charge=-2,
    )
    assert resp_term.supports_compile is False
    resp_result = simulate_nve(
        positions,
        mx.zeros_like(positions),
        masses=masses,
        cell=Cell.orthorhombic(BOX),
        force_terms=(resp_term,),
        config=SimulationConfig(
            steps=2,
            dt=5.0e-4,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
        ),
    )
    assert np.all(np.isfinite(np.asarray(resp_result.final_state.positions)))
    assert np.abs(np.asarray(resp_result.final_state.velocities)[box_data["others"]]).max() > 0.0


@pytest.mark.parametrize("total_charge", [-2, 1])
def test_solute_force_term_charged_matches_central_fd(synthetic_aceff, total_charge):
    config, weights, raw, state = synthetic_aceff
    box_data = _build_solvated_charged_box(total_charge, seed=40 + total_charge)
    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=total_charge,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    term = AceFFSoluteForceTerm(
        model,
        box_data["active"],
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        total_charge=total_charge,
    )
    assert term.total_charge == total_charge
    cell = Cell.orthorhombic(BOX)
    energy_mx, forces_mx = term.energy_forces(mx.array(box_data["positions"]), cell)
    energy = energy_mx.item()
    forces = np.asarray(forces_mx, dtype=np.float64)

    # Confirm the charge actually changes the evaluated energy relative to Q=0.
    neutral_model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=0,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    neutral_energy = neutral_model.energy_forces(
        mx.array(box_data["positions"][box_data["active"]])
    )[0].item()
    assert abs(energy / EV - neutral_energy) > 1.0e-3

    # Independent FP64 central finite differences on the unwrapped FP32 solute.
    active = box_data["active"]
    molecule = box_data["positions"][active].astype(np.float64)
    target = box_data["solute_pos"] + 0.5 * BOX
    molecule += BOX * np.round((target - molecule) / BOX)
    expected_energy, expected_forces = tensornet2_numpy_forces_fd(
        raw,
        state,
        box_data["atomic_numbers"],
        molecule,
        q=np.array([float(total_charge)]),
        eps=1.0e-5,
        remove_ref_energy=True,
    )
    expected = expected_energy.item() - raw["mean"]
    assert energy / EV == pytest.approx(expected, abs=5.0 * ENERGY_LIMIT_EV)
    np.testing.assert_allclose(
        forces[active] / EV, expected_forces, rtol=0.0, atol=FORCE_LIMIT_EV_ANGSTROM
    )
    assert np.all(forces[box_data["others"]] == 0.0)


@pytest.mark.parametrize("total_charge", [-2, 1])
def test_solute_from_artifact_reads_charge_and_rejects_mismatch(
    charged_alanine_fixtures, synthetic_aceff, total_charge
):
    config, weights, _, _ = synthetic_aceff
    charged, _, artifact = charged_alanine_fixtures(total_charge)

    term = AceFFSoluteForceTerm.from_artifact(artifact, weights, config)
    assert term.total_charge == total_charge
    assert term.model.total_charge == float(total_charge)
    assert term.supports_compile is False

    explicit = AceFFSoluteForceTerm.from_artifact(
        artifact, weights, config, total_charge=total_charge
    )
    assert explicit.total_charge == total_charge

    system, _, _ = build_mlx_system_from_artifact(artifact)
    positions = mx.array(np.asarray(charged.positions, dtype=np.float32))
    energy, _ = term.energy_forces(positions, system.cell)
    expected_e, _ = term.model.energy_forces(positions[: SOLUTE.size])
    assert energy.item() == pytest.approx(EV * expected_e.item(), abs=EV * ENERGY_LIMIT_EV)

    wrong = 0 if total_charge != 0 else 1
    with pytest.raises(ValueError, match="conflicts with artifact solute_charge"):
        AceFFSoluteForceTerm.from_artifact(artifact, weights, config, total_charge=wrong)

    for bad in (3, -3, True, False, float(total_charge), float("nan")):
        with pytest.raises(ValueError, match="total_charge"):
            AceFFSoluteForceTerm.from_artifact(artifact, weights, config, total_charge=bad)


def test_solute_from_artifact_legacy_metadata_defaults_to_zero(
    charged_alanine_fixtures, synthetic_aceff
):
    config, weights, _, _ = synthetic_aceff
    _, _, artifact = charged_alanine_fixtures(0)
    # Simulate an artifact saved before solute_charge was recorded.
    legacy_meta = dict(artifact.metadata)
    legacy_mlmm = dict(legacy_meta["protocol_metadata"]["mlmm"])
    legacy_mlmm.pop("solute_charge")
    legacy_meta["protocol_metadata"] = {**legacy_meta["protocol_metadata"], "mlmm": legacy_mlmm}
    legacy_artifact = replace(artifact, metadata=legacy_meta)

    term = AceFFSoluteForceTerm.from_artifact(legacy_artifact, weights, config)
    assert term.total_charge == 0
    with pytest.raises(ValueError, match="conflicts with artifact solute_charge"):
        AceFFSoluteForceTerm.from_artifact(legacy_artifact, weights, config, total_charge=-1)


def test_solute_init_rejects_bad_charge_arguments(synthetic_aceff):
    config, weights, _, _ = synthetic_aceff
    box_data = _build_solvated_charged_box(-2, seed=55)
    model_m2 = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    common = {
        "active_indices": box_data["active"],
        "solute_bonds": box_data["bonds"],
        "atom_count": box_data["atom_count"],
        "real_cutoff": REAL_CUTOFF,
        "units": MDUnitSystem(),
    }
    with pytest.raises(ValueError, match="must match total_charge -1"):
        AceFFSoluteForceTerm(model_m2, total_charge=-1, **common)
    for bad in (3, -3, True, False, -2.0, float("nan")):
        with pytest.raises(ValueError, match="total_charge"):
            AceFFSoluteForceTerm(model_m2, total_charge=bad, **common)


# --- 3. AceFFRespSoluteForceTerm: static and dynamic charged embedding -------------------


@functools.lru_cache(maxsize=2048)
def _cached_direct_potential(
    positions_bytes: bytes,
    positions_shape: tuple[int, ...],
    box_bytes: bytes,
    active_bytes: bytes,
    charges_bytes: bytes,
    alpha: float,
) -> np.ndarray:
    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(positions_shape)
    box = np.frombuffer(box_bytes, dtype=np.float64)
    active = np.frombuffer(active_bytes, dtype=np.int64)
    charges = np.frombuffer(charges_bytes, dtype=np.float64)
    result = np.asarray(direct_potential(positions, box, active, charges, alpha), dtype=np.float64)
    result.setflags(write=False)
    return result


@functools.lru_cache(maxsize=2048)
def _cached_reciprocal_potential(
    positions_bytes: bytes,
    positions_shape: tuple[int, ...],
    box_bytes: bytes,
    active_bytes: bytes,
    charges_bytes: bytes,
    alpha: float,
) -> np.ndarray:
    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(positions_shape)
    box = np.frombuffer(box_bytes, dtype=np.float64)
    active = np.frombuffer(active_bytes, dtype=np.int64)
    charges = np.frombuffer(charges_bytes, dtype=np.float64)
    result = np.asarray(
        reciprocal_potential(positions, box, active, charges, alpha), dtype=np.float64
    )
    result.setflags(write=False)
    return result


def _fp64_ewald_potential(positions, active, charges, alpha, *, reciprocal=True):
    pos = np.ascontiguousarray(positions, dtype=np.float64)
    cell_box = np.ascontiguousarray(BOX, dtype=np.float64)
    active_idx = np.ascontiguousarray(active, dtype=np.int64)
    q = np.ascontiguousarray(charges, dtype=np.float64)
    key = (
        pos.tobytes(),
        pos.shape,
        cell_box.tobytes(),
        active_idx.tobytes(),
        q.tobytes(),
        float(alpha),
    )
    phi = _cached_direct_potential(*key).copy()
    if reciprocal:
        phi = phi + _cached_reciprocal_potential(*key)
    return phi


@pytest.mark.parametrize("total_charge", [-2, -1])
@pytest.mark.parametrize("arm", ["static", "dynamic"])
def test_resp_charged_solute_energy_charges_and_fd_forces(
    synthetic_resp, resp_oracle, total_charge, arm
):
    config, weights, _, _ = synthetic_resp
    box_data = _build_solvated_charged_box(total_charge, seed=70 + total_charge)
    active = box_data["active"]
    charges = box_data["charges"]
    stored = box_data["positions"]

    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=total_charge,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    # Build conformer-averaged static charges for the fixed-charge ("static") arm.
    conformer_2 = box_data["solute_pos"] + np.random.default_rng(7).normal(
        0.0, 0.04, size=box_data["solute_pos"].shape
    )
    static_q = conformer_averaged_charges(
        model, [box_data["solute_pos"], conformer_2], active, box_data["bonds"]
    )
    assert abs(float(np.sum(static_q)) - float(total_charge)) <= CHARGE_SUM_LIMIT_E

    term = AceFFRespSoluteForceTerm(
        model,
        active,
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=charges,
        alpha=ALPHA,
        arm=arm,
        static_charges=static_q if arm == "static" else None,
        total_charge=total_charge,
    )
    assert term.total_charge == total_charge
    assert term.supports_compile is False

    cell = Cell.orthorhombic(BOX)
    energy_mx, forces_mx, parts_mx = term.energy_forces_with_components(mx.array(stored), cell)
    energy = energy_mx.item()
    forces = np.asarray(forces_mx, dtype=np.float64)
    parts = {key: val.item() for key, val in parts_mx.items()}

    # Unwrap stored FP32 solute coordinates in FP64 independently of the runtime term.
    start = stored.astype(np.float64)
    solute_start = start[active].copy()
    solute_start += BOX * np.round((box_data["solute_pos"] + 0.5 * BOX - solute_start) / BOX)
    start[active] = solute_start

    # Check exact charge conservation from charge_equilibrate and neutral difference.
    q_resp_mlx = np.asarray(model.charges(mx.array(solute_start, mx.float32)), dtype=np.float64)[
        :, -1
    ]
    assert abs(float(np.sum(q_resp_mlx)) - float(total_charge)) <= CHARGE_SUM_LIMIT_E
    assert abs(float(np.sum(q_resp_mlx - charges[active]))) <= CHARGE_SUM_LIMIT_E

    # Independent FP64 Ewald energy difference E_Ewald(q_used) - E_Ewald(q_mm).
    model_e_fp64, q_resp_fp64 = resp_oracle(
        box_data["atomic_numbers"], active, solute_start, total_charge
    )
    q_used = static_q if arm == "static" else q_resp_fp64[:, -1]
    phi_fp64 = _fp64_ewald_potential(start, active, charges, ALPHA, reciprocal=True)
    ewald_used = float(q_used @ phi_fp64)
    ewald_mm = float(charges[active] @ phi_fp64)
    expected_embedding = ewald_used - ewald_mm

    # E_total - E_solute_only must match the independent FP64 Ewald coupling difference.
    control_term = AceFFRespSoluteForceTerm(
        model,
        active,
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=charges,
        alpha=ALPHA,
        arm="control",
        total_charge=total_charge,
    )
    solute_only_energy, _, _ = control_term.energy_forces_with_components(mx.array(stored), cell)
    assert parts["model"] == pytest.approx(EV * model_e_fp64.item(), abs=EV * ENERGY_LIMIT_EV)
    assert parts["embedding"] == pytest.approx(expected_embedding, abs=EWALD_DIFF_LIMIT_KJ_MOL)
    assert (energy - solute_only_energy.item()) == pytest.approx(
        expected_embedding, abs=EWALD_DIFF_LIMIT_KJ_MOL
    )

    # Full central finite-difference force verification (including -(dq/dR)^T (dE/dq)).
    def _reference_total_energy(pos: np.ndarray) -> float:
        e_mol, q_all = resp_oracle(box_data["atomic_numbers"], active, pos[active], total_charge)
        q_arm = static_q if arm == "static" else q_all[:, -1]
        phi = _fp64_ewald_potential(pos, active, charges, ALPHA, reciprocal=True)
        return float(EV * e_mol.item() + (q_arm - charges[active]) @ phi)

    step = 1.0e-5
    expected_forces = np.zeros_like(forces)
    for idx in np.ndindex(expected_forces.shape):
        plus = start.copy()
        minus = start.copy()
        plus[idx] += step
        minus[idx] -= step
        expected_forces[idx] = -(_reference_total_energy(plus) - _reference_total_energy(minus)) / (
            2.0 * step
        )

    np.testing.assert_allclose(
        forces / EV, expected_forces / EV, rtol=0.0, atol=FORCE_LIMIT_EV_ANGSTROM
    )
    assert np.abs(forces[box_data["others"]]).max() / EV > 10.0 * FORCE_LIMIT_EV_ANGSTROM

    if arm == "dynamic":
        # Confirm the charge-response force -(dq/dR)^T (dE/dq) is present and non-trivial.
        fixed_at_q = AceFFRespSoluteForceTerm(
            model,
            active,
            box_data["bonds"],
            atom_count=box_data["atom_count"],
            real_cutoff=REAL_CUTOFF,
            units=MDUnitSystem(),
            charges=charges,
            alpha=ALPHA,
            arm="static",
            static_charges=q_resp_fp64[:, -1],
            total_charge=total_charge,
        )
        _, fixed_forces_mx, _ = fixed_at_q.energy_forces_with_components(mx.array(stored), cell)
        response = forces - np.asarray(fixed_forces_mx, dtype=np.float64)
        expected_response = np.zeros_like(forces)
        solute_response = np.zeros_like(solute_start)
        for idx in np.ndindex(solute_start.shape):
            plus = solute_start.copy()
            minus = solute_start.copy()
            plus[idx] += step
            minus[idx] -= step
            _, q_plus = resp_oracle(box_data["atomic_numbers"], active, plus, total_charge)
            _, q_minus = resp_oracle(box_data["atomic_numbers"], active, minus, total_charge)
            solute_response[idx] = -(
                float(phi_fp64 @ q_plus[:, -1]) - float(phi_fp64 @ q_minus[:, -1])
            ) / (2.0 * step)
        expected_response[active] = solute_response
        assert np.abs(expected_response[active]).max() / EV > 10.0 * FORCE_LIMIT_EV_ANGSTROM
        np.testing.assert_allclose(
            response / EV, expected_response / EV, rtol=0.0, atol=FORCE_LIMIT_EV_ANGSTROM
        )
        assert np.abs(response[box_data["others"]]).max() / EV <= FORCE_LIMIT_EV_ANGSTROM
        assert np.abs(response.sum(axis=0)).max() / EV <= FORCE_LIMIT_EV_ANGSTROM


def test_resp_charged_ewald_is_alpha_independent_with_neutral_difference(synthetic_resp):
    """Neutral d_i = q_ML - q_MM removes k=0 plasma ambiguity across alpha values."""

    config, weights, _, _ = synthetic_resp
    box_data = _build_solvated_charged_box(-2, seed=88)
    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    cell = Cell.orthorhombic(BOX)
    embeddings = []
    for alpha in (0.25, ALPHA, 0.32):
        term = AceFFRespSoluteForceTerm(
            model,
            box_data["active"],
            box_data["bonds"],
            atom_count=box_data["atom_count"],
            real_cutoff=REAL_CUTOFF,
            units=MDUnitSystem(),
            charges=box_data["charges"],
            alpha=alpha,
            arm="dynamic",
            reciprocal_cutoff=9.0 * alpha,
            total_charge=-2,
        )
        _, _, parts = term.energy_forces_with_components(mx.array(box_data["positions"]), cell)
        embeddings.append(parts["embedding"].item())
    assert float(np.ptp(embeddings)) <= EWALD_DIFF_LIMIT_KJ_MOL


def test_resp_from_artifact_and_charge_validation(charged_alanine_fixtures, synthetic_resp):
    config, weights, _, _ = synthetic_resp
    charged, _, artifact = charged_alanine_fixtures(-2)

    term = AceFFRespSoluteForceTerm.from_artifact(artifact, weights, config, arm="dynamic")
    assert term.total_charge == -2
    assert term.model.total_charge == -2.0
    assert term.supports_compile is False

    positions = mx.array(np.asarray(charged.positions, dtype=np.float32))
    cell = Cell.orthorhombic(np.asarray(charged.cell_lengths, dtype=np.float32))
    energy, forces, parts = term.energy_forces_with_components(positions, cell)
    assert np.isfinite(energy.item())
    assert np.isfinite(parts["embedding"].item())
    assert np.all(np.isfinite(np.asarray(forces)))

    with pytest.raises(ValueError, match="conflicts with artifact solute_charge"):
        AceFFRespSoluteForceTerm.from_artifact(
            artifact, weights, config, arm="dynamic", total_charge=-1
        )
    with pytest.raises(ValueError, match="conflicts with artifact solute_charge"):
        AceFFRespSoluteForceTerm.from_artifact(
            artifact, weights, config, arm="dynamic", total_charge=0
        )

    # Reject mismatched classical or static charges, and reject static difference > 1e-3.
    box_data = _build_solvated_charged_box(-2, seed=91)
    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    common = {
        "active_indices": box_data["active"],
        "solute_bonds": box_data["bonds"],
        "atom_count": box_data["atom_count"],
        "real_cutoff": REAL_CUTOFF,
        "units": MDUnitSystem(),
        "alpha": ALPHA,
        "total_charge": -2,
    }
    bad_mm = box_data["charges"].copy()
    bad_mm[box_data["active"][0]] += 1.0
    with pytest.raises(ValueError, match="classical solute charges must sum to -2 e"):
        AceFFRespSoluteForceTerm(model, charges=bad_mm, arm="dynamic", **common)

    bad_static = np.zeros(box_data["active"].size, dtype=np.float64)
    with pytest.raises(ValueError, match="static_charges must sum to -2 e"):
        AceFFRespSoluteForceTerm(
            model, charges=box_data["charges"], arm="static", static_charges=bad_static, **common
        )

    # Both classical and static sit within 1e-3 of -2, while their difference exceeds 1e-3.
    edge_mm = box_data["charges"].copy()
    edge_mm[box_data["active"][0]] += 8.0e-4
    edge_static = box_data["charges"][box_data["active"]].copy()
    edge_static[0] -= 8.0e-4
    with pytest.raises(ValueError, match="static charge difference must sum to zero"):
        AceFFRespSoluteForceTerm(
            model, charges=edge_mm, arm="static", static_charges=edge_static, **common
        )


def test_resp_dynamic_rejects_drifted_model_charge_sum(synthetic_resp, monkeypatch):
    import mlx_atomistic.mlmm as mlmm_module

    config, weights, _, _ = synthetic_resp
    box_data = _build_solvated_charged_box(-2, seed=95)
    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    term = AceFFRespSoluteForceTerm(
        model,
        box_data["active"],
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=box_data["charges"],
        alpha=ALPHA,
        arm="dynamic",
        total_charge=-2,
    )
    original = mlmm_module.tensornet2_energy_forces

    def drifted(*args, **kwargs):
        output, forces = original(*args, **kwargs)
        bad_charges = output.charges + 0.05
        return replace(output, charges=bad_charges), forces

    monkeypatch.setattr(mlmm_module, "tensornet2_energy_forces", drifted)
    with pytest.raises(ValueError, match="dynamic RESP charges must sum to -2 e"):
        term.energy_forces(mx.array(box_data["positions"]), Cell.orthorhombic(BOX))


# --- 4. OpenMM Reference parity for Q = -2 periodic Ewald coupling -----------------------


@pytest.mark.reference
def test_charged_q_minus_2_ewald_coupling_matches_openmm_reference(synthetic_resp):
    """Compare Q = -2 periodic Ewald coupling against OpenMM Reference NonbondedForce."""

    pytest.importorskip("openmm")
    config, weights, raw, state = synthetic_resp
    box_data = _build_solvated_charged_box(-2, seed=123)
    active = box_data["active"]
    charges = box_data["charges"]
    stored = box_data["positions"]

    model = AceFFForceTerm(
        weights,
        config,
        box_data["atomic_numbers"],
        total_charge=-2,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )
    term = AceFFRespSoluteForceTerm(
        model,
        active,
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=charges,
        alpha=ALPHA,
        arm="dynamic",
        total_charge=-2,
    )
    control = AceFFRespSoluteForceTerm(
        model,
        active,
        box_data["bonds"],
        atom_count=box_data["atom_count"],
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
        charges=charges,
        alpha=ALPHA,
        arm="control",
        total_charge=-2,
    )

    cell = Cell.orthorhombic(BOX)
    dyn_energy, dyn_forces, parts = term.energy_forces_with_components(mx.array(stored), cell)
    ctrl_energy, ctrl_forces, _ = control.energy_forces_with_components(mx.array(stored), cell)

    positions_f64 = stored.astype(np.float64)
    solute_f64 = positions_f64[active].copy()
    solute_f64 += BOX * np.round((box_data["solute_pos"] + 0.5 * BOX - solute_f64) / BOX)
    _, q_all = tensornet2_resp_numpy_forward(
        raw, state, box_data["atomic_numbers"], solute_f64, q=np.array([-2.0])
    )
    q_resp = q_all[:, -1]
    q_mm = charges[active]
    diff = q_resp - q_mm
    assert abs(float(np.sum(q_resp)) - (-2.0)) <= CHARGE_SUM_LIMIT_E
    assert abs(float(np.sum(diff))) <= CHARGE_SUM_LIMIT_E

    # 1. Bilinear OpenMM Reference Ewald coupling on d = q_resp - q_mm.
    openmm_ewald = OpenMMEwaldCoupling(BOX, active, charges, tolerance=1.0e-8)
    ref_diff_e, ref_diff_f = openmm_ewald(positions_f64, diff)

    # 2. Direct subtraction of full Ewald couplings for Q = -2 states:
    #    [E(env + q_resp) - E(q_resp)] - [E(env + q_mm) - E(q_mm)].
    ref_states_e, _ = openmm_ewald(positions_f64, np.vstack([q_resp, q_mm]))
    ref_state_diff_e = float(ref_states_e[0] - ref_states_e[1])

    assert ref_state_diff_e == pytest.approx(float(ref_diff_e[0]), abs=1.0e-8)
    assert parts["embedding"].item() == pytest.approx(
        float(ref_diff_e[0]), abs=EWALD_DIFF_LIMIT_KJ_MOL
    )
    assert (dyn_energy.item() - ctrl_energy.item()) == pytest.approx(
        ref_state_diff_e, abs=EWALD_DIFF_LIMIT_KJ_MOL
    )

    # Verify total forces against OpenMM Reference pair forces plus FP64 charge response.
    phi_fp64 = _fp64_ewald_potential(positions_f64, active, charges, ALPHA, reciprocal=True)
    response = np.zeros_like(ref_diff_f[0])
    response[active] = EV * (
        tensornet2_resp_numpy_forces(
            raw,
            state,
            box_data["atomic_numbers"],
            solute_f64,
            q=np.array([-2.0]),
            charge_cotangent=phi_fp64 / EV,
            eps=1.0e-5,
        )
        - tensornet2_resp_numpy_forces(
            raw,
            state,
            box_data["atomic_numbers"],
            solute_f64,
            q=np.array([-2.0]),
            eps=1.0e-5,
        )
    )
    actual_coupling_forces = np.asarray(dyn_forces - ctrl_forces, dtype=np.float64)
    expected_coupling_forces = ref_diff_f[0] + response
    np.testing.assert_allclose(
        actual_coupling_forces / EV,
        expected_coupling_forces / EV,
        rtol=0.0,
        atol=FORCE_LIMIT_EV_ANGSTROM,
    )
