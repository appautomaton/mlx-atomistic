"""Contract of the RESP-1 solute term and gates R3 to R5.

The default tests use random weights on the CPU. The gates use the released weights and
need ``--run-data``. Gate R4 also needs OpenMM and ``--run-reference``. Gate R5 runs on
Metal and needs ``--run-gpu`` and ``MLX_ENABLE_TF32=0``. All limits were written before the
first run. Run with ``-s`` to print the measured values.
"""

import functools
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from scipy.special import erfc

import mlx_atomistic.metal_kernels as metal_kernels
import mlx_atomistic.mlmm as mlmm_module
from mlx_atomistic.artifacts import build_mlx_system_from_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlmm import (
    AceFFRespSoluteForceTerm,
    AceFFSoluteForceTerm,
    SoluteGeometryError,
    _erfc_nonnegative,
    _ReciprocalLattice,
    conformer_averaged_charges,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.mlmm import strip_solute_internal_terms
from mlx_atomistic.tensornet2 import AceFFForceTerm, TensorNet2Config, TensorNet2Weights
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, MDUnitSystem
from tests.helpers.metal import metal_device, require_strict_fp32
from tests.helpers.mlmm_alanine import (
    ALPHA,
    PLACEMENTS,
    REAL_CUTOFF,
    SOLUTE,
    artifact_from_disk,
    displaced_positions,
    load_full_system,
    placed_positions,
    solute_atomic_numbers,
)
from tests.helpers.mlmm_resp import (
    COULOMB,
    EV,
    R4_ALPHA_LIMIT_KJ_MOL,
    R4_FORCE_LIMIT_EV_ANGSTROM,
    R4_RESIDUAL_LIMIT_KJ_MOL,
    OpenMMEwaldCoupling,
    alanine_conformers,
    direct_potential,
    load_resp1,
    potential_at,
    reciprocal_potential,
    structure_factors,
)
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
    tensornet2_resp_numpy_forces,
    tensornet2_resp_numpy_forward,
)
from tests.test_mlmm_hybrid_gates import (
    FD_STEPS,
    _assert_within_limits,
    _classical,
    _compare_with_rebuilds,
    _selected_water,
)
from tests.test_mlmm_hybrid_gates import _evaluate as _evaluate_hybrid
from tests.test_tensornet2_local import _pair_rows

ENERGY_LIMIT_EV = 1.0e-5
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
EMBEDDING_LIMIT_KJ_MOL = 5.0e-3
# Without the charge response the forces must miss the reference by this factor.
REJECTION_FACTOR = 10.0
EWALD_AGREEMENT_KJ_MOL = 1.0e-3
# Gate R5. A charge difference of 0.1 e turns this into the energy limit of gate R4.
METAL_POTENTIAL_LIMIT_KJ_MOL_E = 1.0e-3

BOX = np.array([30.0, 32.0, 34.0])
ATOM_COUNT = 40
# The solute is scattered over the system and out of order on purpose.
ACTIVE = np.random.default_rng(3).permutation(ATOM_COUNT)[: SOLUTE.size]
OTHERS = np.setdiff1d(np.arange(ATOM_COUNT), ACTIVE)
CASES = [
    ("control", True),
    ("static", False),
    ("static", True),
    ("dynamic", False),
    ("dynamic", True),
]
CASE_IDS = [f"{arm}-{'full' if reciprocal else 'direct'}" for arm, reciprocal in CASES]
# The length unit only scales the coupling, so one nanometer case is enough. The control
# arm has no coupling, and ``test_control_arm_is_the_mechanical_term`` compares it exactly.
FP64_CASES = [(arm, reciprocal, 1.0) for arm, reciprocal in CASES[1:]] + [("dynamic", True, 0.1)]


@pytest.fixture(scope="module")
def alanine():
    return load_full_system()


@pytest.fixture(scope="module")
def synthetic():
    raw, state = make_synthetic_resp_fixture(seed=5)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    return config, TensorNet2Weights.from_state_dict(arrays, config), raw, state


@pytest.fixture(scope="module")
def solute(alanine):
    """Return centered solute coordinates, atomic numbers and local bonds."""

    molecule = np.asarray(alanine.positions, dtype=np.float64)[SOLUTE]
    bonds = np.asarray(alanine.bonds)
    bonds = bonds[np.all(bonds < SOLUTE.size, axis=1)]
    return molecule - molecule.mean(axis=0), solute_atomic_numbers(alanine), bonds


@pytest.fixture(scope="module")
def system(solute):
    """Place the solute in the box corner with charged atoms at least 2 A away."""

    rng = np.random.default_rng(4)
    positions = np.zeros((ATOM_COUNT, 3))
    positions[ACTIVE] = solute[0]
    points = rng.uniform(-6.0, 6.0, size=(2000, 3))
    accepted = []
    for point in points:
        near = np.vstack([solute[0], *accepted])
        if np.linalg.norm(near - point, axis=1).min() > 2.0:
            accepted.append(point[None])
    positions[OTHERS] = np.concatenate(accepted[: OTHERS.size])
    charges = rng.normal(0.0, 0.5, ATOM_COUNT)
    charges[ACTIVE] -= charges[ACTIVE].mean()
    return np.mod(positions, BOX).astype(np.float32), charges


@pytest.fixture(scope="module")
def frozen():
    charges = np.random.default_rng(6).normal(0.0, 0.3, SOLUTE.size)
    return charges - charges.mean()


@pytest.fixture(scope="module")
def oracle(synthetic, solute):
    """Return the FP64 model, evaluated once for each solute geometry.

    A finite difference moves one atom at a time. Moving water leaves the model input
    unchanged, and every arm and both Ewald settings use the same solute geometries.
    """

    _, _, raw, state = synthetic

    @functools.cache
    def evaluate(coordinates: bytes):
        molecule = np.frombuffer(coordinates).reshape(-1, 3)
        return tensornet2_resp_numpy_forward(raw, state, solute[1], molecule)

    return lambda molecule: evaluate(np.asarray(molecule, dtype=np.float64).tobytes())


def _model(synthetic, solute, **overrides):
    settings = {"coulomb_cutoff": None, "remove_ref_energy": True, **overrides}
    return AceFFForceTerm(synthetic[1], synthetic[0], solute[1], **settings)


def _term(synthetic, solute, system, arm, *, length=1.0, model=None, **overrides):
    settings = {
        "active_indices": ACTIVE,
        "solute_bonds": ACTIVE[solute[2]],
        "atom_count": ATOM_COUNT,
        "real_cutoff": REAL_CUTOFF * length,
        "units": MDUnitSystem(coordinates="angstrom" if length == 1.0 else "nanometer"),
        "charges": system[1],
        "alpha": ALPHA / length,
        "arm": arm,
        **overrides,
    }
    return AceFFRespSoluteForceTerm(model or _model(synthetic, solute), **settings)


def _evaluate(term, positions, box=BOX):
    energy, forces, parts = term.energy_forces_with_components(
        mx.array(np.asarray(positions, np.float32)), Cell.orthorhombic(box)
    )
    parts = {name: value.item() for name, value in parts.items()}
    return energy.item(), np.asarray(forces, dtype=np.float64), parts


def _molecule(solute, positions):
    """Unwrap the stored FP32 solute in FP64, independently of the term."""

    molecule = np.asarray(positions, dtype=np.float64)[ACTIVE]
    return molecule + BOX * np.round((solute[0] - molecule) / BOX)


@functools.lru_cache(maxsize=2048)
def _cached_direct_potential(
    positions_bytes: bytes,
    positions_shape: tuple[int, ...],
    box_bytes: bytes,
    solute_bytes: bytes,
    charges_bytes: bytes,
    alpha: float,
) -> np.ndarray:
    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(positions_shape)
    box = np.frombuffer(box_bytes, dtype=np.float64)
    solute = np.frombuffer(solute_bytes, dtype=np.int64)
    charges = np.frombuffer(charges_bytes, dtype=np.float64)
    result = np.asarray(direct_potential(positions, box, solute, charges, alpha), dtype=np.float64)
    result.setflags(write=False)
    return result


@functools.lru_cache(maxsize=2048)
def _cached_reciprocal_potential(
    positions_bytes: bytes,
    positions_shape: tuple[int, ...],
    box_bytes: bytes,
    solute_bytes: bytes,
    charges_bytes: bytes,
    alpha: float,
) -> np.ndarray:
    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(positions_shape)
    box = np.frombuffer(box_bytes, dtype=np.float64)
    solute = np.frombuffer(solute_bytes, dtype=np.int64)
    charges = np.frombuffer(charges_bytes, dtype=np.float64)
    result = np.asarray(
        reciprocal_potential(positions, box, solute, charges, alpha), dtype=np.float64
    )
    result.setflags(write=False)
    return result


def _potential(positions, box, solute, charges, reciprocal):
    """Return the FP64 potential of the direct sum or of the full Ewald sum."""

    pos = np.ascontiguousarray(positions, dtype=np.float64)
    cell_box = np.ascontiguousarray(box, dtype=np.float64)
    solute_idx = np.ascontiguousarray(solute, dtype=np.int64)
    q = np.ascontiguousarray(charges, dtype=np.float64)
    key = (pos.tobytes(), pos.shape, cell_box.tobytes(), solute_idx.tobytes(), q.tobytes(), ALPHA)
    potential = _cached_direct_potential(*key).copy()
    if reciprocal:
        potential += _cached_reciprocal_potential(*key)
    return potential


# --- Contract ----------------------------------------------------------------------------


@pytest.mark.parametrize(("arm", "reciprocal", "length"), FP64_CASES)
def test_energy_and_forces_match_fp64(
    synthetic, oracle, solute, system, frozen, arm, reciprocal, length
):
    _check_fp64(synthetic, oracle, solute, system, frozen, arm, reciprocal, length)


@pytest.mark.gpu
@pytest.mark.parametrize("length", [1.0, 0.1], ids=["angstrom", "nanometer"])
@pytest.mark.parametrize(("arm", "reciprocal"), CASES, ids=CASE_IDS)
def test_gate_r5_metal_energy_and_forces_match_fp64(
    synthetic, oracle, solute, system, frozen, arm, reciprocal, length, monkeypatch
):
    require_strict_fp32()
    with metal_device(monkeypatch):
        _check_fp64(synthetic, oracle, solute, system, frozen, arm, reciprocal, length)


def _check_fp64(
    synthetic, oracle, solute, system, frozen, arm, reciprocal, length, *, model=None
):
    stored = (length * system[0]).astype(np.float32)
    options = {"static_charges": frozen} if arm == "static" else {}
    options["include_reciprocal"] = reciprocal
    term = _term(synthetic, solute, system, arm, length=length, model=model, **options)
    assert term.reciprocal_cutoff == pytest.approx(2.0 / length)
    energy, forces, parts = _evaluate(term, stored, length * BOX)
    start = stored.astype(np.float64) / length
    start[ACTIVE] = _molecule(solute, start)

    def reference(positions):
        model, charges = oracle(positions[ACTIVE])
        used = {"control": system[1][ACTIVE], "static": frozen, "dynamic": charges[:, -1]}[arm]
        potential = _potential(positions, BOX, ACTIVE, system[1], reciprocal)
        return EV * model.item(), float((used - system[1][ACTIVE]) @ potential)

    model_energy, embedding = reference(start)
    assert parts["model"] == pytest.approx(model_energy, abs=EV * ENERGY_LIMIT_EV)
    assert parts["embedding"] == pytest.approx(embedding, abs=EMBEDDING_LIMIT_KJ_MOL)
    assert energy == pytest.approx(parts["model"] + parts["embedding"], abs=1.0e-4)
    if arm != "control":
        assert abs(embedding) > 1000.0 * EMBEDDING_LIMIT_KJ_MOL
    expected = np.zeros_like(forces)
    for index in np.ndindex(expected.shape):
        ends = []
        for step in (1.0e-5, -1.0e-5):
            moved = start.copy()
            moved[index] += step
            ends.append(sum(reference(moved)))
        expected[index] = -(ends[0] - ends[1]) / 2.0e-5
    np.testing.assert_allclose(
        length * forces, expected, rtol=0, atol=EV * FORCE_LIMIT_EV_ANGSTROM
    )


def _charges_of_each_call(monkeypatch):
    """Return a list that receives the final charges of every dynamic model call."""

    charges = []
    evaluate = mlmm_module.tensornet2_energy_forces

    def recorded(*args, **options):
        output, forces = evaluate(*args, **options)
        charges.append(np.asarray(output.final_charges[:, 0]))
        return output, forces

    monkeypatch.setattr(mlmm_module, "tensornet2_energy_forces", recorded)
    return charges


def _check_neural_pairs(synthetic, solute, system, frozen, monkeypatch):
    """Count the projected neural pairs and compare both routes of the dynamic arm."""

    molecule = _molecule(solute, system[0])
    distances = np.linalg.norm(molecule[:, None] - molecule[None], axis=-1)
    every = SOLUTE.size**2
    active = int((distances < synthetic[0].cutoff_upper).sum())
    assert SOLUTE.size < active < every
    rows = _pair_rows(monkeypatch, synthetic[1])
    charges = _charges_of_each_call(monkeypatch)
    results = []
    for options, count in (
        ({}, every),
        ({"neural_pairs": "dense"}, every),
        ({"neural_pairs": "local"}, active),
    ):
        rows.clear()
        model = _model(synthetic, solute, **options)
        term = _term(synthetic, solute, system, "dynamic", model=model)
        results.append(_evaluate(term, system[0]))
        assert set(rows) == {count}, options
    for arm, static in (("control", None), ("static", frozen)):
        rows.clear()
        _evaluate(
            _term(synthetic, solute, system, arm, model=model, static_charges=static), system[0]
        )
        assert set(rows) == {active}, arm
    default, dense, local = results
    assert default[0] == dense[0] and np.array_equal(default[1], dense[1])
    for name, limit in (("model", EV * ENERGY_LIMIT_EV), ("embedding", EMBEDDING_LIMIT_KJ_MOL)):
        assert local[2][name] == pytest.approx(dense[2][name], rel=0, abs=limit)
    np.testing.assert_allclose(local[1], dense[1], rtol=0, atol=EV * FORCE_LIMIT_EV_ANGSTROM)
    np.testing.assert_allclose(charges[2], charges[1], rtol=0, atol=1.0e-5)
    print(
        "pairs", active, "of", every,
        "dE", local[0] - dense[0],
        "dF", np.abs(local[1] - dense[1]).max(),
        "dq", np.abs(charges[2] - charges[1]).max(),
    )


def test_dynamic_arm_keeps_the_neural_pairs_of_its_model(
    synthetic, solute, system, frozen, monkeypatch
):
    _check_neural_pairs(synthetic, solute, system, frozen, monkeypatch)


def test_dynamic_arm_uses_dense_sums_when_all_neural_pairs_are_active(
    synthetic, solute, system, monkeypatch
):
    wide = (replace(synthetic[0], cutoff_upper=30.0), *synthetic[1:])
    rows = _pair_rows(monkeypatch, wide[1])
    results = []
    for mode in ("dense", "local"):
        term = _term(
            wide, solute, system, "dynamic", model=_model(wide, solute, neural_pairs=mode)
        )
        results.append(_evaluate(term, system[0]))
    assert set(rows) == {SOLUTE.size**2}
    assert results[0][0] == results[1][0]
    np.testing.assert_array_equal(results[0][1], results[1][1])


def test_local_dynamic_arm_matches_fp64(synthetic, oracle, solute, system, frozen):
    model = _model(synthetic, solute, neural_pairs="local")
    _check_fp64(synthetic, oracle, solute, system, frozen, "dynamic", True, 1.0, model=model)


@pytest.mark.gpu
def test_metal_dynamic_arm_keeps_the_neural_pairs_of_its_model(
    synthetic, solute, system, frozen, monkeypatch
):
    require_strict_fp32()
    with metal_device(monkeypatch):
        previous = mx.set_cache_limit(256 << 20)
        try:
            _check_neural_pairs(synthetic, solute, system, frozen, monkeypatch)
            assert mx.default_device() == mx.Device(mx.gpu, 0)
        finally:
            mx.set_cache_limit(previous)


def test_control_arm_is_the_mechanical_term(synthetic, solute, system):
    control = _term(synthetic, solute, system, "control")
    mechanical = AceFFSoluteForceTerm(
        control.model,
        ACTIVE,
        ACTIVE[solute[2]],
        atom_count=ATOM_COUNT,
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(),
    )
    energy, forces, parts = _evaluate(control, system[0])
    expected = mechanical.energy_forces(mx.array(system[0]), Cell.orthorhombic(BOX))
    assert parts == {"model": expected[0].item(), "embedding": 0.0}
    assert energy == expected[0].item()
    np.testing.assert_array_equal(forces, np.asarray(expected[1]))
    assert np.all(forces[OTHERS] == 0.0)


def test_arms_share_the_model_energy_and_differ_by_their_charges(
    synthetic, solute, system, frozen
):
    dynamic = _term(synthetic, solute, system, "dynamic")
    charges = np.asarray(dynamic.model.charges(_molecule(solute, system[0])))[:, -1]
    results = {
        "dynamic": _evaluate(dynamic, system[0]),
        "same": _evaluate(
            _term(synthetic, solute, system, "static", static_charges=charges), system[0]
        ),
        "static": _evaluate(
            _term(synthetic, solute, system, "static", static_charges=frozen), system[0]
        ),
        "classical": _evaluate(
            _term(synthetic, solute, system, "static", static_charges=system[1][ACTIVE]),
            system[0],
        ),
        "control": _evaluate(_term(synthetic, solute, system, "control"), system[0]),
    }
    assert len({parts["model"] for _, _, parts in results.values()}) == 1
    assert results["classical"][2]["embedding"] == 0.0
    np.testing.assert_array_equal(results["classical"][1], results["control"][1])
    assert results["same"][2]["embedding"] == pytest.approx(
        results["dynamic"][2]["embedding"], abs=EMBEDDING_LIMIT_KJ_MOL
    )
    # At equal charges only the charge response differs, and it acts on the solute alone.
    response = results["dynamic"][1] - results["same"][1]
    limit = EV * FORCE_LIMIT_EV_ANGSTROM
    assert np.abs(response[OTHERS]).max() <= limit
    assert np.abs(response[ACTIVE]).max() > 10.0 * limit
    assert np.abs(response.sum(axis=0)).max() <= limit
    # The pair forces obey the third law.
    for name in ("dynamic", "static"):
        pair = results[name][1] - results["control"][1]
        assert np.abs(pair[OTHERS]).max() > 10.0 * limit
        assert np.abs(pair.sum(axis=0)).max() <= limit


@pytest.mark.parametrize(("arm", "reciprocal"), CASES[1:], ids=CASE_IDS[1:])
def test_periodic_images_change_nothing(synthetic, solute, system, frozen, arm, reciprocal):
    options = {"static_charges": frozen} if arm == "static" else {}
    options["include_reciprocal"] = reciprocal
    term = _term(synthetic, solute, system, arm, **options)
    # Atoms can end up five box edges apart. On this grid all such differences are exact
    # FP32 values, so every input describes the same configuration.
    positions = np.round(system[0].astype(np.float64) * 2.0**16) / 2.0**16
    energy, forces, _ = _evaluate(term, positions)
    for seed in range(5):
        images = np.random.default_rng(seed).integers(-2, 3, size=(ATOM_COUNT, 3))
        moved_energy, moved_forces, _ = _evaluate(term, positions + images * BOX)
        assert moved_energy == energy
        np.testing.assert_array_equal(moved_forces, forces)


def test_static_charges_average_conformers_and_equivalent_atoms(synthetic, solute, alanine):
    model = _model(synthetic, solute)
    frames = [solute[0], alanine_conformers()[2]]
    mean = np.mean([np.asarray(model.charges(frame), float)[:, -1] for frame in frames], axis=0)
    names = [str(name) for name in np.asarray(alanine.atom_names)[SOLUTE]]
    # Only the hydrogens of the three methyl groups are equivalent.
    methyls = [
        [atom for bond in solute[2] if carbon in bond for atom in bond if names[atom][0] == "H"]
        for carbon in (names.index("CB"), 1, 18)
    ]
    assert sorted(map(len, methyls)) == [3, 3, 3]
    expected = mean.copy()
    for group in methyls:
        expected[group] = mean[group].mean()
    # The global indices are scattered and out of order.
    bonds = ACTIVE[solute[2]]
    averaged = conformer_averaged_charges(model, frames, ACTIVE, bonds)
    np.testing.assert_allclose(averaged, expected, rtol=0, atol=1.0e-12)
    assert np.abs(expected - mean).max() > 1.0e-6
    with pytest.raises(ValueError, match="at least one geometry"):
        conformer_averaged_charges(model, [], ACTIVE, bonds)
    with pytest.raises(ValueError, match="must hold 22 atoms"):
        conformer_averaged_charges(model, frames, ACTIVE[:-1], bonds)
    with pytest.raises(SoluteGeometryError, match="do not connect"):
        conformer_averaged_charges(model, frames, ACTIVE, bonds[1:])
    with pytest.raises(SoluteGeometryError, match="outside the solute"):
        conformer_averaged_charges(model, frames, ACTIVE, bonds + 1)


@pytest.mark.parametrize(
    ("arm", "setting", "message"),
    [
        ("static", {}, "static_charges are required"),
        ("dynamic", {"static_charges": np.zeros(22)}, "static_charges are required"),
        ("static", {"static_charges": np.zeros(21)}, "must hold 22 values"),
        ("static", {"static_charges": np.full(22, 0.1)}, "static_charges must sum to zero"),
        ("static", {"static_charges": np.full(22, np.nan)}, "static_charges must sum to zero"),
        ("Dynamic", {}, "arm must be one of"),
        ("dynamic", {"alpha": 0.0}, "alpha must be positive"),
        ("dynamic", {"alpha": np.nan}, "alpha must be positive"),
        ("dynamic", {"reciprocal_cutoff": 1.6}, "reciprocal_cutoff 1.6 is too small"),
        ("dynamic", {"reciprocal_cutoff": -2.0}, "reciprocal_cutoff must be positive"),
        ("dynamic", {"reciprocal_cutoff": np.nan}, "reciprocal_cutoff must be positive"),
        ("dynamic", {"reciprocal_cutoff": np.inf}, "reciprocal_cutoff must be positive"),
        ("dynamic", {"alpha": 0.281}, "too small for alpha 0.281, use at least 2.004"),
        ("dynamic", {"charges": np.zeros(39)}, "charges must hold 40"),
        ("dynamic", {"charges": np.full(40, 0.1)}, "classical solute charges must sum to zero"),
    ],
)
def test_wrong_settings_are_rejected(synthetic, solute, system, arm, setting, message):
    with pytest.raises(ValueError, match=message):
        _term(synthetic, solute, system, arm, **setting)


def test_full_coupling_follows_the_cell_and_not_alpha(synthetic, solute, system, frozen):
    def build(alpha, **options):
        options |= {"alpha": alpha, "static_charges": frozen}
        return _term(synthetic, solute, system, "static", **options)

    # Without the reciprocal part the default cutoff puts no limit on alpha.
    assert build(0.35, include_reciprocal=False).alpha == 0.35
    alphas = (0.25, ALPHA, 0.32)
    terms = [build(alpha, reciprocal_cutoff=9.0 * alpha) for alpha in alphas]
    direct = [build(alpha, include_reciprocal=False) for alpha in alphas]
    # The second cell replaces the lattice vectors of the first.
    for box in (BOX, BOX + np.array([1.0, 0.5, 0.0])):
        positions = system[0].astype(np.float64)
        potential = _potential(positions, box, ACTIVE, system[1], True)
        expected = (frozen - system[1][ACTIVE]) @ potential
        full = [_evaluate(term, positions, box)[2]["embedding"] for term in terms]
        assert full == pytest.approx([expected] * 3, abs=EMBEDDING_LIMIT_KJ_MOL)
        published = [_evaluate(term, positions, box)[2]["embedding"] for term in direct]
        assert np.ptp(published) > 100.0 * EMBEDDING_LIMIT_KJ_MOL


def test_aceff2_weights_are_rejected(solute, system):
    raw, state = make_synthetic_tensornet2_fixture(seed=13, coulomb_cutoff=None)
    config = TensorNet2Config.from_mapping(raw)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    bundle = config, TensorNet2Weights.from_state_dict(arrays, config)
    with pytest.raises(ValueError, match="needs the AceFF-2-RESP-1 model"):
        _term(bundle, solute, system, "dynamic")
    with pytest.raises(ValueError, match="needs the AceFF-2-RESP-1 model"):
        conformer_averaged_charges(
            _model(bundle, solute), [solute[0]], ACTIVE, ACTIVE[solute[2]]
        )


@pytest.mark.parametrize("arm", ["control", "dynamic"])
def test_bonds_to_other_atoms_are_rejected(synthetic, solute, system, arm):
    for outside in (OTHERS[0], ATOM_COUNT + 5):
        bonds = np.vstack([ACTIVE[solute[2]], [ACTIVE[0], outside]])
        with pytest.raises(SoluteGeometryError, match=f"{outside}.* outside the solute"):
            _term(synthetic, solute, system, arm, solute_bonds=bonds)


def test_dynamic_arm_checks_the_geometry(synthetic, solute, system):
    term = _term(synthetic, solute, system, "dynamic")
    cell = Cell.orthorhombic(BOX)
    with pytest.raises(ValueError, match="positions must have shape"):
        term.energy_forces(mx.array(system[0][:-1]), cell)
    with pytest.raises(ValueError, match="orthorhombic"):
        term.energy_forces(mx.array(system[0]), None)
    stretched = system[0].copy()
    stretched[ACTIVE[-1]] = np.mod(solute[0][-1] * (1.0 + 9.0 / 4.0) + 4.0, BOX)
    with pytest.raises(SoluteGeometryError, match="not below real_cutoff"):
        term.energy_forces(mx.array(stretched), cell)


def test_stripped_artifact_supplies_the_term_and_runs_in_nve(
    alanine, synthetic, solute, tmp_path
):
    config, weights, raw, state = synthetic
    artifact = artifact_from_disk(strip_solute_internal_terms(alanine, SOLUTE), tmp_path)
    term = AceFFRespSoluteForceTerm.from_artifact(artifact, weights, config, arm="dynamic")
    built, terms, constraints = build_mlx_system_from_artifact(artifact)
    positions = np.asarray(alanine.positions, dtype=np.float32)
    _, _, parts = _evaluate(term, positions, np.asarray(alanine.cell_lengths))
    charges = np.asarray(alanine.charges, dtype=np.float64)
    _, model_charges = tensornet2_resp_numpy_forward(
        raw, state, solute[1], positions[SOLUTE].astype(np.float64)
    )
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    potential = _potential(positions.astype(np.float64), box, SOLUTE, charges, True)
    expected = (model_charges[:, -1] - charges[SOLUTE]) @ potential
    assert parts["embedding"] == pytest.approx(expected, abs=EMBEDDING_LIMIT_KJ_MOL)
    options = {"arm": "dynamic", "reciprocal_cutoff": 2.5}
    published = AceFFRespSoluteForceTerm.from_artifact(
        artifact, weights, config, include_reciprocal=False, **options
    )
    assert (published.include_reciprocal, published.reciprocal_cutoff) == (False, 2.5)
    potential = _potential(positions.astype(np.float64), box, SOLUTE, charges, False)
    expected = (model_charges[:, -1] - charges[SOLUTE]) @ potential
    _, _, direct = _evaluate(published, positions, box)
    assert direct["embedding"] == pytest.approx(expected, abs=EMBEDDING_LIMIT_KJ_MOL)

    events = []
    result = simulate_nve(
        mx.array(positions),
        mx.zeros_like(mx.array(positions)),
        masses=np.asarray(alanine.masses),
        cell=built.cell,
        force_terms=(*terms, term),
        constraints=constraints,
        neighbor_manager=NeighborListManager(built.cell, cutoff=REAL_CUTOFF, skin=1.5),
        reporters=events.append,
        config=SimulationConfig(
            steps=3,
            dt=0.0005,
            diagnostic_interval=1,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
        ),
    )
    assert np.all(np.isfinite(np.asarray(result.final_state.positions)))
    first = next(event for event in events if event.event_type == "diagnostic")
    _, _, parts = _evaluate(term, first.state.positions, box)
    for name, value in parts.items():
        recorded = first.energy_by_term[f"aceff_resp_solute.{name}"].item()
        assert recorded == pytest.approx(value, abs=EMBEDDING_LIMIT_KJ_MOL)


def test_erfc_nonnegative_and_direct_part_avoid_cancellation(synthetic, solute):
    """Verify cancellation-free erfc and _direct_part accuracy at large alpha * r."""

    xs = np.array(
        [0.0, 0.5, 1.5, 3.0, 3.5, 3.8, 4.0, 4.2, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0],
        dtype=np.float32,
    )
    actual = np.asarray(_erfc_nonnegative(mx.array(xs, dtype=mx.float32)), dtype=np.float64)
    expected = erfc(xs.astype(np.float64))
    assert actual[0] == 1.0
    rel_errors = np.abs(actual - expected) / expected
    assert float(rel_errors.max()) < 2.0e-6
    # Confirm naive 1 - erf(4.5) suffers total float32 cancellation while our helper does not.
    assert float((1.0 - mx.erf(mx.array(4.5, dtype=mx.float32))).item()) == 0.0
    idx_45 = int(np.where(xs == np.float32(4.5))[0][0])
    assert rel_errors[idx_45] < 2.0e-6

    # Large and infinite arguments underflow cleanly to 0.0 without NaN.
    tail = np.asarray(
        _erfc_nonnegative(mx.array([12.0, 1.0e10, np.inf], dtype=mx.float32)),
        dtype=np.float64,
    )
    np.testing.assert_array_equal(tail, np.zeros(3, dtype=np.float64))

    # Exercise _direct_part directly on single-environment pairs spanning alpha * r in [0.5, 5.0].
    n_solute = SOLUTE.size
    box = np.array([40.0, 40.0, 40.0], dtype=np.float32)
    charges = np.zeros(n_solute + 1, dtype=np.float64)
    charges[n_solute] = 1.0
    term = AceFFRespSoluteForceTerm(
        _model(synthetic, solute),
        np.arange(n_solute, dtype=np.int64),
        solute[2],
        atom_count=n_solute + 1,
        real_cutoff=REAL_CUTOFF,
        units=MDUnitSystem(coordinates="angstrom"),
        charges=charges,
        alpha=ALPHA,
        arm="dynamic",
    )
    lengths = term._cell_lengths(Cell.orthorhombic(box))
    unit_diff = mx.array(
        np.eye(1, n_solute, dtype=np.float32).reshape(-1),
        dtype=mx.float32,
    )
    for alpha_r in (0.5, 3.0, 3.5, 3.8, 4.2, 4.5, 5.0):
        pos = np.zeros((n_solute + 1, 3), dtype=np.float32)
        pos[:n_solute] = solute[0].astype(np.float32)
        pos[n_solute] = pos[0] + np.array([alpha_r / ALPHA, 0.0, 0.0], dtype=np.float32)
        potential, forces_at = term._direct_part(mx.array(pos, dtype=mx.float32), lengths)
        on_solute, on_env = forces_at(unit_diff)
        pot_val = float(potential[0].item())
        force_val = float(on_env[0, 0].item())
        assert float(on_solute[0, 0].item()) == pytest.approx(-force_val, rel=1.0e-6, abs=0.0)

        r64 = float(pos[n_solute, 0].astype(np.float64) - pos[0, 0].astype(np.float64))
        x64 = ALPHA * r64
        expected_pot = COULOMB * float(erfc(x64)) / r64
        expected_force = COULOMB * (
            float(erfc(x64)) / (r64 * r64)
            + (2.0 * ALPHA / math.sqrt(math.pi)) * math.exp(-(x64 * x64)) / r64
        )
        assert abs(pot_val - expected_pot) / expected_pot < 2.0e-6
        assert abs(force_val - expected_force) / expected_force < 2.0e-6


def test_reciprocal_lattice_field_routes_through_matmul_fp32(monkeypatch):
    """Verify _ReciprocalLattice.field uses matmul_fp32 and keeps 24-bit FP32 precision."""

    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    original_matmul_fp32 = mlmm_module.matmul_fp32

    def spy_matmul_fp32(a: mx.array, b: mx.array) -> mx.array:
        calls.append((tuple(a.shape), tuple(b.shape)))
        return original_matmul_fp32(a, b)

    monkeypatch.setattr(mlmm_module, "matmul_fp32", spy_matmul_fp32)
    lattice = _ReciprocalLattice(mx.array(BOX, dtype=mx.float32), ALPHA, 2.0)

    # Standard multi-atom evaluation routes field_xy through matmul_fp32.
    rng = np.random.default_rng(19)
    points = mx.array(rng.uniform(0.0, 10.0, size=(6, 3)).astype(np.float32))
    sources = mx.array(rng.normal(0.0, 0.5, size=(6,)).astype(np.float32))
    waves = lattice.waves(points)
    density = lattice.density(waves, sources)
    potential, field = lattice.field(waves, density)
    assert potential.shape == (6,)
    assert field.shape == (6, 3)
    n_k_rows = int(lattice._k_rows.shape[0])
    assert calls == [((6, n_k_rows), (n_k_rows, 2))]

    # High-mantissa 1.0 + 2**-14 probe discriminates 24-bit FP32 from 10-bit TF32.
    calls.clear()
    n_atoms = 4
    n_kz = int(lattice._axes[2].shape[0])
    high_mantissa = np.float32(1.0 + 2.0**-14)
    probe_rows = mx.ones((n_atoms, n_k_rows), dtype=mx.complex64)
    probe_cols_np = np.zeros((n_atoms, n_kz), dtype=np.complex64)
    probe_cols_np[:, 0] = np.complex64(-1.0j * high_mantissa)
    probe_density_np = np.zeros((n_k_rows, n_kz), dtype=np.complex64)
    probe_density_np[:, 0] = np.complex64(1.0 + 0.0j)
    monkeypatch.setattr(lattice, "_k_rows", mx.ones((n_k_rows, 2), dtype=mx.float32))
    _, probe_field = lattice.field(
        (probe_rows, mx.array(probe_cols_np)),
        mx.array(probe_density_np),
    )
    assert calls == [((n_atoms, n_k_rows), (n_k_rows, 2))]
    expected_xy = -float(n_k_rows) * float(high_mantissa)
    tf32_xy = -float(n_k_rows)
    measured_xy = np.asarray(probe_field[:, :2], dtype=np.float64)
    assert abs(expected_xy - tf32_xy) > 1.0e-3
    np.testing.assert_allclose(measured_xy, expected_xy, rtol=1.0e-6, atol=0.0)

    # Single-atom M = 1 evaluation stays exact without hitting block_masked_mm gemv.
    single_waves = (probe_rows[:1], mx.array(probe_cols_np[:1]))
    _, single_field = lattice.field(single_waves, mx.array(probe_density_np))
    np.testing.assert_allclose(
        np.asarray(single_field[:, :2], dtype=np.float64),
        expected_xy,
        rtol=1.0e-6,
        atol=0.0,
    )


def test_metal_kernels_have_no_cancelling_erf_subtraction():
    """Verify PME Metal kernel sources never compute 1.0f - mlx_atomistic_erf(...)."""

    assert "1.0f - mlx_atomistic_erf" not in metal_kernels._PARAMETERIZED_PME_DIRECT_SOURCE
    assert "1.0f - mlx_atomistic_erf" not in metal_kernels._PME_CUTOFF_CORRECTION_VIRIAL_SOURCE
    assert "mlx_atomistic_erfc_nonnegative(" in metal_kernels._PARAMETERIZED_PME_DIRECT_SOURCE
    assert "mlx_atomistic_erfc_nonnegative(" in metal_kernels._PME_CUTOFF_CORRECTION_VIRIAL_SOURCE
    assert "float mlx_atomistic_erfc_nonnegative(" in metal_kernels._ERF_HEADER
    full_source = Path(metal_kernels.__file__).read_text(encoding="utf-8")
    assert "1.0f - mlx_atomistic_erf" not in full_source


# --- Gates R3 and R4 ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def artifact(alanine, tmp_path_factory):
    return artifact_from_disk(
        strip_solute_internal_terms(alanine, SOLUTE), tmp_path_factory.mktemp("stripped")
    )


@pytest.fixture(scope="module")
def hybrid(alanine, artifact):
    """Return a builder for the term, the static charges and the FP64 model inputs."""

    config, weights, raw, state = load_resp1()
    numbers = solute_atomic_numbers(alanine)
    model = AceFFForceTerm(weights, config, numbers, coulomb_cutoff=None, remove_ref_energy=True)
    record = artifact.metadata["protocol_metadata"]["mlmm"]
    static = conformer_averaged_charges(
        model, alanine_conformers(), record["solute_indices"], record["solute_bonds"]
    )

    def build(arm, charges=None, **options):
        return AceFFRespSoluteForceTerm.from_artifact(
            artifact, weights, config, arm=arm, static_charges=charges, **options
        )

    return build, static, (raw, state, numbers)


def _alanine_positions(alanine, geometry):
    """Return FP32 coordinates held in FP64, so the reference sees the same values."""

    positions = (
        np.asarray(alanine.positions, dtype=np.float64)
        if geometry == "original"
        else displaced_positions(alanine)
    )
    return positions.astype(np.float32).astype(np.float64)


@pytest.mark.data
@pytest.mark.parametrize("geometry", ["original", "displaced"])
@pytest.mark.parametrize(("arm", "reciprocal"), CASES[1:], ids=CASE_IDS[1:])
def test_gate_r3_forces_are_the_derivative_of_the_energy(
    alanine, hybrid, arm, reciprocal, geometry
):
    build, static, inputs = hybrid
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    classical = np.asarray(alanine.charges, dtype=np.float64)
    positions = _alanine_positions(alanine, geometry)
    energy, start_charges = tensornet2_resp_numpy_forward(*inputs, positions[SOLUTE])
    start_charges = start_charges[:, -1]
    phi = _potential(positions, box, SOLUTE, classical, reciprocal)
    options = {"include_reciprocal": reciprocal}
    term = build(arm, static if arm == "static" else None, **options)
    _, forces, parts = _evaluate(term, positions, box)
    # Same charges, but held fixed. This leaves out the charge response.
    _, without_response, _ = _evaluate(
        build("static", start_charges, **options), positions, box
    )
    # The structure factor is linear in the atoms, so one moved atom updates it exactly.
    others = np.arange(SOLUTE.size, len(positions))
    structure = structure_factors(positions[others], classical[others], box, ALPHA)

    def moved_potential(moved, atom):
        potential = direct_potential(moved, box, SOLUTE, classical, ALPHA)
        if not reciprocal:
            return potential
        axes, values = structure
        if atom >= SOLUTE.size:
            points = np.array([moved[atom], positions[atom]])
            charges = classical[atom] * np.array([1.0, -1.0])
            values = values + structure_factors(points, charges, box, ALPHA)[1]
        return potential + potential_at(moved[SOLUTE], (axes, values))

    used = static if arm == "static" else start_charges
    embedding = float((used - classical[SOLUTE]) @ phi)
    water = _selected_water(positions, box)
    coordinates = [(atom, axis) for atom in (*SOLUTE, *water) for axis in range(3)]

    def derivative(job):
        """Return the total force and the charge-response force in kJ/mol/A."""

        atom, axis, step = job
        totals, responses = [], []
        for sign in (1.0, -1.0):
            moved = positions.copy()
            moved[atom, axis] += sign * step
            charges, model = start_charges, 0.0
            if atom < SOLUTE.size:
                model, charges = tensornet2_resp_numpy_forward(*inputs, moved[SOLUTE])
                model, charges = EV * model.item(), charges[:, -1]
            potential = moved_potential(moved, atom)
            difference = (static if arm == "static" else charges) - classical[SOLUTE]
            totals.append(model + difference @ potential)
            responses.append(charges @ phi)
        return [-(end[0] - end[1]) / (2.0 * step) for end in (totals, responses)]

    actual = np.array([forces[index] for index in coordinates])
    fixed = np.array([without_response[index] for index in coordinates])
    scan = {}
    with ThreadPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        for step in FD_STEPS:
            jobs = [(atom, axis, step) for atom, axis in coordinates]
            total, response = np.array(list(pool.map(derivative, jobs))).T
            scan[step] = {
                "force_max": np.abs(actual - total).max() / EV,
                "solute_force_max": np.abs(actual - total)[: 3 * SOLUTE.size].max() / EV,
                "water_force_max": np.abs(actual - total)[3 * SOLUTE.size :].max() / EV,
            }
            if arm == "dynamic":
                scan[step] |= {
                    "response_force_error": np.abs(actual - fixed - response).max() / EV,
                    "error_without_response": np.abs(fixed - total).max() / EV,
                    "largest_response_force": np.abs(response).max() / EV,
                }
    _report(
        gate="R3",
        arm=arm,
        include_reciprocal=reciprocal,
        geometry=geometry,
        solute_coordinates=3 * SOLUTE.size,
        water_coordinates=3 * water.size,
        embedding_kj_mol=parts["embedding"],
        embedding_error_kj_mol=parts["embedding"] - embedding,
        model_energy_error_ev=parts["model"] / EV - energy.item(),
        scan={f"{step:g}": values for step, values in scan.items()},
    )
    assert abs(parts["model"] / EV - energy.item()) <= ENERGY_LIMIT_EV
    assert abs(parts["embedding"] - embedding) <= EMBEDDING_LIMIT_KJ_MOL
    # Two orders of magnitude in step size must agree, which shows a plateau.
    for step in FD_STEPS[1:]:
        assert scan[step]["force_max"] <= FORCE_LIMIT_EV_ANGSTROM
        if arm == "dynamic":
            assert scan[step]["response_force_error"] <= FORCE_LIMIT_EV_ANGSTROM
            rejected = scan[step]["error_without_response"]
            assert rejected > REJECTION_FACTOR * FORCE_LIMIT_EV_ANGSTROM


@pytest.mark.data
@pytest.mark.reference
@pytest.mark.parametrize("geometry", ["original", "displaced"])
def test_gate_r4_coupling_is_the_full_ewald_energy(alanine, hybrid, geometry):
    """The term against OpenMM, for energies and for the forces on all atoms.

    The ten-frame record of gate R4 uses the same comparison.
    """

    pytest.importorskip("openmm")
    build, static, inputs = hybrid
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    classical = np.asarray(alanine.charges, dtype=np.float64)
    positions = _alanine_positions(alanine, geometry)
    charges = tensornet2_resp_numpy_forward(*inputs, positions[SOLUTE])[1][:, -1]
    rows = np.array([charges, static]) - classical[SOLUTE]
    full, pair_forces = OpenMMEwaldCoupling(box, SOLUTE, classical)(positions, rows)
    potential = _potential(positions, box, SOLUTE, classical, True)
    response = np.zeros_like(pair_forces)
    response[0, SOLUTE] = EV * (
        tensornet2_resp_numpy_forces(
            *inputs, positions[SOLUTE], charge_cotangent=potential / EV, eps=1.0e-4
        )
        - tensornet2_resp_numpy_forces(*inputs, positions[SOLUTE], eps=1.0e-4)
    )
    control = build("control")
    _, model_forces, _ = _evaluate(control, positions, box)

    def at_alpha(alpha, arm, given):
        # The cutoff grows with alpha, so every alpha keeps the same accuracy.
        term = AceFFRespSoluteForceTerm(
            control.model,
            SOLUTE,
            control._bonds,
            atom_count=len(classical),
            real_cutoff=REAL_CUTOFF,
            units=MDUnitSystem(),
            charges=classical,
            alpha=alpha,
            arm=arm,
            static_charges=given,
            reciprocal_cutoff=2.0 * alpha / ALPHA,
        )
        return _evaluate(term, positions, box)[2]["embedding"]

    measured = {}
    for index, arm in enumerate(("dynamic", "static")):
        given = static if arm == "static" else None
        _, forces, parts = _evaluate(build(arm, given), positions, box)
        error = forces - model_forces - pair_forces[index] - response[index]
        _, _, direct = _evaluate(build(arm, given, include_reciprocal=False), positions, box)
        energies = [at_alpha(alpha, arm, given) for alpha in (0.25, ALPHA, 0.32)]
        measured[arm] = {
            "full_kj_mol": full[index],
            "missing_kj_mol": full[index] - parts["embedding"],
            "missing_without_reciprocal_kj_mol": full[index] - direct["embedding"],
            "solute_force_error_ev_angstrom": np.abs(error[SOLUTE]).max() / EV,
            "water_force_error_ev_angstrom": np.abs(error[SOLUTE.size :]).max() / EV,
            "alpha_range_kj_mol": float(np.ptp(energies)),
        }
    _report(gate="R4", geometry=geometry, fp64_kj_mol=(rows @ potential).tolist(), **measured)
    np.testing.assert_allclose(rows @ potential, full, rtol=0, atol=EWALD_AGREEMENT_KJ_MOL)
    for values in measured.values():
        assert abs(values["missing_kj_mol"]) <= R4_RESIDUAL_LIMIT_KJ_MOL
        assert abs(values["missing_without_reciprocal_kj_mol"]) > 0.1
        assert values["solute_force_error_ev_angstrom"] <= R4_FORCE_LIMIT_EV_ANGSTROM
        assert values["water_force_error_ev_angstrom"] <= R4_FORCE_LIMIT_EV_ANGSTROM
        assert values["alpha_range_kj_mol"] <= R4_ALPHA_LIMIT_KJ_MOL


# --- Gate R5: Metal ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def cpu_results(alanine, artifact, hybrid):
    """Return a function that evaluates each geometry and arm once on the CPU."""

    build, static, _ = hybrid
    results = {}

    def evaluate(geometry, arm):
        if (geometry, arm) not in results:
            positions = _alanine_positions(
                alanine, "displaced" if geometry == "corner" else geometry
            )
            if geometry == "corner":
                box = np.asarray(alanine.cell_lengths, dtype=np.float64)
                positions = placed_positions(positions, box, PLACEMENTS["corner"])
            term = build(arm, static if arm == "static" else None)
            results[geometry, arm] = (
                positions,
                _evaluate_hybrid(_classical(artifact), term, positions),
            )
        return results[geometry, arm]

    return evaluate


@pytest.mark.data
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["mlx_cell_pairs", "mlx_cell_tiles", "mlx_interaction32"])
@pytest.mark.parametrize("geometry", ["original", "displaced", "corner"])
@pytest.mark.parametrize("arm", ["control", "static", "dynamic"])
def test_gate_r5_metal_matches_the_cpu(
    artifact, hybrid, cpu_results, arm, geometry, backend, monkeypatch
):
    """The protocol and limits of gate 7 for every arm on every neighbor list."""

    require_strict_fp32()
    build, static, _ = hybrid
    positions, expected = cpu_results(geometry, arm)
    with metal_device(monkeypatch):
        term = build(arm, static if arm == "static" else None)
        measured = _compare_with_rebuilds(
            _classical(artifact), term, positions, backend, expected
        )
    _report(gate="R5", arm=arm, geometry=geometry, backend=backend, **measured)
    _assert_within_limits(measured)


@pytest.mark.data
@pytest.mark.gpu
def test_gate_r5_reciprocal_lattice_on_metal(alanine, hybrid, monkeypatch):
    """Complex exponentials and matrix products at the size of the real system."""

    require_strict_fp32()
    build, static, _ = hybrid
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    classical = np.asarray(alanine.charges, dtype=np.float64)
    positions = _alanine_positions(alanine, "displaced")
    difference = (static - classical[SOLUTE]).astype(np.float32)

    def evaluate():
        cell = Cell.orthorhombic(box)
        term = build("static", static)
        potential, forces = term._reciprocal_part(
            mx.array(positions.astype(np.float32)), term._cell_lengths(cell)
        )
        parts = (potential, *forces(mx.array(difference)))
        return [np.asarray(part, dtype=np.float64) for part in parts]

    on_cpu = evaluate()
    with metal_device(monkeypatch):
        on_metal = evaluate()
    # The same lattice cutoff leaves rounding as the only difference.
    expected = reciprocal_potential(positions, box, SOLUTE, classical, ALPHA, cutoff=2.0)
    errors = {
        "potential_metal": np.abs(on_metal[0] - expected).max(),
        "potential_cpu": np.abs(on_cpu[0] - expected).max(),
        "solute_force_ev_angstrom": np.abs(on_metal[1] - on_cpu[1]).max() / EV,
        "water_force_ev_angstrom": np.abs(on_metal[2] - on_cpu[2]).max() / EV,
    }
    _report(gate="R5", check="reciprocal lattice", **errors)
    assert np.abs(expected).max() > 1.0
    assert np.abs(on_cpu[2]).max() / EV > 10.0 * FORCE_LIMIT_EV_ANGSTROM
    assert errors["potential_metal"] <= METAL_POTENTIAL_LIMIT_KJ_MOL_E
    assert errors["solute_force_ev_angstrom"] <= FORCE_LIMIT_EV_ANGSTROM
    assert errors["water_force_ev_angstrom"] <= FORCE_LIMIT_EV_ANGSTROM


def _report(**values):
    print("RESP_GATE " + json.dumps(values, sort_keys=True))
