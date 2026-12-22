"""Contract of the RESP-1 solute term and gates R3 and R4, on the CPU.

The default tests use random weights. The gates use the released weights and need
``--run-data``. Gate R4 also needs OpenMM and ``--run-reference``. All limits were written
before the first run. Run with ``-s`` to print the measured values.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.artifacts import build_mlx_system_from_artifact
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.mlmm import (
    AceFFRespSoluteForceTerm,
    AceFFSoluteForceTerm,
    SoluteGeometryError,
    conformer_averaged_charges,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.prep.mlmm import strip_solute_internal_terms
from mlx_atomistic.tensornet2 import AceFFForceTerm, TensorNet2Config, TensorNet2Weights
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K, MDUnitSystem
from tests.helpers.mlmm_alanine import (
    ALPHA,
    REAL_CUTOFF,
    SOLUTE,
    artifact_from_disk,
    displaced_positions,
    load_full_system,
    solute_atomic_numbers,
)
from tests.helpers.mlmm_resp import (
    EV,
    OpenMMEwaldCoupling,
    alanine_conformers,
    direct_potential,
    load_resp1,
    reciprocal_potential,
)
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
    tensornet2_resp_numpy_forward,
)
from tests.test_mlmm_hybrid_gates import FD_STEPS, _selected_water

ENERGY_LIMIT_EV = 1.0e-5
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
EMBEDDING_LIMIT_KJ_MOL = 5.0e-3
# Without the charge response the forces must miss the reference by this factor.
REJECTION_FACTOR = 10.0
EWALD_AGREEMENT_KJ_MOL = 1.0e-3

BOX = np.array([30.0, 32.0, 34.0])
ATOM_COUNT = 40
# The solute is scattered over the system and out of order on purpose.
ACTIVE = np.random.default_rng(3).permutation(ATOM_COUNT)[: SOLUTE.size]
OTHERS = np.setdiff1d(np.arange(ATOM_COUNT), ACTIVE)
ARMS = ("control", "static", "dynamic")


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


def _model(synthetic, solute, **overrides):
    settings = {"coulomb_cutoff": None, "remove_ref_energy": True, **overrides}
    return AceFFForceTerm(synthetic[1], synthetic[0], solute[1], **settings)


def _term(synthetic, solute, system, arm, *, length=1.0, **overrides):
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
    return AceFFRespSoluteForceTerm(_model(synthetic, solute), **settings)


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


# --- Contract ----------------------------------------------------------------------------


@pytest.mark.parametrize("length", [1.0, 0.1], ids=["angstrom", "nanometer"])
@pytest.mark.parametrize("arm", ARMS)
def test_energy_and_forces_match_fp64(synthetic, solute, system, frozen, arm, length):
    _, _, raw, state = synthetic
    stored = (length * system[0]).astype(np.float32)
    options = {"static_charges": frozen} if arm == "static" else {}
    term = _term(synthetic, solute, system, arm, length=length, **options)
    energy, forces, parts = _evaluate(term, stored, length * BOX)
    start = stored.astype(np.float64) / length
    start[ACTIVE] = _molecule(solute, start)

    def reference(positions):
        model, charges = tensornet2_resp_numpy_forward(raw, state, solute[1], positions[ACTIVE])
        used = {"control": system[1][ACTIVE], "static": frozen, "dynamic": charges[:, -1]}[arm]
        potential = direct_potential(positions, BOX, np.asarray(ACTIVE), system[1], ALPHA)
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


@pytest.mark.parametrize("arm", ["static", "dynamic"])
def test_periodic_images_change_nothing(synthetic, solute, system, frozen, arm):
    options = {"static_charges": frozen} if arm == "static" else {}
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
        ("dynamic", {"charges": np.zeros(39)}, "charges must hold 40"),
        ("dynamic", {"charges": np.full(40, 0.1)}, "classical solute charges must sum to zero"),
    ],
)
def test_wrong_settings_are_rejected(synthetic, solute, system, arm, setting, message):
    with pytest.raises(ValueError, match=message):
        _term(synthetic, solute, system, arm, **setting)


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
    potential = direct_potential(positions.astype(np.float64), box, SOLUTE, charges, ALPHA)
    expected = (model_charges[:, -1] - charges[SOLUTE]) @ potential
    assert parts["embedding"] == pytest.approx(expected, abs=EMBEDDING_LIMIT_KJ_MOL)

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


# --- Gates R3 and R4 ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def hybrid(alanine, tmp_path_factory):
    """Return the stripped artifact, the weights and the static charges."""

    config, weights, raw, state = load_resp1()
    artifact = artifact_from_disk(
        strip_solute_internal_terms(alanine, SOLUTE), tmp_path_factory.mktemp("stripped")
    )
    numbers = solute_atomic_numbers(alanine)
    model = AceFFForceTerm(weights, config, numbers, coulomb_cutoff=None, remove_ref_energy=True)
    record = artifact.metadata["protocol_metadata"]["mlmm"]
    static = conformer_averaged_charges(
        model, alanine_conformers(), record["solute_indices"], record["solute_bonds"]
    )

    def build(arm, charges=None):
        return AceFFRespSoluteForceTerm.from_artifact(
            artifact, weights, config, arm=arm, static_charges=charges
        )

    return build, static, lambda x: tensornet2_resp_numpy_forward(raw, state, numbers, x)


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
@pytest.mark.parametrize("arm", ["static", "dynamic"])
def test_gate_r3_forces_are_the_derivative_of_the_energy(alanine, hybrid, arm, geometry):
    build, static, oracle = hybrid
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    classical = np.asarray(alanine.charges, dtype=np.float64)
    positions = _alanine_positions(alanine, geometry)
    energy, start_charges = oracle(positions[SOLUTE])
    start_charges = start_charges[:, -1]
    phi = direct_potential(positions, box, SOLUTE, classical, ALPHA)
    term = build(arm, static if arm == "static" else None)
    _, forces, parts = _evaluate(term, positions, box)
    # Same charges, but held fixed. This leaves out the charge response.
    _, without_response, _ = _evaluate(build("static", start_charges), positions, box)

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
                model, charges = oracle(moved[SOLUTE])
                model, charges = EV * model.item(), charges[:, -1]
            potential = direct_potential(moved, box, SOLUTE, classical, ALPHA)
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
def test_gate_r4_missing_part_is_the_reciprocal_sum(alanine, hybrid, geometry):
    """Two independent routes to the energy that the direct-space coupling leaves out.

    Gate R4 itself is a measurement on ten frames. This checks that the measured
    quantity is what the plan says it is.
    """

    pytest.importorskip("openmm")
    _, static, oracle = hybrid
    box = np.asarray(alanine.cell_lengths, dtype=np.float64)
    classical = np.asarray(alanine.charges, dtype=np.float64)
    positions = _alanine_positions(alanine, geometry)
    rows = np.array([oracle(positions[SOLUTE])[1][:, -1], static]) - classical[SOLUTE]
    full = np.array(OpenMMEwaldCoupling(box, SOLUTE, classical)(positions, rows))
    direct = rows @ direct_potential(positions, box, SOLUTE, classical, ALPHA)
    missing = rows @ reciprocal_potential(positions, box, SOLUTE, classical, ALPHA)
    _report(
        gate="R4",
        geometry=geometry,
        arms=["dynamic", "static"],
        full_kj_mol=full.tolist(),
        direct_kj_mol=direct.tolist(),
        missing_kj_mol=(full - direct).tolist(),
        reciprocal_sum_kj_mol=missing.tolist(),
    )
    np.testing.assert_allclose(full - direct, missing, rtol=0, atol=EWALD_AGREEMENT_KJ_MOL)


def _report(**values):
    print("RESP_GATE " + json.dumps(values, sort_keys=True))
