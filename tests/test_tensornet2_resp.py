"""Gates R1 and R2 for AceFF-2-RESP-1, on the CPU.

The default tests use random weights. The tests marked ``data`` use the released weights
under ``results/models/aceff_2_resp_1/mlx-fp32``. The upstream program is never run. The
references are an FP64 oracle written from its source text, AMBER charges, AceFF-2.0
forces and the errors that the authors published for the Wiggle150 benchmark.
"""

import json
from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic import tensornet2
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip_weights import _remix_linear, load_mlip_safetensors_package
from mlx_atomistic.mlmm import AceFFSoluteForceTerm
from mlx_atomistic.prep import import_amber_prmtop
from mlx_atomistic.tensornet2 import (
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
    tensornet2_energy,
    tensornet2_energy_forces,
)
from mlx_atomistic.units import MDUnitSystem
from tests.helpers.metal import metal_device, require_strict_fp32
from tests.helpers.tensornet2_numpy_oracle import (
    make_synthetic_resp_fixture,
    make_synthetic_tensornet2_fixture,
    resp_zbl_pair_energy,
    tensornet2_resp_numpy_forces,
    tensornet2_resp_numpy_forward,
)
from tests.helpers.wiggle150 import EV_TO_KCAL_MOL, mae_rmse, read_wiggle150, wiggle150_errors

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
MODELS = ROOT / "results" / "models"
WIGGLE150 = ROOT / "results" / "wiggle150" / "ct5c00015_si_003.xyz"
FROZEN = json.loads((FIXTURES / "mlip" / "aceff2-resp1-oracle.json").read_text())
MOLECULES = FROZEN["molecules"]

# Gate R1 (a) and gate R2. All limits in this file were set before the first MLX result.
ENERGY_LIMIT_EV = 1.0e-4
FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
CHARGE_LIMIT_E = 1.0e-5
ZBL_LIMIT_EV = 1.0e-6

# Gate R1 (b).
WATER_OXYGEN_RANGE_E = (-0.95, -0.75)
CHARGE_ERROR_LIMIT_E = 0.05
CHARGE_CORRELATION_LIMIT = 0.97
RELAXED_FORCE_LIMIT_EV_ANGSTROM = 0.10
FORCE_CORRELATION_LIMIT = 0.998

# Gate R1 (d). Table 1 of arXiv:2608.13355v1, in kcal/mol.
WIGGLE150_LIMIT = 0.01
WIGGLE150_RESP1 = (2.67, 3.41)
WIGGLE150_ACEFF2 = (1.76, 2.34)

# Ring charges of phenylalanine in AMBER ff14SB, from amber14/protein.ff14SB.xml of OpenMM.
# The keys are atom indices in toluene.json.
PHENYLALANINE_RING = {
    1: 0.0118,
    2: -0.1256,
    6: -0.1256,
    3: -0.1704,
    5: -0.1704,
    4: -0.1072,
    10: 0.1330,
    14: 0.1330,
    11: 0.1430,
    13: 0.1430,
    12: 0.1297,
}


def _bundle(config: dict, state: dict) -> tuple[TensorNet2Config, TensorNet2Weights]:
    parsed = TensorNet2Config.from_mapping(config)
    arrays = {name: mx.array(np.asarray(value, np.float32)) for name, value in state.items()}
    return parsed, TensorNet2Weights.from_state_dict(arrays, parsed)


@cache
def _package(folder: str) -> tuple[dict, dict[str, np.ndarray]]:
    path = MODELS / folder / "mlx-fp32"
    if not path.is_dir():
        pytest.skip(f"no converted weights under {path}")
    package = load_mlip_safetensors_package(path)
    return package.config, {name: np.array(value) for name, value in package.weights.items()}


def _evaluate(bundle, z, x, **options) -> tuple[float, np.ndarray, np.ndarray]:
    config, weights = bundle
    output, forces = tensornet2_energy_forces(
        weights, config, np.asarray(z, np.int32), np.asarray(x), coulomb_cutoff=None, **options
    )
    return (
        output.energy_interaction.item(),
        np.asarray(output.charges, float),
        np.asarray(forces, float),
    )


@pytest.fixture(scope="module")
def synthetic():
    config, state = make_synthetic_resp_fixture(seed=5)
    # The released scale is 1, which would hide a term that is not scaled.
    state["std"] = np.array(2.5)
    config |= {"standardize": True, "std": 2.5, "mean": 0.0}
    return config, state, _bundle(config, state)


# --- Gate R1 (a): the FP64 oracle against MLX ------------------------------------------


@pytest.mark.parametrize("total_charge", [0, 1, -2])
def test_random_weights_match_the_oracle(synthetic, total_charge):
    config, state, bundle = synthetic
    molecule = MOLECULES["toluene"]
    z, x = np.array(molecule["atomic_numbers"]), np.array(molecule["positions_angstrom"])
    phi = np.array(molecule["charge_cotangent_v"])
    options = {"q": [total_charge]}
    energy, charges = tensornet2_resp_numpy_forward(config, state, z, x, **options)
    expected = tensornet2_resp_numpy_forces(config, state, z, x, **options)
    coupled = tensornet2_resp_numpy_forces(config, state, z, x, charge_cotangent=phi, **options)

    actual = _evaluate(bundle, z, x, total_charge=total_charge)
    assert actual[0] == pytest.approx(energy[0], abs=ENERGY_LIMIT_EV)
    np.testing.assert_allclose(actual[1], charges, rtol=0, atol=CHARGE_LIMIT_E)
    np.testing.assert_allclose(actual[2], expected, rtol=0, atol=FORCE_LIMIT_EV_ANGSTROM)
    actual = _evaluate(bundle, z, x, total_charge=total_charge, charge_cotangent=phi)
    # The energy excludes the external energy. The force includes its charge response.
    assert actual[0] == pytest.approx(energy[0], abs=ENERGY_LIMIT_EV)
    np.testing.assert_allclose(actual[2], coupled, rtol=0, atol=FORCE_LIMIT_EV_ANGSTROM)
    assert np.abs(coupled - expected).max() > 100 * FORCE_LIMIT_EV_ANGSTROM
    # The cotangent already has the scaled unit, so only the model force is scaled.
    scaled = _evaluate(
        bundle, z, x, total_charge=total_charge, charge_cotangent=phi, energy_scale=3
    )
    assert scaled[0] == pytest.approx(3 * energy[0], abs=3 * ENERGY_LIMIT_EV)
    np.testing.assert_allclose(
        scaled[2], 2 * expected + coupled, rtol=0, atol=3 * FORCE_LIMIT_EV_ANGSTROM
    )


def test_force_term_gives_the_same_energy_and_forces(synthetic):
    config, weights = synthetic[2]
    molecule = MOLECULES["acetate"]
    z, x = np.array(molecule["atomic_numbers"]), np.array(molecule["positions_angstrom"])
    term = AceFFForceTerm(weights, config, z, total_charge=-1, energy_scale=3.0)
    energy, forces = term.energy_forces(mx.array(x, mx.float32))
    expected = _evaluate(synthetic[2], z, x, total_charge=-1, energy_scale=3.0)
    assert energy.item() == pytest.approx(expected[0], abs=ENERGY_LIMIT_EV)
    np.testing.assert_allclose(forces, expected[2], rtol=0, atol=FORCE_LIMIT_EV_ANGSTROM)


@pytest.mark.data
@pytest.mark.parametrize("name", MOLECULES)
def test_oracle_still_gives_the_frozen_values(name):
    config, state = _package("aceff_2_resp_1")
    molecule = MOLECULES[name]
    energy, charges = tensornet2_resp_numpy_forward(
        config,
        state,
        molecule["atomic_numbers"],
        molecule["positions_angstrom"],
        q=[molecule["total_charge"]],
    )
    assert config["source"]["sha256"] == FROZEN["checkpoint_sha256"]
    assert energy[0] == pytest.approx(molecule["energy_ev"], abs=1e-9)
    np.testing.assert_allclose(charges, molecule["charges_e"], rtol=0, atol=1e-9)


@pytest.mark.data
@pytest.mark.parametrize("name", MOLECULES)
def test_released_weights_match_the_frozen_oracle(name):
    _check_frozen_oracle(name)


@pytest.mark.data
@pytest.mark.gpu
@pytest.mark.parametrize("name", MOLECULES)
def test_gate_r5_metal_matches_the_frozen_oracle(name, monkeypatch):
    require_strict_fp32()
    with metal_device(monkeypatch):
        _check_frozen_oracle(name)


def _check_frozen_oracle(name):
    bundle = _bundle(*_package("aceff_2_resp_1"))
    molecule = MOLECULES[name]
    z, x = molecule["atomic_numbers"], molecule["positions_angstrom"]
    total = molecule["total_charge"]
    energy, charges, forces = _evaluate(bundle, z, x, total_charge=total)
    assert energy == pytest.approx(molecule["energy_ev"], abs=ENERGY_LIMIT_EV)
    np.testing.assert_allclose(charges, molecule["charges_e"], rtol=0, atol=CHARGE_LIMIT_E)
    np.testing.assert_allclose(
        forces, molecule["forces_ev_angstrom"], rtol=0, atol=FORCE_LIMIT_EV_ANGSTROM
    )
    phi = np.array(molecule["charge_cotangent_v"])
    _, _, coupled = _evaluate(bundle, z, x, total_charge=total, charge_cotangent=phi)
    np.testing.assert_allclose(
        coupled,
        molecule["forces_with_cotangent_ev_angstrom"],
        rtol=0,
        atol=FORCE_LIMIT_EV_ANGSTROM,
    )


# --- Gate R1 (b): physical checks ------------------------------------------------------


def _zbl_pair(z_i: int, z_j: int, distance: float) -> float:
    r = mx.array([[[0.0, distance], [distance, 0.0]]])
    off_diagonal = ~mx.eye(2, dtype=mx.bool_)[None]
    inverse = mx.where(off_diagonal, 1.0 / mx.maximum(r, 1e-6), 0.0)
    return mx.sum(tensornet2._zbl_per_atom(mx.array([[z_i, z_j]]), r, inverse, off_diagonal)).item()


# C-H, C-C, C-N, C=O and two pairs beyond the cutoff. The energies are FP64 values that a
# separate script computed from the upstream formula in gate R0.
ZBL_PAIRS = [
    (6, 1, 1.09, 0.06935069605),
    (6, 6, 1.52, 0.04507562242),
    (6, 7, 1.335, 0.10798413650),
    (6, 8, 1.229, 0.18315769637),
    (53, 53, 2.6459, 0.0),
    (8, 1, 6.0, 0.0),
]


def _zbl_errors() -> list[float]:
    return [abs(_zbl_pair(z_i, z_j, r) - energy) for z_i, z_j, r, energy in ZBL_PAIRS]


def test_zbl_keeps_the_released_units():
    assert max(_zbl_errors()) < ZBL_LIMIT_EV
    for z_i, z_j, r, energy in ZBL_PAIRS:
        assert resp_zbl_pair_energy(z_i, z_j, r) == pytest.approx(energy, abs=1e-9)
    # The cutoff lies at 5.0 Bohr, not at 5.0 Angstrom.
    assert _zbl_pair(53, 53, 2.6459) == _zbl_pair(53, 53, 4.0) == 0.0
    assert _zbl_pair(53, 53, 2.6) > 0.0


@cache
def _amber_alanine_charges() -> np.ndarray:
    path = FIXTURES / "amber"
    system = import_amber_prmtop(
        prmtop_path=path / "alanine-dipeptide-implicit.prmtop",
        coords_path=path / "alanine-dipeptide-implicit.inpcrd",
    )
    return np.array(system.charges, float)


@cache
def _comparison_forces() -> dict[str, tuple]:
    """Return two geometries away from the minimum with their AceFF-2.0 forces."""

    relaxed = np.array(FROZEN["alanine_dipeptide_relaxed_with_aceff2"]["positions_angstrom"][0])
    displaced = relaxed + 0.05 * np.random.default_rng(3).normal(size=relaxed.shape)
    toluene = MOLECULES["toluene"]
    cases = {
        "toluene": (toluene["atomic_numbers"], np.array(toluene["positions_angstrom"])),
        "alanine": (MOLECULES["alanine_dipeptide"]["atomic_numbers"], displaced),
    }
    aceff2 = _bundle(*_package("aceff_2_0"))
    return {name: (z, x, _evaluate(aceff2, z, x)[2]) for name, (z, x) in cases.items()}


def _physics_failures(bundle) -> set[str]:
    """Return the names of the gate R1 (b) checks that the model fails."""

    failures = set()

    def require(name: str, passed: bool) -> None:
        if not passed:
            failures.add(name)

    def evaluate(z, x):
        result = _evaluate(bundle, z, x)
        # A NaN would fail every check and hide which limit rejects a mistake.
        assert all(np.all(np.isfinite(value)) for value in result)
        return result

    water = MOLECULES["water"]
    _, charges, _ = evaluate(water["atomic_numbers"], water["positions_angstrom"])
    low, high = WATER_OXYGEN_RANGE_E
    require("water oxygen charge", low <= charges[0, -1] <= high)

    toluene = MOLECULES["toluene"]
    _, charges, _ = evaluate(toluene["atomic_numbers"], toluene["positions_angstrom"])
    ring = [abs(charges[i, -1] - value) for i, value in PHENYLALANINE_RING.items()]
    require("toluene ring charges", np.mean(ring) <= CHARGE_ERROR_LIMIT_E)
    positive = np.array(toluene["atomic_numbers"]) == 1
    positive[1] = True  # The ring carbon that carries the methyl group.
    require("toluene charge signs", np.array_equal(charges[:, -1] > 0, positive))

    reference = _amber_alanine_charges()
    z = MOLECULES["alanine_dipeptide"]["atomic_numbers"]
    for x in FROZEN["alanine_dipeptide_relaxed_with_aceff2"]["positions_angstrom"]:
        _, charges, forces = evaluate(z, x)
        error = np.mean(np.abs(charges[:, -1] - reference))
        require("alanine charge error", error <= CHARGE_ERROR_LIMIT_E)
        correlation = np.corrcoef(charges[:, -1], reference)[0, 1]
        require("alanine charge correlation", correlation >= CHARGE_CORRELATION_LIMIT)
        rms = np.sqrt(np.mean(forces**2))
        require("alanine relaxed force", rms <= RELAXED_FORCE_LIMIT_EV_ANGSTROM)

    for name, (numbers, x, expected) in _comparison_forces().items():
        _, _, forces = evaluate(numbers, x)
        correlation = np.corrcoef(forces.ravel(), expected.ravel())[0, 1]
        require(f"{name} force correlation", correlation >= FORCE_CORRELATION_LIMIT)

    require("ZBL pair energies", max(_zbl_errors()) < ZBL_LIMIT_EV)
    return failures


@pytest.mark.data
def test_released_weights_pass_every_physical_check():
    assert _physics_failures(_bundle(*_package("aceff_2_resp_1"))) == set()


# --- Gate R1 (c): known mistakes -------------------------------------------------------


def _with_mistake(name: str, monkeypatch) -> tuple[TensorNet2Config, TensorNet2Weights]:
    """Return the released model with one known mistake switched on."""

    config, state = _package("aceff_2_resp_1")
    state = dict(state)
    if name == "embedding layer reordered":
        for part in ("weight", "bias"):
            key = f"representation_model.tensor_embedding.linears_scalar.1.{part}"
            state[key] = _remix_linear(state[key], key)
    elif name == "edge charges swapped":
        # The two charges are the last two inputs, so swapping their columns is the same.
        for layer in range(config["num_layers"]):
            key = f"representation_model.layers.{layer}.linears_scalar.0.weight"
            state[key] = np.concatenate([state[key][:, :-2], state[key][:, :-3:-1]], axis=1)
    elif name == "charge input X":
        original = tensornet2._interaction_layer

        def features_as_charge_input(*args):
            features, _ = original(*args)
            return features, features

        monkeypatch.setattr(tensornet2, "_interaction_layer", features_as_charge_input)
    elif name == "ZBL converted to eV":
        original_zbl = tensornet2._zbl_per_atom
        monkeypatch.setattr(tensornet2, "_ZBL_CUTOFF", 5.0 * 1.8897261258369282)
        monkeypatch.setattr(
            tensornet2, "_zbl_per_atom", lambda *args: 27.211386024367243 * original_zbl(*args)
        )
    elif name == "ZBL left out":
        monkeypatch.setattr(tensornet2, "_zbl_per_atom", lambda z, r, *_: mx.zeros(r.shape[:2]))
    else:
        equilibrate = tensornet2.charge_equilibrate
        weight = {
            "equilibration by abs(w)": lambda w: mx.sqrt(mx.abs(w) + 1e-12),
            "equilibration by equal shares": mx.ones_like,
        }[name]
        monkeypatch.setattr(
            tensornet2,
            "charge_equilibrate",
            lambda old, w, *args, **kwargs: equilibrate(old, weight(w), *args, **kwargs),
        )
    return _bundle(config, state)


@pytest.mark.data
@pytest.mark.parametrize(
    ("mistake", "expected"),
    [
        ("embedding layer reordered", {"water oxygen charge", "alanine charge correlation"}),
        ("charge input X", {"water oxygen charge", "alanine charge error"}),
        ("edge charges swapped", {"alanine relaxed force", "alanine force correlation"}),
        ("ZBL converted to eV", {"alanine relaxed force", "ZBL pair energies"}),
        ("ZBL left out", {"alanine relaxed force", "ZBL pair energies"}),
    ],
)
def test_known_mistakes_fail_the_physical_checks(mistake, expected, monkeypatch):
    assert expected <= _physics_failures(_with_mistake(mistake, monkeypatch))


# --- Gate R1 (d): published errors on Wiggle150 ----------------------------------------


def _wiggle150_errors(energy) -> tuple[float, float]:
    """Return MAE and RMSE for a function that maps numbers and positions to eV."""

    if not WIGGLE150.is_file():
        pytest.skip(f"no benchmark file at {WIGGLE150}")
    conformers = read_wiggle150(WIGGLE150)
    assert len(conformers) == 153
    errors = wiggle150_errors(
        conformers, lambda c: EV_TO_KCAL_MOL * energy(c.atomic_numbers, c.positions)
    )
    assert errors.shape == (150,)
    assert np.all(np.isfinite(errors))
    return mae_rmse(errors)


def _wiggle150(bundle) -> tuple[float, float]:
    config, weights = bundle

    def energy(z, x) -> float:
        output = tensornet2_energy(weights, config, z.astype(np.int32), x, coulomb_cutoff=None)
        return output.energy_interaction.item()

    return _wiggle150_errors(energy)


@pytest.mark.data
def test_wiggle150_reproduces_the_published_errors_with_the_oracle():
    config, state = _package("aceff_2_resp_1")
    actual = _wiggle150_errors(
        lambda z, x: tensornet2_resp_numpy_forward(config, state, z, x)[0].item()
    )
    assert actual == pytest.approx(WIGGLE150_RESP1, abs=WIGGLE150_LIMIT)


@pytest.mark.data
@pytest.mark.parametrize(
    ("folder", "published"),
    [("aceff_2_resp_1", WIGGLE150_RESP1), ("aceff_2_0", WIGGLE150_ACEFF2)],
)
def test_wiggle150_reproduces_the_published_errors(folder, published):
    actual = _wiggle150(_bundle(*_package(folder)))
    assert actual == pytest.approx(published, abs=WIGGLE150_LIMIT)


@pytest.mark.data
@pytest.mark.parametrize(
    "mistake", ["equilibration by abs(w)", "equilibration by equal shares", "ZBL left out"]
)
def test_wiggle150_rejects_small_mistakes(mistake, monkeypatch):
    """The two equilibration mistakes pass every check of gate R1 (b)."""

    actual = _wiggle150(_with_mistake(mistake, monkeypatch))
    assert actual != pytest.approx(WIGGLE150_RESP1, abs=WIGGLE150_LIMIT)


# --- Gate R2: charges ------------------------------------------------------------------


def _models():
    return [
        pytest.param("synthetic", id="random"),
        pytest.param("aceff_2_resp_1", id="released", marks=pytest.mark.data),
    ]


def _load(name: str, synthetic):
    if name != "synthetic":
        return _bundle(*_package(name))
    # The released formula divides by sum(w^2) + 1e-6. The random weights w are so small
    # that this constant leaves some charge unassigned. An offset makes them large enough.
    config, state, _ = synthetic
    state = dict(state)
    for head in ("charge_predict_0", "charge_predicts.0", "charge_predicts.1"):
        key = f"representation_model.{head}.q_mlp.layers.4.bias"
        state[key] = np.array([state[key][0], 1.0])
    return _bundle(config, state)


@pytest.mark.parametrize("model", _models())
@pytest.mark.parametrize("name", MOLECULES)
def test_charges_conserve_the_total_and_follow_the_symmetries(model, name, synthetic):
    bundle = _load(model, synthetic)
    molecule = MOLECULES[name]
    z = np.array(molecule["atomic_numbers"])
    x = np.array(molecule["positions_angstrom"])
    total = molecule["total_charge"]
    energy, charges, forces = _evaluate(bundle, z, x, total_charge=total)
    # Every step is equilibrated, not only the last one.
    np.testing.assert_allclose(charges.sum(axis=0), total, rtol=0, atol=CHARGE_LIMIT_E)

    rng = np.random.default_rng(8)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    order = rng.permutation(len(z))
    moves = {
        "rotation": (z, x @ rotation.T, slice(None), forces @ rotation.T),
        "inversion": (z, -x, slice(None), -forces),
        "translation": (z, x + [3.0, -2.0, 1.5], slice(None), forces),
        "atom order": (z[order], x[order], order, forces[order]),
    }
    for label, (numbers, moved, index, expected) in moves.items():
        result = _evaluate(bundle, numbers, moved, total_charge=total)
        assert result[0] == pytest.approx(energy, abs=ENERGY_LIMIT_EV), label
        np.testing.assert_allclose(
            result[1], charges[index], rtol=0, atol=CHARGE_LIMIT_E, err_msg=label
        )
        np.testing.assert_allclose(
            result[2], expected, rtol=0, atol=FORCE_LIMIT_EV_ANGSTROM, err_msg=label
        )


@pytest.mark.parametrize("model", _models())
def test_charges_do_not_depend_on_the_periodic_image(model, synthetic):
    config, weights = _load(model, synthetic)
    z = np.array(MOLECULES["alanine_dipeptide"]["atomic_numbers"])
    x = np.array(MOLECULES["alanine_dipeptide"]["positions_angstrom"])
    x = x - x.mean(axis=0)
    box = np.array([30.0, 32.0, 34.0])
    distance = np.linalg.norm(x[:, None] - x[None], axis=-1)
    heavy = z > 1
    bonded = distance < np.where(heavy[:, None] & heavy[None], 1.7, 1.2)
    term = AceFFSoluteForceTerm(
        AceFFForceTerm(weights, config, z, remove_ref_energy=True),
        active_indices=np.arange(len(z)),
        solute_bonds=np.argwhere(np.triu(bonded, 1)),
        atom_count=len(z),
        real_cutoff=12.0,
        units=MDUnitSystem(coordinates="angstrom"),
    )
    lengths = term._cell_lengths(Cell.orthorhombic(box))

    def charges(center):
        wrapped = np.mod(x + np.array(center) * box, box).astype(np.float32)
        split = np.abs(wrapped[:, None] - wrapped[None]).max() > 15.0
        molecule = term._unwrapped_solute(mx.array(wrapped), lengths)
        output = tensornet2_energy(weights, config, z.astype(np.int32), molecule)
        return np.asarray(output.final_charges, float)[:, 0], split

    whole, split = charges((0.5, 0.5, 0.5))
    assert not split
    for center in ((0.0, 0.5, 0.5), (0.5, 1.0, 0.0), (0.0, 0.0, 0.0)):
        moved, split = charges(center)
        assert split
        np.testing.assert_allclose(moved, whole, rtol=0, atol=CHARGE_LIMIT_E)


# --- Interface -------------------------------------------------------------------------


def test_padded_batch_matches_single_molecules(synthetic):
    _, _, bundle = synthetic
    names = ("water", "acetate", "toluene")
    size = 16
    z = np.full((3, size), -1, np.int32)
    x = np.zeros((3, size, 3))
    phi = np.full((3, size), np.nan)
    for row, name in enumerate(names):
        count = len(MOLECULES[name]["atomic_numbers"])
        z[row, :count] = MOLECULES[name]["atomic_numbers"]
        x[row, :count] = MOLECULES[name]["positions_angstrom"]
        phi[row, :count] = MOLECULES[name]["charge_cotangent_v"]
    total = [MOLECULES[name]["total_charge"] for name in names]
    config, weights = bundle
    output, forces = tensornet2_energy_forces(
        weights, config, z, x, total_charge=total, atom_mask=z > 0, charge_cotangent=phi
    )
    for row, name in enumerate(names):
        count = len(MOLECULES[name]["atomic_numbers"])
        energy, charges, expected = _evaluate(
            bundle,
            z[row, :count],
            x[row, :count],
            total_charge=total[row],
            charge_cotangent=phi[row, :count],
        )
        assert output.energy_interaction[row].item() == pytest.approx(energy, abs=ENERGY_LIMIT_EV)
        np.testing.assert_allclose(output.charges[row, :count], charges, atol=CHARGE_LIMIT_E)
        np.testing.assert_allclose(forces[row, :count], expected, atol=FORCE_LIMIT_EV_ANGSTROM)
        assert np.all(np.asarray(output.charges)[row, count:] == 0.0)
        assert np.all(np.asarray(forces)[row, count:] == 0.0)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"model": "tensornet2"}, "Unsupported output_model"),
        ({"model": "tensornet3"}, "Unsupported model"),
        ({"output_model": "ScalarPlusWeightedCoulomb"}, "Unsupported output_model"),
        ({"mp_dim": [6]}, "mp_dim must give one width"),
        ({"mp_dim": [6, 9]}, "mp_dim must give one width"),
        ({"q_dim": 2}, "one charge channel"),
        ({"q_weights": [1.0, 1.0, 1.0]}, "only the final charges"),
        ({"coulomb_cutoff": 10.0}, "only coulomb_cutoff=None"),
        ({"equivariance_invariance_group": "SO(3)"}, "group O"),
        ({"coulomb_damping_cutoff": 3.0}, "coulomb_damping_cutoff=4.6"),
    ],
)
def test_config_selects_the_architecture_by_name(synthetic, changes, match):
    with pytest.raises(ValueError, match=match):
        TensorNet2Config.from_mapping({**synthetic[0], **changes})


def test_unsupported_calls_are_rejected(synthetic):
    config, state, bundle = synthetic
    aceff2_config, aceff2_state = make_synthetic_tensornet2_fixture(seed=1, coulomb_cutoff=None)
    with pytest.raises(ValueError, match="mp_dim is supported only"):
        TensorNet2Config.from_mapping({**aceff2_config, "mp_dim": [8, 8]})
    with pytest.raises(ValueError, match="has shape"):
        _bundle({**config, "mp_dim": [6, 6]}, state)
    water = MOLECULES["water"]
    z, x = np.array(water["atomic_numbers"], np.int32), np.array(water["positions_angstrom"])
    with pytest.raises(ValueError, match="only coulomb_cutoff=None"):
        tensornet2_energy(bundle[1], bundle[0], z, x, coulomb_cutoff=10.0)
    with pytest.raises(ValueError, match="one value for each atom"):
        _evaluate(bundle, z, x, charge_cotangent=np.zeros(4))
    with pytest.raises(ValueError, match="one charge channel"):
        _evaluate(_bundle(aceff2_config, aceff2_state), z, x, charge_cotangent=np.zeros(3))
