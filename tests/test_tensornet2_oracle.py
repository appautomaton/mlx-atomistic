"""Standalone self-tests for the pure-NumPy TensorNet2 oracle and MLIP fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.prep import import_amber_prmtop
from tests.helpers.tensornet2_numpy_oracle import (
    EV_TO_KJ_MOL_OPENMM_UNIT,
    OPENMM_ML_ADAPTER_EV_TO_KJ_MOL,
    make_synthetic_tensornet2_fixture,
    tensornet2_numpy_forces_fd,
    tensornet2_numpy_forward,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "mlip"
ALANINE_PRMTOP = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.prmtop"
ALANINE_INPCRD = REPO_ROOT / "tests" / "fixtures" / "amber" / "alanine-dipeptide-implicit.inpcrd"

ALLOWED_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}


def _load_json(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _random_rotation_matrix(seed: int, proper: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if proper and np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    if not proper and np.linalg.det(q) > 0:
        q[:, 0] *= -1.0
    return q


def test_oracle_module_avoids_mlx_and_torch():
    """Ensure the reference oracle never imports MLX or PyTorch."""

    oracle_src = (REPO_ROOT / "tests" / "helpers" / "tensornet2_numpy_oracle.py").read_text(
        encoding="utf-8"
    )
    assert "import torch" not in oracle_src
    assert "import mlx" not in oracle_src
    assert "from mlx" not in oracle_src
    assert "torch" not in sys.modules


def test_mlip_fixtures_provenance_and_unit_constants():
    """Verify static fixture integrity, provenance hashes, and unit separation."""

    assert EV_TO_KJ_MOL_OPENMM_UNIT != OPENMM_ML_ADAPTER_EV_TO_KJ_MOL
    assert np.isclose(EV_TO_KJ_MOL_OPENMM_UNIT, 96.48533212331002, rtol=0.0, atol=1e-12)
    assert np.isclose(OPENMM_ML_ADAPTER_EV_TO_KJ_MOL, 96.4916, rtol=0.0, atol=1e-12)

    toluene = _load_json("toluene.json")
    assert len(toluene["atomic_numbers"]) == 15
    assert set(toluene["symbols"]) <= ALLOWED_ELEMENTS
    assert toluene["source"]["sha256"] == (
        "bcb9195b128dcf285a028a01f367949b8d1adcb4c7674341dfbed9207155dd63"
    )
    ref = toluene["frozen_references"]["aceff-2.0"]
    assert ref["coulomb_mode"] == "reaction_field"
    assert ref["coulomb_cutoff_angstrom"] == 12.0
    assert ref["coulomb_epsilon_solvent"] == 78.3
    assert ref["remove_ref_energy"] is True

    ejm = _load_json("ejm_31.json")
    assert len(ejm["atomic_numbers"]) == 32
    assert len(ejm["bonds"]) == 33
    assert set(ejm["symbols"]) <= ALLOWED_ELEMENTS
    assert ejm["source"]["sha256"] == (
        "884362a8f7ec95d29a47df170221a22da3911c61d535a6eaaada95ebbacc7c41"
    )
    assert "frozen_references" not in ejm

    charged = _load_json("charged_molecules.json")
    acetate = charged["molecules"]["acetate"]
    methylammonium = charged["molecules"]["methylammonium"]
    assert acetate["charge"] == -1
    assert methylammonium["charge"] == 1
    assert set(acetate["symbols"]) <= ALLOWED_ELEMENTS
    assert set(methylammonium["symbols"]) <= ALLOWED_ELEMENTS
    assert len(acetate["atomic_numbers"]) == 7
    assert len(methylammonium["atomic_numbers"]) == 8


def test_alanine_dipeptide_implicit_ca_imports_as_carbon():
    """Confirm topology element inference labels alanine CA as carbon, not calcium."""

    ps = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
    assert ps.positions.shape == (22, 3)
    ca_indices = [i for i, name in enumerate(ps.atom_names) if name == "CA"]
    assert len(ca_indices) == 1
    assert ps.symbols[ca_indices[0]] == "C"
    assert set(ps.symbols) <= ALLOWED_ELEMENTS


def test_oracle_symmetries_and_net_force_balance():
    """Verify translation, rotation, reflection, permutation invariance and zero net force."""

    toluene = _load_json("toluene.json")
    z = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(toluene["positions_angstrom"], dtype=np.float64)
    cfg, sd = make_synthetic_tensornet2_fixture(seed=11)

    e0, f0 = tensornet2_numpy_forces_fd(cfg, sd, z, pos, eps=1e-6)
    assert np.all(np.isfinite(e0)) and np.all(np.isfinite(f0))
    # Central FD noise floor at eps=1e-6 in float64 is ~1e-7 across 15 atoms.
    assert np.linalg.norm(f0.sum(axis=0)) < 1e-6

    shift = np.array([12.3, -4.5, 7.8])
    e_tr = tensornet2_numpy_forward(cfg, sd, z, pos + shift)
    np.testing.assert_allclose(e_tr, e0, rtol=1e-12, atol=1e-12)

    rot = _random_rotation_matrix(seed=23, proper=True)
    e_rot, f_rot = tensornet2_numpy_forces_fd(cfg, sd, z, pos @ rot.T, eps=1e-6)
    np.testing.assert_allclose(e_rot, e0, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(f_rot, f0 @ rot.T, rtol=1e-6, atol=1e-6)

    refl = _random_rotation_matrix(seed=29, proper=False)
    e_ref = tensornet2_numpy_forward(cfg, sd, z, pos @ refl.T)
    np.testing.assert_allclose(e_ref, e0, rtol=1e-11, atol=1e-11)

    perm = np.random.default_rng(31).permutation(len(z))
    e_perm, f_perm = tensornet2_numpy_forces_fd(cfg, sd, z[perm], pos[perm], eps=1e-6)
    np.testing.assert_allclose(e_perm, e0, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(f_perm, f0[perm], rtol=1e-6, atol=1e-6)


def test_oracle_charge_equilibration_and_charged_molecules():
    """Verify per-channel QEq sums exactly to target Q for Q=-1, 0, +1 and batches."""

    charged = _load_json("charged_molecules.json")["molecules"]
    ac = charged["acetate"]
    ma = charged["methylammonium"]
    cfg, sd = make_synthetic_tensornet2_fixture(seed=7)

    z_ac = np.asarray(ac["atomic_numbers"], dtype=np.int64)
    p_ac = np.asarray(ac["positions_angstrom"], dtype=np.float64)
    e_ac_neg, d_ac = tensornet2_numpy_forward(
        cfg, sd, z_ac, p_ac, q=np.array([-1.0]), return_details=True
    )
    e_ac_zero = tensornet2_numpy_forward(cfg, sd, z_ac, p_ac, q=np.array([0.0]))
    assert abs(float(e_ac_neg[0] - e_ac_zero[0])) > 1e-4
    # Upstream ChargePredict.qeq adds epsilon=1e-6 to sum(f^2), giving tiny
    # predictable residual |sum(q) - Q| = eps/(sum(f^2)+eps) * |dQ| (~1e-3 max at small scale).
    for layer_q in d_ac["charge_list"]:
        np.testing.assert_allclose(layer_q.sum(axis=0), -1.0, atol=2e-3)

    z_ma = np.asarray(ma["atomic_numbers"], dtype=np.int64)
    p_ma = np.asarray(ma["positions_angstrom"], dtype=np.float64)
    e_ma, d_ma = tensornet2_numpy_forward(
        cfg, sd, z_ma, p_ma, q=np.array([1.0]), return_details=True
    )
    for layer_q in d_ma["charge_list"]:
        np.testing.assert_allclose(layer_q.sum(axis=0), 1.0, atol=2e-3)

    # Combined 2-molecule batch reproduces individual energies and per-molecule charge sums.
    z_b = np.concatenate([z_ac, z_ma], axis=0)
    p_b = np.concatenate([p_ac, p_ma + np.array([30.0, 0.0, 0.0])], axis=0)
    batch = np.array([0] * len(z_ac) + [1] * len(z_ma), dtype=np.int64)
    q_b = np.array([-1.0, 1.0], dtype=np.float64)
    e_b, d_b = tensornet2_numpy_forward(cfg, sd, z_b, p_b, batch=batch, q=q_b, return_details=True)
    np.testing.assert_allclose(e_b, np.array([e_ac_neg[0], e_ma[0]]), rtol=1e-12, atol=1e-12)
    for layer_q in d_b["charge_list"]:
        np.testing.assert_allclose(layer_q[batch == 0].sum(axis=0), -1.0, atol=2e-3)
        np.testing.assert_allclose(layer_q[batch == 1].sum(axis=0), 1.0, atol=2e-3)


def test_oracle_dq_dr_sensitivity_and_gas_vs_reaction_field():
    """Confirm finite-difference forces include dq/dR and RF differs from gas-phase Coulomb."""

    toluene = _load_json("toluene.json")
    z = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(toluene["positions_angstrom"], dtype=np.float64)
    cfg, sd = make_synthetic_tensornet2_fixture(seed=17)

    e_gas, d_gas = tensornet2_numpy_forward(
        cfg, sd, z, pos, coulomb_cutoff=None, return_details=True
    )
    e_rf, d_rf = tensornet2_numpy_forward(
        cfg,
        sd,
        z,
        pos,
        coulomb_cutoff=12.0,
        coulomb_epsilon_solvent=78.3,
        return_details=True,
    )
    assert abs(float(e_gas[0] - e_rf[0])) > 1e-4
    # Charges themselves depend only on short-range backbone, so gas and RF share q(R).
    np.testing.assert_allclose(d_gas["charges"], d_rf["charges"], rtol=1e-12, atol=1e-12)

    # Perturb one atom coordinate and verify charges move (nonzero dq/dR).
    pos_p = pos.copy()
    pos_p[0, 0] += 1e-3
    _, d_p = tensornet2_numpy_forward(cfg, sd, z, pos_p, coulomb_cutoff=None, return_details=True)
    dq_norm = np.linalg.norm(d_p["charges"] - d_gas["charges"])
    assert dq_norm > 1e-5


def test_oracle_std_prior_reduce_mean_order():
    """Verify exact model.py ordering: std -> atomref prior -> reduce -> +mean once/mol."""

    charged = _load_json("charged_molecules.json")["molecules"]
    ac = charged["acetate"]
    z = np.asarray(ac["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(ac["positions_angstrom"], dtype=np.float64)

    mean_val = -100.0
    std_val = 2.5
    cfg_raw, sd_raw = make_synthetic_tensornet2_fixture(
        seed=5, standardize=False, mean=None, std=None, with_atomref=False
    )
    e_raw = tensornet2_numpy_forward(cfg_raw, sd_raw, z, pos)

    cfg_full, sd_full = make_synthetic_tensornet2_fixture(
        seed=5,
        standardize=True,
        mean=mean_val,
        std=std_val,
        with_atomref=True,
        remove_ref_energy=False,
    )
    atomref_sum = float(sd_full["prior_model.0.atomref.weight"].reshape(-1)[z].sum())

    e_full = tensornet2_numpy_forward(cfg_full, sd_full, z, pos)
    expected_full = e_raw[0] * std_val + atomref_sum + mean_val
    np.testing.assert_allclose(e_full[0], expected_full, rtol=1e-12, atol=1e-12)

    # remove_ref_energy=True drops atomref while keeping std and once-per-molecule mean.
    e_no_ref = tensornet2_numpy_forward(cfg_full, sd_full, z, pos, remove_ref_energy=True)
    np.testing.assert_allclose(e_no_ref[0], e_raw[0] * std_val + mean_val, rtol=1e-12, atol=1e-12)

    # Two identical molecules in one batch add mean ONCE per molecule, not once per batch.
    z2 = np.concatenate([z, z])
    p2 = np.concatenate([pos, pos + np.array([25.0, 0.0, 0.0])])
    batch2 = np.array([0] * len(z) + [1] * len(z), dtype=np.int64)
    e_batch = tensornet2_numpy_forward(cfg_full, sd_full, z2, p2, batch=batch2)
    np.testing.assert_allclose(e_batch, np.array([expected_full, expected_full]), rtol=1e-12)


@pytest.mark.parametrize("group", ["O(3)", "SO(3)"])
def test_oracle_ejm31_finite_both_groups(group: str):
    """Run the 32-atom ejm_31 ligand fixture through both O(3) and SO(3) modes."""

    ejm = _load_json("ejm_31.json")
    z = np.asarray(ejm["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(ejm["positions_angstrom"], dtype=np.float64)
    cfg, sd = make_synthetic_tensornet2_fixture(seed=41, equivariance_invariance_group=group)
    energy, details = tensornet2_numpy_forward(cfg, sd, z, pos, return_details=True)
    assert np.all(np.isfinite(energy))
    for layer_q in details["charge_list"]:
        np.testing.assert_allclose(layer_q.sum(axis=0), 0.0, atol=5e-4)
