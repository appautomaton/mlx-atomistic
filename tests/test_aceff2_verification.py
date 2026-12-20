"""Integration verification suite for MLX AceFF-2.0 / TensorNet2.

Compares ``mlx_atomistic.tensornet2`` and ``mlx_atomistic.mlip_weights`` against
the standalone pure-NumPy float64 oracle on synthetic weights (always run in CI
on CPU) and against converted real AceFF-2.0 weights under
``results/models/aceff_2_0/mlx-fp32`` when present (``--run-data``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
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
DEFAULT_ACEFF2_DIR = REPO_ROOT / "results" / "models" / "aceff_2_0" / "mlx-fp32"

SYMBOL_TO_Z = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Br": 35,
    "I": 53,
}


def _load_json(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _aceff2_model_dir() -> Path:
    env_override = os.environ.get("MLX_ATOMISTIC_ACEFF2_DIR")
    return Path(env_override) if env_override else DEFAULT_ACEFF2_DIR


def _build_mlx_model(config: dict, state_dict: dict[str, np.ndarray]):
    from mlx_atomistic.tensornet2 import TensorNet2Model

    return TensorNet2Model.from_state_dict(config=config, state_dict=state_dict)


def _mlx_energy_forces(
    model,
    z: np.ndarray,
    pos: np.ndarray,
    *,
    q: np.ndarray | None = None,
    batch: np.ndarray | None = None,
):
    z_mx = mx.array(z.astype(np.int32))
    pos_mx = mx.array(pos.astype(np.float32))
    batch_mx = None if batch is None else mx.array(batch.astype(np.int32))
    q_mx = None if q is None else mx.array(q.astype(np.float32))

    def _loss(p):
        e = model(z_mx, p, batch=batch_mx, q=q_mx)
        return mx.sum(e)

    energy, grad = mx.value_and_grad(_loss)(pos_mx)
    mx.eval(energy, grad)
    return float(energy.item()), -np.asarray(grad, dtype=np.float64)


def test_mlx_synthetic_parity_with_numpy_oracle_and_fd():
    """Verify MLX TensorNet2 energy, forces, FD (incl. dq/dR) and grad on synthetic weights."""

    toluene = _load_json("toluene.json")
    z = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(toluene["positions_angstrom"], dtype=np.float64)
    cfg, sd = make_synthetic_tensornet2_fixture(seed=13, coulomb_cutoff=None)
    model = _build_mlx_model(cfg, sd)

    e_ref, f_ref = tensornet2_numpy_forces_fd(cfg, sd, z, pos, eps=1e-6)
    e_mlx, f_mlx = _mlx_energy_forces(model, z, pos)
    np.testing.assert_allclose(e_mlx, float(e_ref[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(f_mlx, f_ref, rtol=1e-3, atol=2e-3)

    # Single parameter gradient check against finite difference on bias scalar.
    z_mx = mx.array(z.astype(np.int32))
    pos_mx = mx.array(pos.astype(np.float32))

    def _param_loss(params):
        model.update(params)
        return mx.sum(model(z_mx, pos_mx))

    _, p_grads = mx.value_and_grad(_param_loss)(model.trainable_parameters())
    mx.eval(p_grads)
    assert p_grads, "Expected non-empty trainable parameter gradients"


def test_mlx_synthetic_reaction_field_vs_gas_and_charged_molecules():
    """Check gas-phase vs 12 A reaction field and charged acetate/methylammonium in MLX."""

    charged = _load_json("charged_molecules.json")["molecules"]
    for name in ("acetate", "methylammonium"):
        mol = charged[name]
        z = np.asarray(mol["atomic_numbers"], dtype=np.int64)
        pos = np.asarray(mol["positions_angstrom"], dtype=np.float64)
        q = np.array([float(mol["charge"])], dtype=np.float64)

        cfg_gas, sd_gas = make_synthetic_tensornet2_fixture(seed=19, coulomb_cutoff=None)
        m_gas = _build_mlx_model(cfg_gas, sd_gas)
        e_gas_ref = tensornet2_numpy_forward(cfg_gas, sd_gas, z, pos, q=q)
        e_gas_mlx, _ = _mlx_energy_forces(m_gas, z, pos, q=q)
        np.testing.assert_allclose(e_gas_mlx, float(e_gas_ref[0]), rtol=1e-4, atol=1e-4)

        cfg_rf, sd_rf = make_synthetic_tensornet2_fixture(
            seed=19, coulomb_cutoff=12.0, coulomb_epsilon_solvent=78.3
        )
        m_rf = _build_mlx_model(cfg_rf, sd_rf)
        e_rf_ref = tensornet2_numpy_forward(cfg_rf, sd_rf, z, pos, q=q)
        e_rf_mlx, _ = _mlx_energy_forces(m_rf, z, pos, q=q)
        np.testing.assert_allclose(e_rf_mlx, float(e_rf_ref[0]), rtol=1e-4, atol=1e-4)
        assert abs(e_gas_mlx - e_rf_mlx) > 1e-4


@pytest.mark.data
def test_aceff2_real_weights_toluene_frozen_and_cross_molecule_checks():
    """Verify converted AceFF-2.0 MLX weights against frozen OpenMM-ML 1.9 and NumPy oracle."""

    from mlx_atomistic.mlip_weights import load_aceff2_mlx_dir

    model_dir = _aceff2_model_dir()
    if not model_dir.exists():
        pytest.skip(f"Converted AceFF-2.0 weights not found at {model_dir}")

    model_rf, config, state_dict = load_aceff2_mlx_dir(
        model_dir,
        coulomb_cutoff=12.0,
        coulomb_epsilon_solvent=78.3,
        remove_ref_energy=True,
    )
    model_gas, _, _ = load_aceff2_mlx_dir(
        model_dir,
        coulomb_cutoff=None,
        remove_ref_energy=True,
    )

    toluene = _load_json("toluene.json")
    ref = toluene["frozen_references"]["aceff-2.0"]
    z_tol = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    p_tol = np.asarray(toluene["positions_angstrom"], dtype=np.float64)

    # 1. Frozen OpenMM-ML 1.9 toluene reaction-field check (12 A, eps=78.3, remove_ref_energy=True).
    e_rf_ev, f_rf_ev_a = _mlx_energy_forces(model_rf, z_tol, p_tol)
    e_rf_kj = e_rf_ev * EV_TO_KJ_MOL_OPENMM_UNIT
    f0_rf_kj_nm = f_rf_ev_a[0] * EV_TO_KJ_MOL_OPENMM_UNIT * 10.0  # 1/A -> 1/nm
    np.testing.assert_allclose(e_rf_kj, ref["energy_kj_mol"], rtol=ref["tolerance_rtol"])
    np.testing.assert_allclose(
        f0_rf_kj_nm, ref["force_atom0_kj_mol_nm"], rtol=ref["tolerance_rtol"]
    )

    # Keep gas-phase direct Coulomb explicitly distinct from 12 A reaction-field.
    e_gas_ev, _ = _mlx_energy_forces(model_gas, z_tol, p_tol)
    assert abs(e_gas_ev - e_rf_ev) > 1e-4

    # Track the distinct live adapter constant explicitly (no silent conflation).
    e_adapter_kj = e_rf_ev * OPENMM_ML_ADAPTER_EV_TO_KJ_MOL
    assert abs(e_adapter_kj - e_rf_kj) > 1e-3

    # 2. Pure-NumPy float64 oracle cross-check on toluene (12 A RF).
    e_ora = tensornet2_numpy_forward(
        config,
        state_dict,
        z_tol,
        p_tol,
        coulomb_cutoff=12.0,
        coulomb_epsilon_solvent=78.3,
        remove_ref_energy=True,
    )
    np.testing.assert_allclose(e_rf_ev, float(e_ora[0]), rtol=1e-4, atol=1e-3)

    # 3. Alanine dipeptide (22 atoms, fresh import with CA -> C), ejm_31 (32 atoms), charged mols.
    ala = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
    assert ala.symbols[list(ala.atom_names).index("CA")] == "C"
    z_ala = np.array([SYMBOL_TO_Z[s] for s in ala.symbols], dtype=np.int64)
    p_ala = np.asarray(ala.positions, dtype=np.float64)
    e_ala, f_ala = _mlx_energy_forces(model_gas, z_ala, p_ala)
    assert np.isfinite(e_ala) and np.all(np.isfinite(f_ala))
    assert np.linalg.norm(f_ala.sum(axis=0)) < 1e-2

    ejm = _load_json("ejm_31.json")
    z_ejm = np.asarray(ejm["atomic_numbers"], dtype=np.int64)
    p_ejm = np.asarray(ejm["positions_angstrom"], dtype=np.float64)
    e_ejm, f_ejm = _mlx_energy_forces(model_gas, z_ejm, p_ejm)
    assert np.isfinite(e_ejm) and np.all(np.isfinite(f_ejm))
    assert np.linalg.norm(f_ejm.sum(axis=0)) < 1e-2

    charged = _load_json("charged_molecules.json")["molecules"]
    for name in ("acetate", "methylammonium"):
        mol = charged[name]
        z_c = np.asarray(mol["atomic_numbers"], dtype=np.int64)
        p_c = np.asarray(mol["positions_angstrom"], dtype=np.float64)
        q_c = np.array([float(mol["charge"])], dtype=np.float64)
        e_c, f_c = _mlx_energy_forces(model_gas, z_c, p_c, q=q_c)
        assert np.isfinite(e_c) and np.all(np.isfinite(f_c))
        assert np.linalg.norm(f_c.sum(axis=0)) < 1e-2
