"""Integration verification suite for MLX AceFF-2.0 / TensorNet2.

Compares ``mlx_atomistic.tensornet2`` and ``mlx_atomistic.mlip_weights`` against
the standalone pure-NumPy float64 oracle on synthetic weights (always run in CI
on CPU) and against converted real AceFF-2.0 weights under
``results/models/aceff_2_0/mlx-fp32`` when present (``--run-data``).
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from mlx_atomistic.prep import import_amber_prmtop
from mlx_atomistic.tensornet2 import (
    EV_TO_KJ_MOL_CODATA,
    OPENMM_ML_ADAPTER_EV_TO_KJ_MOL,
    TensorNet2Config,
    TensorNet2Weights,
    _linear,
    tensornet2_energy,
    tensornet2_energy_forces,
)
from tests.helpers.tensornet2_numpy_oracle import (
    EV_TO_KJ_MOL_OPENMM_UNIT,
    make_synthetic_tensornet2_fixture,
    tensornet2_numpy_forces_fd,
    tensornet2_numpy_forward,
)
from tests.helpers.tensornet2_numpy_oracle import (
    OPENMM_ML_ADAPTER_EV_TO_KJ_MOL as ORACLE_ADAPTER_EV_TO_KJ_MOL,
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


def _build_mlx_bundle(
    config: dict,
    state_dict: dict[str, np.ndarray],
) -> tuple[TensorNet2Config, TensorNet2Weights]:
    cfg = TensorNet2Config.from_mapping(config)
    mx_sd = {k: mx.array(np.asarray(v, dtype=np.float32)) for k, v in state_dict.items()}
    weights = TensorNet2Weights.from_state_dict(mx_sd, cfg)
    return cfg, weights


def _mlx_eval_single(
    weights: TensorNet2Weights,
    cfg: TensorNet2Config,
    z: np.ndarray,
    pos: np.ndarray,
    *,
    total_charge: float = 0.0,
    coulomb_cutoff: float | None = None,
    remove_ref_energy: bool | None = None,
    energy_scale: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    kwargs: dict[str, object] = {
        "total_charge": total_charge,
        "coulomb_cutoff": coulomb_cutoff,
        "energy_scale": energy_scale,
    }
    if remove_ref_energy is not None:
        kwargs["remove_ref_energy"] = remove_ref_energy
    out, forces = tensornet2_energy_forces(weights, cfg, z.astype(np.int32), pos, **kwargs)
    mx.eval(out.energy_interaction, out.charges, forces)
    return (
        float(np.asarray(out.total_energy_f64()).item()),
        np.asarray(forces, dtype=np.float64),
        np.asarray(out.charges, dtype=np.float64),
    )


def test_mlx_synthetic_parity_with_numpy_oracle_and_fd():
    """Verify MLX TensorNet2 energy, all forces, FD (incl. dq/dR), and param grad vs oracle."""

    assert EV_TO_KJ_MOL_CODATA == EV_TO_KJ_MOL_OPENMM_UNIT
    assert OPENMM_ML_ADAPTER_EV_TO_KJ_MOL == ORACLE_ADAPTER_EV_TO_KJ_MOL

    toluene = _load_json("toluene.json")
    z = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    pos = np.asarray(toluene["positions_angstrom"], dtype=np.float64)
    cfg_dict, sd = make_synthetic_tensornet2_fixture(seed=13, coulomb_cutoff=None)
    cfg, weights = _build_mlx_bundle(cfg_dict, sd)

    e_ref, f_ref = tensornet2_numpy_forces_fd(cfg_dict, sd, z, pos, eps=1e-6)
    e_mlx, f_mlx, charges_mlx = _mlx_eval_single(weights, cfg, z, pos, coulomb_cutoff=None)
    np.testing.assert_allclose(e_mlx, float(e_ref[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(f_mlx, f_ref, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(charges_mlx.sum(axis=0), 0.0, atol=5e-4)

    # Single parameter gradient check against central finite difference on final readout weight.
    weight_key = "output_model.output_network.layers.2.weight"
    base_w = np.asarray(weights.output_network[-1].weight, dtype=np.float32)
    z_mx = mx.array(z.astype(np.int32))
    pos_mx = mx.array(pos.astype(np.float32))

    def _loss_with_weight(w_val: mx.array) -> mx.array:
        last = replace(weights.output_network[-1], weight=w_val)
        w_tmp = replace(weights, output_network=(*weights.output_network[:-1], last))
        out = tensornet2_energy(w_tmp, cfg, z_mx, pos_mx, coulomb_cutoff=None)
        return out.energy_interaction

    grad_w = mx.grad(_loss_with_weight)(mx.array(base_w, dtype=mx.float32))
    mx.eval(grad_w)
    eps = 1e-3
    sd_p = dict(sd)
    w_p = sd[weight_key].copy()
    w_p[0, 0] += eps
    sd_p[weight_key] = w_p
    sd_m = dict(sd)
    w_m = sd[weight_key].copy()
    w_m[0, 0] -= eps
    sd_m[weight_key] = w_m
    e_p = float(tensornet2_numpy_forward(cfg_dict, sd_p, z, pos)[0])
    e_m = float(tensornet2_numpy_forward(cfg_dict, sd_m, z, pos)[0])
    fd_grad = (e_p - e_m) / (2.0 * eps)
    np.testing.assert_allclose(float(np.asarray(grad_w)[0, 0]), fd_grad, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("coulomb_cutoff", [None, 5.0], ids=["direct", "reaction-field"])
@pytest.mark.parametrize("group", ["O(3)", "SO(3)"])
def test_full_strength_layers_match_the_fp64_oracle(group, coulomb_cutoff):
    """Compare energy and forces where every layer and Coulomb term is far above the limit."""

    molecule = _load_json("charged_molecules.json")["molecules"]["acetate"]
    z = np.asarray(molecule["atomic_numbers"], dtype=np.int64)
    # The oracle and the runtime read the same rounded inputs. Only the arithmetic differs.
    pos = np.asarray(molecule["positions_angstrom"], dtype=np.float32).astype(np.float64)
    config, state = make_synthetic_tensornet2_fixture(
        seed=2,
        equivariance_invariance_group=group,
        coulomb_cutoff=coulomb_cutoff,
        # Total energies would hide a small error behind hundreds of eV.
        with_atomref=False,
        standardize=False,
        scale=None,
    )
    state = {name: value.astype(np.float32).astype(np.float64) for name, value in state.items()}
    charge = np.array([-1.0])

    def energy(settings, weights):
        return float(tensornet2_numpy_forward(settings, weights, z, pos, q=charge)[0])

    expected = energy(config, state)
    energy_limit, force_limit = 2.0e-5, 5.0e-5
    # Show that the oracle itself depends on each part this test protects.
    silent = {
        name: np.zeros_like(value) if ".linears_tensor." in name and ".layers." in name else value
        for name, value in state.items()
    }
    assert abs(energy(config, silent) - expected) > 100.0 * energy_limit
    other = {**config, "equivariance_invariance_group": "SO(3)" if group == "O(3)" else "O(3)"}
    assert abs(energy(other, state) - expected) > 10.0 * energy_limit
    if coulomb_cutoff is not None:
        vacuum = {**config, "coulomb_epsilon_solvent": 1.0}
        assert abs(energy(vacuum, state) - expected) > 100.0 * energy_limit

    cfg, weights = _build_mlx_bundle(config, state)
    actual, forces, _ = _mlx_eval_single(
        weights, cfg, z, pos, total_charge=-1.0, coulomb_cutoff=coulomb_cutoff
    )
    _, expected_forces = tensornet2_numpy_forces_fd(config, state, z, pos, q=charge, eps=1.0e-5)
    assert actual == pytest.approx(expected, abs=energy_limit)
    np.testing.assert_allclose(forces, expected_forces, rtol=0.0, atol=force_limit)


def test_mlx_synthetic_reaction_field_vs_gas_and_charged_batch():
    """Check gas vs 12 A RF and padded batch equivalence across Q=-1 and Q=+1."""

    charged = _load_json("charged_molecules.json")["molecules"]
    ac = charged["acetate"]
    ma = charged["methylammonium"]
    z_ac = np.asarray(ac["atomic_numbers"], dtype=np.int64)
    p_ac = np.asarray(ac["positions_angstrom"], dtype=np.float64)
    z_ma = np.asarray(ma["atomic_numbers"], dtype=np.int64)
    p_ma = np.asarray(ma["positions_angstrom"], dtype=np.float64)

    for name, z, pos, q in (
        ("acetate", z_ac, p_ac, -1.0),
        ("methylammonium", z_ma, p_ma, 1.0),
    ):
        cfg_gas_d, sd_gas = make_synthetic_tensornet2_fixture(seed=19, coulomb_cutoff=None)
        cfg_gas, w_gas = _build_mlx_bundle(cfg_gas_d, sd_gas)
        e_gas_ref = tensornet2_numpy_forward(cfg_gas_d, sd_gas, z, pos, q=np.array([q]))
        e_gas_mlx, _, q_gas = _mlx_eval_single(
            w_gas, cfg_gas, z, pos, total_charge=q, coulomb_cutoff=None
        )
        np.testing.assert_allclose(e_gas_mlx, float(e_gas_ref[0]), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(q_gas.sum(axis=0), q, atol=2e-3)

        cfg_rf_d, sd_rf = make_synthetic_tensornet2_fixture(
            seed=19, coulomb_cutoff=12.0, coulomb_epsilon_solvent=78.3
        )
        cfg_rf, w_rf = _build_mlx_bundle(cfg_rf_d, sd_rf)
        e_rf_ref = tensornet2_numpy_forward(cfg_rf_d, sd_rf, z, pos, q=np.array([q]))
        e_rf_mlx, _, _ = _mlx_eval_single(w_rf, cfg_rf, z, pos, total_charge=q, coulomb_cutoff=12.0)
        np.testing.assert_allclose(e_rf_mlx, float(e_rf_ref[0]), rtol=1e-4, atol=1e-4)
        assert abs(e_gas_mlx - e_rf_mlx) > 1e-4, f"{name} gas and RF should differ"

    # Dense masked batch combining 7-atom acetate (Q=-1) and 8-atom methylammonium (Q=+1).
    cfg_d, sd = make_synthetic_tensornet2_fixture(seed=23, coulomb_cutoff=None)
    cfg, weights = _build_mlx_bundle(cfg_d, sd)
    e_ac, f_ac, _ = _mlx_eval_single(weights, cfg, z_ac, p_ac, total_charge=-1.0)
    e_ma, f_ma, _ = _mlx_eval_single(weights, cfg, z_ma, p_ma, total_charge=1.0)

    z_b = np.zeros((2, 8), dtype=np.int32)
    p_b = np.zeros((2, 8, 3), dtype=np.float32)
    m_b = np.zeros((2, 8), dtype=bool)
    z_b[0, :7] = z_ac
    p_b[0, :7] = p_ac
    m_b[0, :7] = True
    z_b[1, :8] = z_ma
    p_b[1, :8] = p_ma
    m_b[1, :8] = True
    q_b = np.array([-1.0, 1.0], dtype=np.float32)

    out_b, f_b = tensornet2_energy_forces(
        weights, cfg, z_b, p_b, total_charge=q_b, atom_mask=m_b, coulomb_cutoff=None
    )
    mx.eval(out_b.energy_interaction, out_b.charges, f_b)
    np.testing.assert_allclose(
        out_b.total_energy_f64(), np.array([e_ac, e_ma]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(np.asarray(f_b)[0, :7], f_ac, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_b)[1, :8], f_ma, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(f_b)[0, 7], 0.0, atol=1e-7)
    q_b_np = np.asarray(out_b.charges)
    np.testing.assert_allclose(q_b_np[0, :7].sum(axis=0), -1.0, atol=2e-3)
    np.testing.assert_allclose(q_b_np[1, :8].sum(axis=0), 1.0, atol=2e-3)


@pytest.mark.data
def test_aceff2_real_weights_toluene_frozen_and_cross_molecule_checks():
    """Verify converted AceFF-2.0 MLX weights against frozen OpenMM-ML 1.9 and NumPy oracle."""

    model_dir = _aceff2_model_dir()
    if not model_dir.exists():
        pytest.skip(f"Converted AceFF-2.0 weights not found at {model_dir}")

    pkg = load_mlip_safetensors_package(model_dir)
    cfg = TensorNet2Config.from_mapping(pkg.config)
    weights = TensorNet2Weights.from_state_dict(pkg.weights, cfg)
    state_dict_np = {k: np.asarray(v, dtype=np.float64) for k, v in pkg.weights.items()}

    toluene = _load_json("toluene.json")
    ref = toluene["frozen_references"]["aceff-2.0"]
    z_tol = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    p_tol = np.asarray(toluene["positions_angstrom"], dtype=np.float64)

    # 1. Frozen OpenMM-ML 1.9 toluene 12 A reaction-field check (openmm.unit conversion).
    e_rf_kj, f_rf_kj_nm_raw, _ = _mlx_eval_single(
        weights,
        cfg,
        z_tol,
        p_tol,
        total_charge=0.0,
        coulomb_cutoff=12.0,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )
    f0_rf_kj_nm = 10.0 * f_rf_kj_nm_raw[0]  # 1/A -> 1/nm
    np.testing.assert_allclose(e_rf_kj, ref["energy_kj_mol"], rtol=ref["tolerance_rtol"])
    np.testing.assert_allclose(
        f0_rf_kj_nm, ref["force_atom0_kj_mol_nm"], rtol=ref["tolerance_rtol"]
    )

    # Keep gas-phase direct Coulomb distinct from 12 A reaction-field.
    e_gas_kj, _, _ = _mlx_eval_single(
        weights,
        cfg,
        z_tol,
        p_tol,
        total_charge=0.0,
        coulomb_cutoff=None,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )
    assert abs(e_gas_kj - e_rf_kj) > 1.0

    # Keep live OpenMM-ML adapter factor (96.4916) distinct from openmm.unit fixture factor.
    e_adapter_kj, _, _ = _mlx_eval_single(
        weights,
        cfg,
        z_tol,
        p_tol,
        total_charge=0.0,
        coulomb_cutoff=12.0,
        remove_ref_energy=True,
        energy_scale=OPENMM_ML_ADAPTER_EV_TO_KJ_MOL,
    )
    assert abs(e_adapter_kj - e_rf_kj) > 1e-2

    # 2. Pure-NumPy float64 oracle cross-check on ALL 15 toluene forces and energy (12 A RF).
    e_ora, f_ora = tensornet2_numpy_forces_fd(
        pkg.config,
        state_dict_np,
        z_tol,
        p_tol,
        eps=1e-6,
        coulomb_cutoff=12.0,
        coulomb_epsilon_solvent=78.3,
        remove_ref_energy=True,
    )
    e_rf_ev = e_rf_kj / EV_TO_KJ_MOL_CODATA
    f_rf_ev_a = f_rf_kj_nm_raw / EV_TO_KJ_MOL_CODATA
    np.testing.assert_allclose(e_rf_ev, float(e_ora[0]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(f_rf_ev_a, f_ora, rtol=1e-3, atol=2e-3)

    # 3. Real-weight single parameter gradient check against central FD (output weight [0, 0]).
    weight_key = "output_model.output_network.layers.4.weight"
    base_w = np.asarray(weights.output_network[-1].weight, dtype=np.float32)
    z_mx = mx.array(z_tol.astype(np.int32))
    p_mx = mx.array(p_tol.astype(np.float32))

    def _weight_loss(w_val: mx.array) -> mx.array:
        last = replace(weights.output_network[-1], weight=w_val)
        w_tmp = replace(weights, output_network=(*weights.output_network[:-1], last))
        out = tensornet2_energy(w_tmp, cfg, z_mx, p_mx, coulomb_cutoff=12.0, remove_ref_energy=True)
        return out.energy_interaction

    g_w = mx.grad(_weight_loss)(mx.array(base_w, dtype=mx.float32))
    mx.eval(g_w)
    eps = 1e-3
    sd_p = dict(state_dict_np)
    w_p = state_dict_np[weight_key].copy()
    w_p[0, 0] += eps
    sd_p[weight_key] = w_p
    sd_m = dict(state_dict_np)
    w_m = state_dict_np[weight_key].copy()
    w_m[0, 0] -= eps
    sd_m[weight_key] = w_m
    e_p = float(
        tensornet2_numpy_forward(
            pkg.config, sd_p, z_tol, p_tol, coulomb_cutoff=12.0, remove_ref_energy=True
        )[0]
    )
    e_m = float(
        tensornet2_numpy_forward(
            pkg.config, sd_m, z_tol, p_tol, coulomb_cutoff=12.0, remove_ref_energy=True
        )[0]
    )
    np.testing.assert_allclose(
        float(np.asarray(g_w)[0, 0]), (e_p - e_m) / (2.0 * eps), rtol=1e-3, atol=1e-3
    )

    # 4. Alanine dipeptide (22 atoms, fresh import with CA -> C), ejm_31 (32 atoms), charged mols.
    ala = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
    assert ala.symbols[list(ala.atom_names).index("CA")] == "C"
    z_ala = np.array([SYMBOL_TO_Z[s] for s in ala.symbols], dtype=np.int64)
    p_ala = np.asarray(ala.positions, dtype=np.float64)
    e_ala, f_ala, q_ala = _mlx_eval_single(weights, cfg, z_ala, p_ala, coulomb_cutoff=None)
    assert np.isfinite(e_ala) and np.all(np.isfinite(f_ala))
    assert np.linalg.norm(f_ala.sum(axis=0)) < 1e-2
    np.testing.assert_allclose(q_ala.sum(axis=0), 0.0, atol=5e-4)

    ejm = _load_json("ejm_31.json")
    z_ejm = np.asarray(ejm["atomic_numbers"], dtype=np.int64)
    p_ejm = np.asarray(ejm["positions_angstrom"], dtype=np.float64)
    e_ejm, f_ejm, q_ejm = _mlx_eval_single(weights, cfg, z_ejm, p_ejm, coulomb_cutoff=None)
    assert np.isfinite(e_ejm) and np.all(np.isfinite(f_ejm))
    assert np.linalg.norm(f_ejm.sum(axis=0)) < 1e-2
    np.testing.assert_allclose(q_ejm.sum(axis=0), 0.0, atol=5e-4)

    charged = _load_json("charged_molecules.json")["molecules"]
    for name in ("acetate", "methylammonium"):
        mol = charged[name]
        z_c = np.asarray(mol["atomic_numbers"], dtype=np.int64)
        p_c = np.asarray(mol["positions_angstrom"], dtype=np.float64)
        q_c = float(mol["charge"])
        e_c, f_c, ch_c = _mlx_eval_single(
            weights, cfg, z_c, p_c, total_charge=q_c, coulomb_cutoff=None
        )
        assert np.isfinite(e_c) and np.all(np.isfinite(f_c))
        assert np.linalg.norm(f_c.sum(axis=0)) < 1e-2
        np.testing.assert_allclose(ch_c.sum(axis=0), q_c, atol=5e-4)


@pytest.mark.gpu
def test_metal_linear_preserves_fp32_inputs_and_gradients():
    """Detect TF32 rounding on the forward, position and weight gradient paths."""

    with mx.stream(mx.gpu):
        x = mx.full((2, 32, 128), 1.0 + 2.0**-12)
        w = mx.full((128, 128), 1.0 + 2.0**-12)
        ones = mx.ones_like(w)
        y = _linear(x, ones)
        dx, dw = mx.grad(lambda a, b: mx.sum(_linear(a, b)), argnums=(0, 1))(x, w)
        np.testing.assert_array_equal(np.asarray(y), 128.03125)
        np.testing.assert_array_equal(np.asarray(dx), 128.03125)
        np.testing.assert_array_equal(np.asarray(dw), 64.015625)


@pytest.mark.gpu
@pytest.mark.data
def test_aceff2_real_weights_metal_matches_cpu_strict_fp32(monkeypatch):
    """Compare real Metal with CPU under both default and strict MLX startup flags."""

    model_dir = _aceff2_model_dir()
    if not model_dir.exists():
        pytest.skip(f"Converted AceFF-2.0 weights not found at {model_dir}")

    # conftest pins NumPy conversions to CPU. Unpin inside this test only.
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    with mx.stream(mx.cpu):
        _compare_metal_with_cpu(model_dir)


def _compare_metal_with_cpu(model_dir):
    pkg = load_mlip_safetensors_package(model_dir)
    cfg = TensorNet2Config.from_mapping(pkg.config)
    weights = TensorNet2Weights.from_state_dict(pkg.weights, cfg)

    toluene = _load_json("toluene.json")
    z_tol = np.asarray(toluene["atomic_numbers"], dtype=np.int64)
    p_tol = np.asarray(toluene["positions_angstrom"], dtype=np.float64)
    ref = toluene["frozen_references"]["aceff-2.0"]

    mx.set_default_device(mx.cpu)
    e_cpu, f_cpu, q_cpu = _mlx_eval_single(
        weights,
        cfg,
        z_tol,
        p_tol,
        coulomb_cutoff=12.0,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )
    mx.set_default_device(mx.gpu)
    e_gpu, f_gpu, q_gpu = _mlx_eval_single(
        weights,
        cfg,
        z_tol,
        p_tol,
        coulomb_cutoff=12.0,
        remove_ref_energy=True,
        energy_scale=EV_TO_KJ_MOL_CODATA,
    )
    assert mx.default_device() == mx.gpu
    np.testing.assert_allclose(e_gpu, e_cpu, rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(f_gpu, f_cpu, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(q_gpu, q_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(e_gpu, ref["energy_kj_mol"], rtol=ref["tolerance_rtol"])
    np.testing.assert_allclose(
        10.0 * f_gpu[0], ref["force_atom0_kj_mol_nm"], rtol=ref["tolerance_rtol"]
    )

    # Check ejm_31 (32 atoms), alanine (22 atoms), charged molecules, and batch=32 Metal vs CPU.
    ala = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
    ejm = _load_json("ejm_31.json")
    charged = _load_json("charged_molecules.json")["molecules"]
    cases = [
        (
            "alanine",
            np.array([SYMBOL_TO_Z[s] for s in ala.symbols], dtype=np.int64),
            np.asarray(ala.positions, dtype=np.float64),
            0.0,
        ),
        (
            "ejm_31",
            np.asarray(ejm["atomic_numbers"], dtype=np.int64),
            np.asarray(ejm["positions_angstrom"], dtype=np.float64),
            0.0,
        ),
        (
            "acetate",
            np.asarray(charged["acetate"]["atomic_numbers"], dtype=np.int64),
            np.asarray(charged["acetate"]["positions_angstrom"], dtype=np.float64),
            -1.0,
        ),
        (
            "methylammonium",
            np.asarray(charged["methylammonium"]["atomic_numbers"], dtype=np.int64),
            np.asarray(charged["methylammonium"]["positions_angstrom"], dtype=np.float64),
            1.0,
        ),
    ]
    for _name, z_c, p_c, q_c in cases:
        mx.set_default_device(mx.cpu)
        ec, fc, qc = _mlx_eval_single(weights, cfg, z_c, p_c, total_charge=q_c, coulomb_cutoff=None)
        mx.set_default_device(mx.gpu)
        eg, fg, qg = _mlx_eval_single(weights, cfg, z_c, p_c, total_charge=q_c, coulomb_cutoff=None)
        assert mx.default_device() == mx.gpu
        np.testing.assert_allclose(eg, ec, rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(fg, fc, rtol=1e-3, atol=1e-2)
        np.testing.assert_allclose(qg, qc, rtol=1e-4, atol=1e-4)

    rng = np.random.default_rng(7)
    z_b32 = np.broadcast_to(z_tol[None, :].astype(np.int32), (32, len(z_tol))).copy()
    p_base = p_tol.astype(np.float32)
    p_b32 = np.stack(
        [
            p_base + (rng.normal(0.0, 0.02, size=p_base.shape).astype(np.float32) if i else 0.0)
            for i in range(32)
        ],
        axis=0,
    )
    mx.set_default_device(mx.cpu)
    oc, fc32 = tensornet2_energy_forces(weights, cfg, z_b32, p_b32, coulomb_cutoff=None)
    mx.eval(oc.energy_interaction, fc32)
    ec32 = np.asarray(oc.total_energy_f64()).copy()
    fc32_np = np.asarray(fc32).copy()
    mx.set_default_device(mx.gpu)
    og, fg32 = tensornet2_energy_forces(weights, cfg, z_b32, p_b32, coulomb_cutoff=None)
    assert mx.default_device() == mx.gpu
    mx.eval(og.energy_interaction, fg32)
    np.testing.assert_allclose(og.total_energy_f64(), ec32, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(fg32), fc32_np, rtol=1e-3, atol=1e-2)


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize("name", ["toluene", "alanine", "ejm_31", "acetate", "methylammonium"])
@pytest.mark.parametrize("cutoff", [None, 12.0], ids=["gas", "reaction-field"])
def test_real_weight_all_atom_derivatives(name, cutoff, request, monkeypatch):
    """Check every force component and charge channel against the independent FP64 graph."""

    model_dir = _aceff2_model_dir()
    if not model_dir.exists():
        pytest.skip(f"Converted AceFF-2.0 weights not found at {model_dir}")
    pkg = load_mlip_safetensors_package(model_dir)
    cfg = TensorNet2Config.from_mapping(pkg.config)
    weights = TensorNet2Weights.from_state_dict(pkg.weights, cfg)
    sd = {k: np.asarray(v, dtype=np.float64) for k, v in pkg.weights.items()}
    if name == "alanine":
        ala = import_amber_prmtop(prmtop_path=ALANINE_PRMTOP, coords_path=ALANINE_INPCRD)
        z = np.array([SYMBOL_TO_Z[s] for s in ala.symbols], dtype=np.int32)
        pos = np.asarray(ala.positions, dtype=np.float64)
        charge = 0.0
    else:
        mol = (
            _load_json("charged_molecules.json")["molecules"][name]
            if name in ("acetate", "methylammonium")
            else _load_json(f"{name}.json")
        )
        z = np.asarray(mol["atomic_numbers"], dtype=np.int32)
        pos = np.asarray(mol["positions_angstrom"], dtype=np.float64)
        charge = float(mol["charge"])

    kwargs = dict(q=np.array([charge]), coulomb_cutoff=cutoff, remove_ref_energy=True)
    energies, forces = tensornet2_numpy_forces_fd(pkg.config, sd, z, pos, eps=1e-6, **kwargs)
    _, details = tensornet2_numpy_forward(pkg.config, sd, z, pos, return_details=True, **kwargs)
    # Reuse each expensive central difference for both backends.
    monkeypatch.delenv("MLX_ATOMISTIC_DEVICE", raising=False)
    for device in (mx.cpu, mx.gpu) if request.config.getoption("--run-gpu") else (mx.cpu,):
        with mx.stream(device):
            e, f, q = _mlx_eval_single(
                weights,
                cfg,
                z,
                pos,
                total_charge=charge,
                coulomb_cutoff=cutoff,
                remove_ref_energy=True,
            )
            assert mx.default_device() == device
        np.testing.assert_allclose(e, energies[0], rtol=0, atol=5e-5)
        np.testing.assert_allclose(f, forces, rtol=0, atol=5e-4)
        np.testing.assert_allclose(q, details["charges"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(q.sum(axis=0), charge, rtol=0, atol=1e-4)
        assert np.linalg.norm(f.sum(axis=0)) <= 5e-4
