"""Unit tests for Grimme DFT-D3(BJ) dispersion energy, gradients, and ForceTerm."""

from __future__ import annotations

import gzip
import math
import warnings
from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic._session.carry import force_terms_identity
from mlx_atomistic.core import Cell
from mlx_atomistic.force_evaluation import _energy_forces_from_terms
from mlx_atomistic.qc import dispersion
from mlx_atomistic.qc.dispersion import (
    D3BJParams,
    D3DispersionResult,
    D3ForceTerm,
    compute_d3bj_dispersion,
    resolve_d3bj_params,
)
from mlx_atomistic.qc.molecule import BOHR_TO_ANGSTROM, MolecularSystem


def _asymmetric_bio_cluster() -> MolecularSystem:
    """Build an asymmetric 10-atom cluster spanning C, H, N, O, S, P, Na, Cl, Mg, Zn.

    Interatomic distances sit in the covalent and short-contact regime so that
    coordination numbers lie strictly inside the active sigmoid transition zone
    and exercise the full analytical coordination-number chain rule.
    """

    symbols = ["C", "H", "N", "O", "S", "P", "Na", "Cl", "Mg", "Zn"]
    coords_bohr = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.98, 0.42, -0.35],
            [-2.45, 0.85, 0.40],
            [0.65, -2.30, 0.72],
            [-1.35, -2.95, -1.85],
            [2.95, -1.75, -1.45],
            [-4.85, -0.60, 2.15],
            [4.60, 1.90, 1.65],
            [-1.10, 3.65, -1.90],
            [1.85, 3.25, 2.20],
        ],
        dtype=np.float64,
    )
    # Total sum(Z) is 123, so charge=+1 gives 122 closed-shell electrons.
    return MolecularSystem.from_positions(symbols, coords_bohr, charge=1, spin=0, unit="bohr")


def _central_fd_gradient(
    system: MolecularSystem,
    *,
    functional: str | D3BJParams,
    step: float = 1e-5,
) -> np.ndarray:
    n_atoms = system.n_atoms
    base = system.positions_bohr.copy()
    fd_grad = np.zeros((n_atoms, 3), dtype=np.float64)
    for atom in range(n_atoms):
        for axis in range(3):
            p_plus = base.copy()
            p_minus = base.copy()
            p_plus[atom, axis] += step
            p_minus[atom, axis] -= step
            sys_p = MolecularSystem(
                system.symbols,
                system.atomic_numbers,
                p_plus,
                charge=system.charge,
                spin=system.spin,
            )
            sys_m = MolecularSystem(
                system.symbols,
                system.atomic_numbers,
                p_minus,
                charge=system.charge,
                spin=system.spin,
            )
            e_p = compute_d3bj_dispersion(sys_p, functional, compute_gradient=False).energy
            e_m = compute_d3bj_dispersion(sys_m, functional, compute_gradient=False).energy
            fd_grad[atom, axis] = (e_p - e_m) / (2.0 * step)
    return fd_grad


@pytest.mark.parametrize("functional", ["pbe", "blyp", "pbe0", "b3lyp", "cam-b3lyp"])
def test_d3bj_analytical_gradient_matches_central_fd_all_functionals(functional: str) -> None:
    system = _asymmetric_bio_cluster()
    res = compute_d3bj_dispersion(system, functional, compute_gradient=True)
    res_no_grad = compute_d3bj_dispersion(system, functional, compute_gradient=False)

    assert res.gradient is not None
    assert res.forces is not None
    assert res_no_grad.gradient is None
    assert res_no_grad.forces is None
    assert res.energy == pytest.approx(res.e6 + res.e8, abs=1e-15, rel=0.0)
    assert res.energy < 0.0
    assert res.e6 < 0.0
    assert res.e8 < 0.0
    assert res_no_grad.energy == res.energy
    np.testing.assert_array_equal(res_no_grad.coordination_numbers, res.coordination_numbers)
    np.testing.assert_array_equal(res.forces, -res.gradient)

    # Confirm fractional coordination numbers are strictly active across the cluster.
    assert float(np.max(res.coordination_numbers)) > 0.5
    assert float(np.min(res.coordination_numbers)) > 0.0

    fd_grad = _central_fd_gradient(system, functional=functional, step=1e-5)
    max_err = float(np.max(np.abs(res.gradient - fd_grad)))
    assert max_err < 1e-9


def test_d3bj_custom_params_and_fd_gradient() -> None:
    system = _asymmetric_bio_cluster()
    custom = D3BJParams(s6=0.95, a1=0.45, s8=1.35, a2=4.10, functional="custom-test")
    res = compute_d3bj_dispersion(system, params=custom, compute_gradient=True)
    assert res.params == custom
    assert res.gradient is not None
    fd_grad = _central_fd_gradient(system, functional=custom, step=1e-5)
    assert float(np.max(np.abs(res.gradient - fd_grad))) < 1e-9


def test_d3bj_translational_and_rotational_invariance() -> None:
    system = _asymmetric_bio_cluster()
    res = compute_d3bj_dispersion(system, "b3lyp", compute_gradient=True)
    assert res.forces is not None

    net_force = np.sum(res.forces, axis=0)
    net_torque = np.sum(np.cross(system.positions_bohr, res.forces), axis=0)
    assert float(np.linalg.norm(net_force)) < 1e-13
    assert float(np.linalg.norm(net_torque)) < 1e-13

    # Apply a rigid 3D rotation and translation and check exact covariance.
    rot = np.array(
        [
            [0.36, -0.80, 0.48],
            [0.48, 0.60, 0.64],
            [-0.80, 0.00, 0.60],
        ],
        dtype=np.float64,
    )
    shift = np.array([12.5, -7.25, 3.8], dtype=np.float64)
    transformed_pos = system.positions_bohr @ rot.T + shift[None, :]
    transformed = MolecularSystem(
        system.symbols,
        system.atomic_numbers,
        transformed_pos,
        charge=system.charge,
        spin=system.spin,
    )
    res_rot = compute_d3bj_dispersion(transformed, "b3lyp", compute_gradient=True)
    assert res_rot.forces is not None
    assert abs(res_rot.energy - res.energy) < 1e-14
    np.testing.assert_allclose(
        res_rot.coordination_numbers, res.coordination_numbers, atol=1e-14, rtol=0.0
    )
    np.testing.assert_allclose(res_rot.forces, res.forces @ rot.T, atol=1e-14, rtol=1e-13)


def test_d3bj_large_r_asymptotics_and_small_r_bounded_bj_limit() -> None:
    params = resolve_d3bj_params("pbe")

    # Ar has one reference environment. The tabulated Ar–Ar C6 is in Ha * bohr^6.
    c6_ar = 64.6462
    r_far_1 = 80.0
    r_far_2 = 120.0
    ar_1 = MolecularSystem.from_positions(["Ar", "Ar"], [[0.0, 0.0, 0.0], [r_far_1, 0.0, 0.0]])
    ar_2 = MolecularSystem.from_positions(["Ar", "Ar"], [[0.0, 0.0, 0.0], [r_far_2, 0.0, 0.0]])
    e_1 = compute_d3bj_dispersion(ar_1, params, compute_gradient=False).energy
    e_2 = compute_d3bj_dispersion(ar_2, params, compute_gradient=False).energy

    asymp_2 = -params.s6 * c6_ar / (r_far_2**6)
    assert abs(e_2 - asymp_2) / abs(asymp_2) < 5e-3
    assert abs((e_2 / e_1) - (r_far_1 / r_far_2) ** 6) < 5e-3

    # Verify finite, smooth, bounded BJ limit as R -> 0+ without overflow or NaN.
    r_tiny_1 = 1e-2
    r_tiny_2 = 1e-4
    ar_tiny_1 = MolecularSystem.from_positions(
        ["Ar", "Ar"], [[0.0, 0.0, 0.0], [r_tiny_1, 0.0, 0.0]]
    )
    ar_tiny_2 = MolecularSystem.from_positions(
        ["Ar", "Ar"], [[0.0, 0.0, 0.0], [r_tiny_2, 0.0, 0.0]]
    )
    res_t1 = compute_d3bj_dispersion(ar_tiny_1, params, compute_gradient=True)
    res_t2 = compute_d3bj_dispersion(ar_tiny_2, params, compute_gradient=True)
    assert res_t2.gradient is not None
    assert math.isfinite(res_t2.energy)
    assert np.all(np.isfinite(res_t2.gradient))

    # Analytical R -> 0+ limit for Ar2: sqrt_q(Ar) = 3.44677275, gamma = 3 * sqrt_q^2.
    gamma_ar = 3.0 * (3.44677275**2)
    r_bj = params.a1 * math.sqrt(gamma_ar) + params.a2
    e_zero_limit = -(params.s6 * c6_ar / (r_bj**6) + params.s8 * (gamma_ar * c6_ar) / (r_bj**8))
    assert abs(res_t2.energy - e_zero_limit) < 1e-12
    assert abs(res_t1.energy - e_zero_limit) < 1e-8
    assert float(np.max(np.abs(res_t2.gradient))) < 1e-12


def test_d3bj_coefficients_and_checkpoint_identity() -> None:
    # He and Ar have only one reference environment. Their tabulated C6 is
    # 9.9130, whereas the legacy combination rule gives 9.5202318403.
    pair = MolecularSystem.from_positions(["He", "Ar"], [[0, 0, 0], [5, 0, 0]], unit="bohr")
    result = compute_d3bj_dispersion(pair)
    legacy = compute_d3bj_dispersion(pair, c6_model="legacy")
    assert result.c6_model == "tabulated" and legacy.c6_model == "legacy"
    assert result.energy == pytest.approx(-0.0003068269157296833, rel=0, abs=1e-16)
    assert legacy.energy == pytest.approx(-0.0002946699659634954, rel=0, abs=1e-16)

    current = D3ForceTerm(pair.symbols)
    old = D3ForceTerm(pair.symbols, c6_model="legacy")
    assert current.c6_table_sha256 == result.c6_table_sha256
    assert old.c6_table_sha256 is legacy.c6_table_sha256 is None
    assert force_terms_identity([current]) != force_terms_identity([old])
    # The checkpoint digest of this specific force term at 7b55346.
    assert force_terms_identity([old])[0]["sha256"] == (
        "8aae38c3fb9655a6a09c83c26b5a9aae6dab03bbd54c64bf31cae934308cae5b"
    )
    term = D3ForceTerm(pair.symbols, c6_model="legacy", unit="bohr", energy_unit="hartree")
    pos = mx.array(pair.positions_bohr, dtype=mx.float64)
    energy, forces = term.energy_forces(pos)
    assert term.potential_energy(pos).item() == energy.item() == legacy.energy
    np.testing.assert_array_equal(np.asarray(forces), legacy.forces)
    with pytest.raises(ValueError, match="c6_model"):
        compute_d3bj_dispersion(pair, c6_model="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="c6_model"):
        D3ForceTerm(pair.symbols, c6_model="unknown")  # type: ignore[arg-type]


def test_d3bj_environment_dependent_radial_force() -> None:
    # Rigid water and HF at O–F = 4.1 bohr. A separate scalar interpolation of
    # the tabulated D3 pairs with B3LYP damping gives the interaction energy
    # and its central derivative (h = 1e-4 bohr). The old force has opposite sign.
    symbols = ("O", "H", "H", "F", "H")
    pos = [[0, 0, 0], [-1.107, 1.430, 0], [-1.107, -1.430, 0], [4.1, 0, 0], [2.367, 0, 0]]
    pair, water, hf = (
        MolecularSystem.from_positions(symbols[s], pos[s], unit="bohr")
        for s in (slice(None), slice(3), slice(3, None))
    )
    ab = compute_d3bj_dispersion(pair)
    separate = sum(compute_d3bj_dispersion(m, compute_gradient=False).energy for m in (water, hf))
    assert ab.energy - separate == pytest.approx(-0.00100676440353, rel=0, abs=1e-11)
    assert ab.forces is not None
    assert ab.forces[3:, 0].sum() == pytest.approx(-0.0001478932761, rel=0, abs=1e-10)


def test_d3bj_reference_loaded_once_and_never_silently_replaced(monkeypatch) -> None:
    pair = MolecularSystem.from_positions(["He", "Ne"], [[0, 0, 0], [5, 0, 0]], unit="bohr")
    resource = dispersion.files("mlx_atomistic.qc").joinpath("data", "d3_reference.json.gz")
    data = Mock()
    data.joinpath.return_value.read_bytes.return_value = resource.read_bytes()
    monkeypatch.setattr(dispersion, "files", lambda _: data)
    dispersion._reference_tables.cache_clear()
    try:
        result = compute_d3bj_dispersion(pair)
        assert compute_d3bj_dispersion(pair, compute_gradient=False).energy == result.energy
        data.joinpath.return_value.read_bytes.assert_called_once_with()
        grid, mask, pairs = dispersion._reference_tables(result.c6_table_sha256)
        assert mask.sum() == 106 and np.all(mask[1:].any(axis=1))
        assert all(not a.flags.writeable for a in (grid, mask, pairs))
        z, idx = np.nonzero(mask)
        c6 = pairs[z[:, None], z, idx[:, None], idx]
        np.testing.assert_array_equal(c6, c6.T)
        assert np.all(c6 > 0)
        dispersion._reference_tables.cache_clear()
        data.joinpath.return_value.read_bytes.return_value = gzip.compress(b"{}")
        with pytest.raises(ValueError, match="checksum"):
            compute_d3bj_dispersion(pair)
    finally:
        dispersion._reference_tables.cache_clear()


def test_d3bj_multi_tile_invariance_and_single_atom() -> None:
    # Single-atom edge case.
    he = MolecularSystem.from_positions(["He"], [[1.0, -2.0, 3.0]])
    res_he = compute_d3bj_dispersion(he, "b3lyp", compute_gradient=True)
    assert res_he.energy == 0.0
    assert res_he.e6 == 0.0
    assert res_he.e8 == 0.0
    np.testing.assert_array_equal(res_he.coordination_numbers, np.array([0.0]))
    assert res_he.forces is not None
    np.testing.assert_array_equal(res_he.forces, np.zeros((1, 3)))

    # Exercise multi-tile path (N = 272 > _D3_TILE_SIZE = 256).
    rng = np.random.default_rng(42)
    grid = np.array(
        [
            [3.2 * ix, 3.2 * iy, 3.2 * iz]
            for ix in range(8)
            for iy in range(6)
            for iz in range(6)
        ],
        dtype=np.float64,
    )[:272]
    coords = grid + rng.uniform(-0.35, 0.35, size=grid.shape)
    palette = ["C", "H", "N", "O"]
    symbols = [palette[i % len(palette)] for i in range(272)]
    big_sys = MolecularSystem.from_positions(symbols, coords, charge=0, spin=0, unit="bohr")
    res_big = compute_d3bj_dispersion(big_sys, "pbe0", compute_gradient=True)
    assert res_big.forces is not None
    assert float(np.linalg.norm(np.sum(res_big.forces, axis=0))) < 1e-13
    assert float(np.linalg.norm(np.sum(np.cross(coords, res_big.forces), axis=0))) < 1e-13

    # Spot-check FD derivative on an atom crossing tile boundary (index 260).
    step = 1e-5
    atom_idx = 260
    axis = 1
    c_p = coords.copy()
    c_m = coords.copy()
    c_p[atom_idx, axis] += step
    c_m[atom_idx, axis] -= step
    e_p = compute_d3bj_dispersion(
        MolecularSystem.from_positions(symbols, c_p, unit="bohr"),
        "pbe0",
        compute_gradient=False,
    ).energy
    e_m = compute_d3bj_dispersion(
        MolecularSystem.from_positions(symbols, c_m, unit="bohr"),
        "pbe0",
        compute_gradient=False,
    ).energy
    assert res_big.gradient is not None
    assert abs(res_big.gradient[atom_idx, axis] - (e_p - e_m) / (2.0 * step)) < 1e-9


def test_d3_force_term_unit_conversions_and_composition() -> None:
    system = _asymmetric_bio_cluster()
    ref = compute_d3bj_dispersion(system, "b3lyp", compute_gradient=True)
    assert ref.forces is not None

    pos_bohr_mx = mx.array(system.positions_bohr, dtype=mx.float64)
    pos_ang_mx = mx.array(system.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float64)

    term_au = D3ForceTerm(
        system.symbols,
        functional="b3lyp",
        unit="bohr",
        energy_unit="hartree",
    )
    e_au, f_au = term_au.energy_forces(pos_bohr_mx)
    assert abs(float(e_au.item()) - ref.energy) < 1e-15
    np.testing.assert_allclose(np.asarray(f_au, dtype=np.float64), ref.forces, atol=1e-15)
    assert abs(float(term_au.potential_energy(pos_bohr_mx).item()) - ref.energy) < 1e-15

    term_md = D3ForceTerm(
        system.symbols,
        functional="b3lyp",
        unit="angstrom",
        energy_unit="kJ/mol",
    )
    e_md, f_md = term_md.energy_forces(pos_ang_mx)
    ha_to_kj = 27.211386245988 * 96.48533212331001
    assert abs(float(e_md.item()) - ref.energy * ha_to_kj) < 1e-11
    np.testing.assert_allclose(
        np.asarray(f_md, dtype=np.float64),
        ref.forces * (ha_to_kj / BOHR_TO_ANGSTROM),
        atol=1e-11,
        rtol=1e-12,
    )

    term_ev = D3ForceTerm(
        system.atomic_numbers,
        functional="b3lyp",
        unit="angstrom",
        energy_unit="eV",
    )
    e_ev, f_ev = term_ev.energy_forces(pos_ang_mx)
    ha_to_ev = 27.211386245988
    assert abs(float(e_ev.item()) - ref.energy * ha_to_ev) < 1e-12
    np.testing.assert_allclose(
        np.asarray(f_ev, dtype=np.float64),
        ref.forces * (ha_to_ev / BOHR_TO_ANGSTROM),
        atol=1e-12,
        rtol=1e-12,
    )

    # Verify composability through the standard ForceTerm evaluator (which uses
    # default float32 coordinates via as_mx_array).
    pos_ang_f32 = mx.array(system.positions_bohr * BOHR_TO_ANGSTROM, dtype=mx.float32)
    e_md_f32, f_md_f32 = term_md.energy_forces(pos_ang_f32)
    e_sum, f_sum = _energy_forces_from_terms(
        pos_ang_f32,
        (term_md, term_md),
        cell=None,
        pairs=None,
    )
    assert abs(float(e_sum.item()) - 2.0 * float(e_md_f32.item())) < 1e-11
    np.testing.assert_allclose(
        np.asarray(f_sum, dtype=np.float64),
        2.0 * np.asarray(f_md_f32, dtype=np.float64),
        atol=1e-11,
    )


def test_d3bj_immutability_and_validation_guards() -> None:
    system = _asymmetric_bio_cluster()
    res = compute_d3bj_dispersion(system, "pbe", compute_gradient=True)
    assert res.gradient is not None and res.forces is not None
    with pytest.raises(FrozenInstanceError):
        res.energy = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError, match="read-only"):
        res.coordination_numbers[0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        res.gradient[0, 0] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        res.forces[0, 0] = 0.0

    with pytest.raises(ValueError, match="unsupported D3\\(BJ\\) functional"):
        resolve_d3bj_params("nonexistent-xc")
    with pytest.raises(ValueError, match="strictly positive"):
        D3BJParams(s6=1.0, a1=0.0, s8=1.0, a2=0.0)
    with pytest.raises(ValueError, match="1..36"):
        heavy = MolecularSystem.from_positions(["Rb", "H"], [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        compute_d3bj_dispersion(heavy, "pbe")

    term = D3ForceTerm(["H", "H"], functional="pbe", unit="bohr", energy_unit="hartree")
    with pytest.raises(ValueError, match="cell must be None"):
        term.energy_forces(
            mx.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], dtype=mx.float64),
            cell=Cell(np.eye(3) * 10.0),
        )

    # Scalar type validation on D3DispersionResult rejects bool and complex values.
    params = resolve_d3bj_params("pbe")
    with pytest.raises(ValueError, match="finite real number"):
        D3DispersionResult(
            energy=True,  # type: ignore[arg-type]
            e6=0.0,
            e8=0.0,
            coordination_numbers=np.zeros((1,), dtype=np.float64),
            gradient=None,
            forces=None,
            params=params,
        )
    with pytest.raises(ValueError, match="real-valued"):
        D3DispersionResult(
            energy=0.0,
            e6=complex(1.0, 0.0),  # type: ignore[arg-type]
            e8=0.0,
            coordination_numbers=np.zeros((1,), dtype=np.float64),
            gradient=None,
            forces=None,
            params=params,
        )


def test_d3bj_extreme_separations_emit_no_warnings_or_nans() -> None:
    # Extreme separations (R = 1e40, 1e100, and 1e-120 Bohr) must produce finite
    # energies and gradients with zero RuntimeWarnings.
    far_40 = MolecularSystem.from_positions(
        ["C", "O"], [[0.0, 0.0, 0.0], [1e40, 0.0, 0.0]], unit="bohr"
    )
    far_100 = MolecularSystem.from_positions(
        ["C", "O"], [[0.0, 0.0, 0.0], [1e100, 0.0, 0.0]], unit="bohr"
    )
    near_dimer = MolecularSystem.from_positions(
        ["C", "O"], [[0.0, 0.0, 0.0], [1e-120, 0.0, 0.0]], unit="bohr"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res_40 = compute_d3bj_dispersion(far_40, "b3lyp", compute_gradient=True)
        res_100 = compute_d3bj_dispersion(far_100, "b3lyp", compute_gradient=True)
        res_near = compute_d3bj_dispersion(near_dimer, "b3lyp", compute_gradient=True)

    assert res_40.gradient is not None and res_40.forces is not None
    assert res_100.gradient is not None and res_100.forces is not None
    assert res_near.gradient is not None and res_near.forces is not None

    assert math.isfinite(res_40.energy) and abs(res_40.energy) < 1e-200
    assert np.all(np.isfinite(res_40.gradient))
    assert float(np.max(np.abs(res_40.gradient))) < 1e-250

    assert res_100.energy == 0.0
    assert float(np.max(np.abs(res_100.gradient))) == 0.0

    assert math.isfinite(res_near.energy) and res_near.energy < 0.0
    assert np.all(np.isfinite(res_near.gradient))
    assert float(np.max(np.abs(res_near.gradient))) == 0.0
