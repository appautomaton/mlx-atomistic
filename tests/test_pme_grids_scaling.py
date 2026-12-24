from __future__ import annotations

import json
from math import isclose

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.benchmarks import ewald_reference
from mlx_atomistic.core import Cell, as_mx_array
from mlx_atomistic.nonbonded import (
    EwaldReferenceConfig,
    ewald_reference_coulomb_energy_forces,
)
from mlx_atomistic.pme import (
    PMEConfig,
    PMEExecutionPlan,
    PMEReciprocalGrids,
    pme_coulomb_reciprocal_grids,
    pme_coulomb_reciprocal_space_energy_forces,
)


def _neutral_fixture(atom_count: int, cell_length: float, *, seed: int = 23):
    positions = as_mx_array(
        ewald_reference._constant_density_positions(atom_count, cell_length, seed=seed),
        dtype=mx.float32,
    )
    charges = as_mx_array(
        ewald_reference._neutral_charges(atom_count),
        dtype=mx.float32,
    )
    return positions, charges


@pytest.mark.parametrize("assignment_order", [2, 4, 5])
@pytest.mark.parametrize("mesh_shape", [(16, 16, 16), (12, 14, 16)])
def test_pme_reciprocal_grids_match_reciprocal_energy_before_self_subtraction(
    assignment_order,
    mesh_shape,
):
    cell = Cell(np.diag([10.0, 11.5, 13.0]).astype(np.float32))
    positions, charges = _neutral_fixture(16, 10.0, seed=31)
    config = PMEConfig(
        mesh_shape=mesh_shape,
        alpha=0.35,
        real_cutoff=4.5,
        assignment_order=assignment_order,
    )

    grids = pme_coulomb_reciprocal_grids(
        positions,
        charges,
        cell,
        config,
        coulomb_constant=1.75,
    )
    reciprocal_energy, _ = pme_coulomb_reciprocal_space_energy_forces(
        positions,
        charges,
        cell,
        coulomb_constant=1.75,
        config=config,
        include_self_correction=False,
    )
    mx.eval(
        grids.charge_grid,
        grids.structure_factor_k,
        grids.influence_k,
        grids.potential_grid,
        reciprocal_energy,
    )

    assert isinstance(grids, PMEReciprocalGrids)
    assert grids.charge_grid.shape == mesh_shape
    assert grids.structure_factor_k.shape == mesh_shape
    assert grids.influence_k.shape == mesh_shape
    assert grids.potential_grid.shape == mesh_shape
    assert np.isfinite(np.asarray(grids.charge_grid)).all()
    assert np.isfinite(np.asarray(grids.structure_factor_k)).all()
    assert np.isfinite(np.asarray(grids.influence_k)).all()
    assert np.isfinite(np.asarray(grids.potential_grid)).all()
    assert float(np.asarray(grids.influence_k)[0, 0, 0]) == 0.0
    assert abs(float(np.asarray(mx.sum(grids.charge_grid)))) < 1.0e-5

    grid_energy = float(np.asarray(0.5 * mx.sum(grids.charge_grid * grids.potential_grid)))
    expected_energy = float(np.asarray(reciprocal_energy))
    np.testing.assert_allclose(grid_energy, expected_energy, rtol=1.0e-5, atol=1.0e-6)


def test_pme_reciprocal_grids_reuses_execution_plan_and_validates_inputs():
    cell = Cell.cubic(12.0)
    positions, charges = _neutral_fixture(8, 12.0, seed=41)
    config = PMEConfig(mesh_shape=(16, 16, 16), alpha=0.35, real_cutoff=5.0)
    plan = PMEExecutionPlan(cell, config=config)

    grids_direct = pme_coulomb_reciprocal_grids(positions, charges, cell, config)
    grids_plan = pme_coulomb_reciprocal_grids(positions, charges, cell, config, plan=plan)
    mx.eval(grids_direct.potential_grid, grids_plan.potential_grid)

    assert plan.reuse_count == 1
    np.testing.assert_allclose(
        np.asarray(grids_plan.potential_grid),
        np.asarray(grids_direct.potential_grid),
        rtol=0.0,
        atol=1.0e-7,
    )

    with pytest.raises(ValueError, match="positions must have shape"):
        pme_coulomb_reciprocal_grids(positions[:, :2], charges, cell, config)
    with pytest.raises(ValueError, match="charges must have shape"):
        pme_coulomb_reciprocal_grids(positions, charges[:-1], cell, config)
    with pytest.raises(ValueError, match="neutral"):
        pme_coulomb_reciprocal_grids(positions, charges + 0.1, cell, config)
    triclinic = Cell(
        np.array(
            [[12.0, 0.0, 0.0], [1.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            dtype=np.float32,
        )
    )
    tri_grids = pme_coulomb_reciprocal_grids(positions, charges, triclinic, config)
    mx.eval(tri_grids.potential_grid)
    assert tri_grids.potential_grid.shape == config.mesh_shape
    assert np.all(np.isfinite(np.asarray(tri_grids.potential_grid)))
    with pytest.raises(TypeError, match="PMEConfig"):
        pme_coulomb_reciprocal_grids(positions, charges, cell, "not-a-config")  # type: ignore[arg-type]


@pytest.mark.parametrize("atom_count", [64, 128])
def test_scalable_ewald_matches_reference_ewald_energy_and_forces(atom_count):
    density = 0.04
    cell_length = float((atom_count / density) ** (1.0 / 3.0))
    cell = Cell.cubic(cell_length)
    positions, charges = _neutral_fixture(atom_count, cell_length, seed=19)
    config = EwaldReferenceConfig(
        alpha=0.35,
        real_cutoff=5.0,
        reciprocal_cutoff=4,
    )

    ref_energy, ref_forces, ref_components = ewald_reference_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )
    scal_energy, scal_forces, scal_components = (
        ewald_reference.scalable_ewald_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=config,
            k_chunk_size=37,
        )
    )
    mx.eval(
        ref_energy,
        ref_forces,
        scal_energy,
        scal_forces,
        *ref_components.values(),
        *scal_components.values(),
    )

    np.testing.assert_allclose(
        float(np.asarray(scal_energy)),
        float(np.asarray(ref_energy)),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(scal_forces, dtype=np.float64),
        np.asarray(ref_forces, dtype=np.float64),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    for key in ("coulomb_real", "coulomb_reciprocal", "coulomb_self"):
        np.testing.assert_allclose(
            float(np.asarray(scal_components[key])),
            float(np.asarray(ref_components[key])),
            rtol=1.0e-5,
            atol=1.0e-5,
        )


def test_chunked_ewald_reciprocal_is_invariant_to_chunk_size():
    cell = Cell.cubic(14.0)
    positions, charges = _neutral_fixture(32, 14.0, seed=53)
    e_small, f_small = ewald_reference.ewald_reciprocal_chunked_energy_forces(
        positions,
        charges,
        cell,
        alpha=0.35,
        reciprocal_cutoff=3,
        k_chunk_size=11,
    )
    e_large, f_large = ewald_reference.ewald_reciprocal_chunked_energy_forces(
        positions,
        charges,
        cell,
        alpha=0.35,
        reciprocal_cutoff=3,
        k_chunk_size=1024,
    )
    mx.eval(e_small, f_small, e_large, f_large)

    np.testing.assert_allclose(float(e_small), float(e_large), rtol=0.0, atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(f_small),
        np.asarray(f_large),
        rtol=0.0,
        atol=1.0e-6,
    )


def test_constant_density_scaling_laws_fixed_cutoff_and_optimal_split():
    rho = 0.05
    base_alpha = 0.35
    base_rcut = 5.0
    base_mesh = (16, 16, 16)

    fixed_64 = ewald_reference.resolve_constant_density_parameters(
        atom_count=64,
        atoms_per_angstrom3=rho,
        base_alpha=base_alpha,
        base_real_cutoff=base_rcut,
        base_pme_mesh_shape=base_mesh,
        ewald_scaling="fixed_cutoff",
        reference_atoms=64,
    )
    fixed_512 = ewald_reference.resolve_constant_density_parameters(
        atom_count=512,
        atoms_per_angstrom3=rho,
        base_alpha=base_alpha,
        base_real_cutoff=base_rcut,
        base_pme_mesh_shape=base_mesh,
        ewald_scaling="fixed_cutoff",
        reference_atoms=64,
    )
    opt_64 = ewald_reference.resolve_constant_density_parameters(
        atom_count=64,
        atoms_per_angstrom3=rho,
        base_alpha=base_alpha,
        base_real_cutoff=base_rcut,
        base_pme_mesh_shape=base_mesh,
        ewald_scaling="optimal_split",
        reference_atoms=64,
    )
    opt_512 = ewald_reference.resolve_constant_density_parameters(
        atom_count=512,
        atoms_per_angstrom3=rho,
        base_alpha=base_alpha,
        base_real_cutoff=base_rcut,
        base_pme_mesh_shape=base_mesh,
        ewald_scaling="optimal_split",
        reference_atoms=64,
    )

    assert isclose(fixed_64.cell_length, (64.0 / rho) ** (1.0 / 3.0), rel_tol=1.0e-12)
    assert isclose(fixed_512.cell_length / fixed_64.cell_length, 2.0, rel_tol=1.0e-12)
    assert fixed_64.alpha == base_alpha
    assert fixed_512.alpha == base_alpha
    assert fixed_64.real_cutoff == base_rcut
    assert fixed_512.real_cutoff == base_rcut
    assert fixed_512.reciprocal_cutoff > fixed_64.reciprocal_cutoff
    assert fixed_64.pme_mesh_shape == (16, 16, 16)
    assert fixed_512.pme_mesh_shape == (32, 32, 32)

    expected_scale = 8.0 ** (1.0 / 6.0)
    assert isclose(opt_512.alpha, base_alpha / expected_scale, rel_tol=1.0e-12)
    assert isclose(opt_512.real_cutoff, base_rcut * expected_scale, rel_tol=1.0e-12)
    assert isclose(
        opt_64.alpha * opt_64.real_cutoff,
        opt_512.alpha * opt_512.real_cutoff,
        rel_tol=1.0e-12,
    )
    assert opt_512.reciprocal_cutoff < fixed_512.reciprocal_cutoff
    assert opt_512.pme_alpha == base_alpha
    assert opt_512.pme_real_cutoff == base_rcut


@pytest.mark.parametrize("scaling", ["fixed_cutoff", "optimal_split"])
def test_constant_density_cli_smoke(scaling, capsys):
    ewald_reference.main(
        [
            "--atoms",
            "16,32",
            "--evaluations",
            "1",
            "--constant-density",
            "0.04",
            "--ewald-scaling",
            scaling,
            "--alpha",
            "0.45",
            "--real-cutoff",
            "3.2",
            "--pme-mesh",
            "16,16,16",
            "--json",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["case_count"] == 2
    assert payload["constant_density"] == pytest.approx(0.04)
    assert payload["ewald_scaling"] == scaling
    first, second = payload["cases"]
    assert first["finite"] and first["pme_finite"]
    assert second["finite"] and second["pme_finite"]
    assert second["cell_length"] == pytest.approx(
        first["cell_length"] * (2.0 ** (1.0 / 3.0)),
        rel=1.0e-6,
    )
    assert first["pme_energy_abs_error"] < 2.0e-2
    assert second["pme_energy_abs_error"] < 2.0e-2


@pytest.mark.parametrize("deconvolve_assignment", [True, False])
def test_pme_reciprocal_grids_deconvolve_option_and_parseval_identities(
    deconvolve_assignment,
):
    cell = Cell(np.diag([10.0, 11.5, 13.0]).astype(np.float32))
    positions, charges = _neutral_fixture(16, 10.0, seed=61)
    mesh_shape = (12, 14, 16)
    config = PMEConfig(
        mesh_shape=mesh_shape,
        alpha=0.35,
        real_cutoff=4.5,
        assignment_order=4,
        deconvolve_assignment=deconvolve_assignment,
    )

    grids = pme_coulomb_reciprocal_grids(
        positions,
        charges,
        cell,
        config,
        coulomb_constant=1.25,
    )
    reciprocal_energy, _ = pme_coulomb_reciprocal_space_energy_forces(
        positions,
        charges,
        cell,
        coulomb_constant=1.25,
        config=config,
        include_self_correction=False,
    )
    mx.eval(
        grids.charge_grid,
        grids.structure_factor_k,
        grids.influence_k,
        grids.potential_grid,
        reciprocal_energy,
    )

    charge_grid = np.asarray(grids.charge_grid, dtype=np.float64)
    sf_k = np.asarray(grids.structure_factor_k, dtype=np.complex128)
    influence_k = np.asarray(grids.influence_k, dtype=np.float64)
    potential_grid = np.asarray(grids.potential_grid, dtype=np.float64)
    grid_size = float(np.prod(mesh_shape))

    sf_power = np.abs(sf_k) ** 2
    parseval_real = float(np.sum(charge_grid * charge_grid))
    parseval_k = float(np.sum(sf_power) / grid_size)
    np.testing.assert_allclose(parseval_real, parseval_k, rtol=1.0e-5, atol=1.0e-6)

    energy_real = float(0.5 * np.sum(charge_grid * potential_grid))
    energy_k = float(0.5 * np.sum(influence_k * sf_power))
    expected_energy = float(np.asarray(reciprocal_energy, dtype=np.float64))
    np.testing.assert_allclose(energy_real, energy_k, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(energy_real, expected_energy, rtol=1.0e-5, atol=1.0e-6)

    if not deconvolve_assignment:
        deconv_grids = pme_coulomb_reciprocal_grids(
            positions,
            charges,
            cell,
            PMEConfig(
                mesh_shape=mesh_shape,
                alpha=0.35,
                real_cutoff=4.5,
                assignment_order=4,
                deconvolve_assignment=True,
            ),
            coulomb_constant=1.25,
        )
        mx.eval(deconv_grids.influence_k)
        deconv_inf = np.asarray(deconv_grids.influence_k, dtype=np.float64)
        assert not np.allclose(influence_k, deconv_inf)
        assert np.all(influence_k <= deconv_inf + 1.0e-7)


def test_pme_reciprocal_grids_uniform_neutralizing_plasma_non_neutral():
    cell = Cell.cubic(12.0)
    positions, charges = _neutral_fixture(12, 12.0, seed=71)
    charged = charges + mx.array(0.05, dtype=mx.float32)
    config = PMEConfig(
        mesh_shape=(16, 16, 16),
        alpha=0.35,
        real_cutoff=5.0,
        assignment_order=4,
        background_policy="uniform_neutralizing_plasma",
    )

    grids = pme_coulomb_reciprocal_grids(
        positions,
        charged,
        cell,
        config,
        coulomb_constant=1.5,
    )
    raw_reciprocal_energy, _ = pme_coulomb_reciprocal_space_energy_forces(
        positions,
        charged,
        cell,
        coulomb_constant=1.5,
        config=config,
        include_self_correction=False,
    )
    mx.eval(
        grids.charge_grid,
        grids.structure_factor_k,
        grids.influence_k,
        grids.potential_grid,
        raw_reciprocal_energy,
    )

    charge_grid = np.asarray(grids.charge_grid, dtype=np.float64)
    sf_k = np.asarray(grids.structure_factor_k, dtype=np.complex128)
    influence_k = np.asarray(grids.influence_k, dtype=np.float64)
    potential_grid = np.asarray(grids.potential_grid, dtype=np.float64)

    expected_net = float(np.sum(np.asarray(charged, dtype=np.float64)))
    assert abs(expected_net) > 0.5
    np.testing.assert_allclose(float(np.sum(charge_grid)), expected_net, rtol=1.0e-5, atol=1.0e-5)
    assert float(influence_k[0, 0, 0]) == 0.0

    energy_real = float(0.5 * np.sum(charge_grid * potential_grid))
    energy_k = float(0.5 * np.sum(influence_k * (np.abs(sf_k) ** 2)))
    expected_energy = float(np.asarray(raw_reciprocal_energy, dtype=np.float64))
    np.testing.assert_allclose(energy_real, energy_k, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(energy_real, expected_energy, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize("case", ["zero_charges", "zero_atoms"])
def test_pme_grids_and_scalable_ewald_handle_zero_charges_and_empty_systems(case):
    cell = Cell.cubic(12.0)
    if case == "zero_atoms":
        positions = mx.zeros((0, 3), dtype=mx.float32)
        charges = mx.zeros((0,), dtype=mx.float32)
    else:
        positions, _ = _neutral_fixture(8, 12.0, seed=83)
        charges = mx.zeros((8,), dtype=mx.float32)

    pme_cfg = PMEConfig(mesh_shape=(12, 12, 12), alpha=0.35, real_cutoff=5.0)
    grids = pme_coulomb_reciprocal_grids(positions, charges, cell, pme_cfg)
    rec_e, rec_f = ewald_reference.ewald_reciprocal_chunked_energy_forces(
        positions,
        charges,
        cell,
        alpha=0.35,
        reciprocal_cutoff=3,
    )
    scal_e, scal_f, scal_comp = ewald_reference.scalable_ewald_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=EwaldReferenceConfig(alpha=0.35, real_cutoff=5.0, reciprocal_cutoff=3),
    )
    mx.eval(
        grids.charge_grid,
        grids.structure_factor_k,
        grids.influence_k,
        grids.potential_grid,
        rec_e,
        rec_f,
        scal_e,
        scal_f,
        *scal_comp.values(),
    )

    assert np.all(np.asarray(grids.charge_grid) == 0.0)
    assert np.all(np.asarray(grids.structure_factor_k) == 0.0)
    assert np.all(np.asarray(grids.potential_grid) == 0.0)
    assert np.isfinite(np.asarray(grids.influence_k)).all()
    assert float(np.asarray(rec_e)) == 0.0
    assert rec_f.shape == positions.shape
    assert np.all(np.asarray(rec_f) == 0.0)
    assert float(np.asarray(scal_e)) == 0.0
    assert scal_f.shape == positions.shape
    assert np.all(np.asarray(scal_f) == 0.0)
    for value in scal_comp.values():
        assert float(np.asarray(value)) == 0.0


def test_scalable_ewald_matches_reference_when_real_cutoff_exceeds_half_box():
    cell = Cell.cubic(8.0)
    positions, charges = _neutral_fixture(16, 8.0, seed=97)
    # real_cutoff = 5.5 > L / 2 = 4.0 exercises the multi-image direct-space fallback.
    config = EwaldReferenceConfig(
        alpha=0.35,
        real_cutoff=5.5,
        reciprocal_cutoff=3,
    )

    ref_energy, ref_forces, ref_components = ewald_reference_coulomb_energy_forces(
        positions,
        charges,
        cell,
        config=config,
    )
    scal_energy, scal_forces, scal_components = (
        ewald_reference.scalable_ewald_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=config,
            k_chunk_size=29,
        )
    )
    mx.eval(
        ref_energy,
        ref_forces,
        scal_energy,
        scal_forces,
        *ref_components.values(),
        *scal_components.values(),
    )

    np.testing.assert_allclose(
        float(np.asarray(scal_energy)),
        float(np.asarray(ref_energy)),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(scal_forces, dtype=np.float64),
        np.asarray(ref_forces, dtype=np.float64),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    for key in ("coulomb_real", "coulomb_reciprocal", "coulomb_self"):
        np.testing.assert_allclose(
            float(np.asarray(scal_components[key])),
            float(np.asarray(ref_components[key])),
            rtol=1.0e-5,
            atol=1.0e-5,
        )


def test_ewald_reference_validates_numeric_and_mesh_inputs():
    cell = Cell.cubic(12.0)
    positions, charges = _neutral_fixture(8, 12.0, seed=101)

    for bad_mesh in ((8, 8), (True, 8, 8), (3, 8, 8), (8.0, 8, 8)):
        with pytest.raises(ValueError, match="base_pme_mesh_shape"):
            ewald_reference.resolve_constant_density_parameters(
                atom_count=64,
                atoms_per_angstrom3=0.05,
                base_alpha=0.35,
                base_real_cutoff=5.0,
                base_pme_mesh_shape=bad_mesh,  # type: ignore[arg-type]
            )

    for bad_alpha in (0.0, -0.2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alpha"):
            ewald_reference.ewald_reciprocal_chunked_energy_forces(
                positions,
                charges,
                cell,
                alpha=bad_alpha,  # type: ignore[arg-type]
                reciprocal_cutoff=3,
            )

    for bad_coulomb in (float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="coulomb_constant"):
            ewald_reference.ewald_reciprocal_chunked_energy_forces(
                positions,
                charges,
                cell,
                alpha=0.35,
                reciprocal_cutoff=3,
                coulomb_constant=bad_coulomb,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="coulomb_constant"):
            ewald_reference.scalable_ewald_coulomb_energy_forces(
                positions,
                charges,
                cell,
                coulomb_constant=bad_coulomb,  # type: ignore[arg-type]
            )

    bad_positions = np.asarray(positions, dtype=np.float32).copy()
    bad_positions[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        ewald_reference.ewald_reciprocal_chunked_energy_forces(
            mx.array(bad_positions),
            charges,
            cell,
            alpha=0.35,
            reciprocal_cutoff=3,
        )
    with pytest.raises(ValueError, match="finite"):
        ewald_reference.scalable_ewald_coulomb_energy_forces(
            mx.array(bad_positions),
            charges,
            cell,
        )

    bad_charges = np.asarray(charges, dtype=np.float32).copy()
    bad_charges[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        ewald_reference.ewald_reciprocal_chunked_energy_forces(
            positions,
            mx.array(bad_charges),
            cell,
            alpha=0.35,
            reciprocal_cutoff=3,
        )
    with pytest.raises(ValueError, match="finite"):
        ewald_reference.scalable_ewald_coulomb_energy_forces(
            positions,
            mx.array(bad_charges),
            cell,
        )

    with pytest.raises(ValueError, match="alpha"):
        ewald_reference.scalable_ewald_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=EwaldReferenceConfig(alpha=True),  # type: ignore[arg-type]
        )


@pytest.mark.gpu
@pytest.mark.parametrize("atom_count", [64, 128])
def test_scalable_ewald_matches_reference_on_metal_gpu(atom_count):
    if not mx.metal.is_available():
        pytest.skip("Metal GPU is unavailable")

    density = 0.04
    cell_length = float((atom_count / density) ** (1.0 / 3.0))
    cell = Cell.cubic(cell_length)
    positions, charges = _neutral_fixture(atom_count, cell_length, seed=19)
    config = EwaldReferenceConfig(
        alpha=0.35,
        real_cutoff=5.0,
        reciprocal_cutoff=4,
    )

    with mx.stream(mx.gpu):
        ref_energy, ref_forces, ref_components = ewald_reference_coulomb_energy_forces(
            positions,
            charges,
            cell,
            config=config,
        )
        scal_energy, scal_forces, scal_components = (
            ewald_reference.scalable_ewald_coulomb_energy_forces(
                positions,
                charges,
                cell,
                config=config,
                k_chunk_size=37,
            )
        )
        mx.eval(
            ref_energy,
            ref_forces,
            scal_energy,
            scal_forces,
            *ref_components.values(),
            *scal_components.values(),
        )

    np.testing.assert_allclose(
        float(np.asarray(scal_energy)),
        float(np.asarray(ref_energy)),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(scal_forces, dtype=np.float64),
        np.asarray(ref_forces, dtype=np.float64),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    for key in ("coulomb_real", "coulomb_reciprocal", "coulomb_self"):
        np.testing.assert_allclose(
            float(np.asarray(scal_components[key])),
            float(np.asarray(ref_components[key])),
            rtol=1.0e-5,
            atol=1.0e-5,
        )
