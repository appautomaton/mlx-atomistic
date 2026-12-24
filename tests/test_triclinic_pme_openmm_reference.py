"""Opt-in OpenMM 8.7 FP64 Reference parity tests for triclinic PME."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.neighbors import build_neighbor_list
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM


def _truncated_octahedron_matrix(edge_length: float) -> np.ndarray:
    """Return a standard GROMACS/OpenMM truncated-octahedron row-vector cell."""

    L = float(edge_length)
    return np.array(
        [
            [L, 0.0, 0.0],
            [L / 3.0, 2.0 * math.sqrt(2.0) / 3.0 * L, 0.0],
            [-L / 3.0, math.sqrt(2.0) / 3.0 * L, math.sqrt(6.0) / 3.0 * L],
        ],
        dtype=np.float64,
    )


def _skewed_triclinic_matrix() -> np.ndarray:
    """Return a strongly skewed triclinic cell in OpenMM reduced lower-triangular form."""

    return np.array(
        [
            [22.0, 0.0, 0.0],
            [4.2, 20.5, 0.0],
            [2.1, -3.4, 19.6],
        ],
        dtype=np.float64,
    )


def _build_solvated_water_box(
    cell_matrix: np.ndarray,
    *,
    n_waters: int = 24,
    add_excess_ion: bool = False,
    seed: int = 13,
) -> dict[str, object]:
    """Build a non-overlapping TIP3P water (plus optional ions) fixture in Angstrom."""

    rng = np.random.default_rng(seed)
    oh_bond = 0.9572
    hoh_angle = math.radians(104.52)
    h1_local = np.array([oh_bond, 0.0, 0.0], dtype=np.float64)
    h2_local = np.array(
        [oh_bond * math.cos(hoh_angle), oh_bond * math.sin(hoh_angle), 0.0],
        dtype=np.float64,
    )

    grid_n = int(math.ceil((n_waters + 2) ** (1.0 / 3.0)))
    frac_sites = []
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                frac_sites.append(
                    [
                        (ix + 0.5) / grid_n,
                        (iy + 0.5) / grid_n,
                        (iz + 0.5) / grid_n,
                    ]
                )
    frac_sites_arr = np.asarray(frac_sites, dtype=np.float64)
    perm = rng.permutation(frac_sites_arr.shape[0])
    chosen = frac_sites_arr[perm[: n_waters + 2]]

    positions: list[np.ndarray] = []
    charges: list[float] = []
    sigma: list[float] = []
    epsilon: list[float] = []
    bonds: list[tuple[int, int]] = []
    exclusions: list[tuple[int, int]] = []

    # TIP3P parameters in Angstrom and kJ/mol.
    o_sigma, o_eps, o_q = 3.1507524, 0.6363864, -0.834
    h_sigma, h_eps, h_q = 1.0, 0.0, 0.417

    for idx in range(n_waters):
        jitter = rng.uniform(-0.04, 0.04, size=(3,))
        o_pos = (chosen[idx] + jitter) @ cell_matrix
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_rot) < 0.0:
            q_rot[:, 0] *= -1.0
        base = len(positions)
        positions.append(o_pos)
        positions.append(o_pos + h1_local @ q_rot.T)
        positions.append(o_pos + h2_local @ q_rot.T)
        charges.extend([o_q, h_q, h_q])
        sigma.extend([o_sigma, h_sigma, h_sigma])
        epsilon.extend([o_eps, h_eps, h_eps])
        bonds.extend([(base, base + 1), (base, base + 2)])
        exclusions.extend([(base, base + 1), (base, base + 2), (base + 1, base + 2)])

    # Add Na+ and Cl- (or single Na+ when testing charged neutralizing plasma).
    na_pos = (chosen[n_waters] + rng.uniform(-0.04, 0.04, size=(3,))) @ cell_matrix
    positions.append(na_pos)
    charges.append(1.0)
    sigma.append(2.43928)
    epsilon.append(0.365846)
    if not add_excess_ion:
        cl_pos = (chosen[n_waters + 1] + rng.uniform(-0.04, 0.04, size=(3,))) @ cell_matrix
        positions.append(cl_pos)
        charges.append(-1.0)
        sigma.append(4.47766)
        epsilon.append(0.148913)

    return {
        "positions": np.asarray(positions, dtype=np.float64),
        "charges": np.asarray(charges, dtype=np.float64),
        "sigma": np.asarray(sigma, dtype=np.float64),
        "epsilon": np.asarray(epsilon, dtype=np.float64),
        "bonds": bonds,
        "exclusions": exclusions,
    }


def _openmm_reference_pme_energy_forces(
    cell_matrix_ang: np.ndarray,
    fixture: dict[str, object],
    *,
    cutoff_ang: float,
    alpha_ang: float,
    mesh_shape: tuple[int, int, int],
    use_dispersion_correction: bool = True,
) -> tuple[float, np.ndarray]:
    """Evaluate exact OpenMM Reference FP64 triclinic PME energy and forces."""

    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    positions_ang = np.asarray(fixture["positions"], dtype=np.float64)
    charges = np.asarray(fixture["charges"], dtype=np.float64)
    sigma_ang = np.asarray(fixture["sigma"], dtype=np.float64)
    epsilon = np.asarray(fixture["epsilon"], dtype=np.float64)
    exclusions = fixture["exclusions"]

    system = mm.System()
    vecs_nm = cell_matrix_ang * 0.1
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(*vecs_nm[0]) * unit.nanometer,
        mm.Vec3(*vecs_nm[1]) * unit.nanometer,
        mm.Vec3(*vecs_nm[2]) * unit.nanometer,
    )
    for _ in range(positions_ang.shape[0]):
        system.addParticle(12.0 * unit.dalton)

    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(cutoff_ang * 0.1 * unit.nanometer)
    nb.setPMEParameters(alpha_ang * 10.0, mesh_shape[0], mesh_shape[1], mesh_shape[2])
    nb.setUseDispersionCorrection(use_dispersion_correction)
    nb.setUseSwitchingFunction(False)
    for q_i, sig_i, eps_i in zip(charges, sigma_ang, epsilon, strict=True):
        nb.addParticle(float(q_i), float(sig_i) * 0.1, float(eps_i))
    for i_idx, j_idx in exclusions:
        nb.addException(int(i_idx), int(j_idx), 0.0, 0.1, 0.0)
    system.addForce(nb)

    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    platform = mm.Platform.getPlatformByName("Reference")
    context = mm.Context(system, integrator, platform)
    context.setPositions((positions_ang * 0.1) * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)

    energy_kj_mol = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    forces_kj_mol_nm = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    forces_kj_mol_ang = np.asarray(forces_kj_mol_nm, dtype=np.float64) * 0.1
    return float(energy_kj_mol), forces_kj_mol_ang


@pytest.mark.reference
@pytest.mark.parametrize(
    ("cell_name", "cell_matrix", "add_excess_ion"),
    [
        ("skewed_neutral", _skewed_triclinic_matrix(), False),
        ("skewed_charged", _skewed_triclinic_matrix(), True),
        ("truncated_octahedron", _truncated_octahedron_matrix(24.0), False),
    ],
)
def test_triclinic_pme_matches_openmm_reference_fp64(
    cell_name: str,
    cell_matrix: np.ndarray,
    add_excess_ion: bool,
):
    """Verify skewed triclinic and truncated-octahedral PME match OpenMM 8.7 FP64."""

    del cell_name
    fixture = _build_solvated_water_box(
        cell_matrix,
        n_waters=24,
        add_excess_ion=add_excess_ion,
        seed=23,
    )
    cutoff = 8.0
    alpha = 0.34
    mesh_shape = (36, 36, 36)

    omm_energy, omm_forces = _openmm_reference_pme_energy_forces(
        cell_matrix,
        fixture,
        cutoff_ang=cutoff,
        alpha_ang=alpha,
        mesh_shape=mesh_shape,
        use_dispersion_correction=True,
    )

    cell = Cell.triclinic(cell_matrix.astype(np.float32))
    positions = mx.array(np.asarray(fixture["positions"], dtype=np.float32))
    topology = Topology.from_sequences(
        n_atoms=int(positions.shape[0]),
        bonds=fixture["bonds"],
        exclusions=fixture["exclusions"],
    )
    pme_cfg = PMEConfig(
        mesh_shape=mesh_shape,
        alpha=alpha,
        real_cutoff=cutoff,
        assignment_order=5,
        background_policy=(
            "uniform_neutralizing_plasma" if add_excess_ion else "reject_non_neutral"
        ),
    )
    nb = NonbondedPotential(
        sigma=fixture["sigma"],
        epsilon=fixture["epsilon"],
        charges=fixture["charges"],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        electrostatics="pme",
        pme_config=pme_cfg,
        topology=topology,
        use_dispersion_correction=True,
    ).bind_pme_plan(cell)
    pairs = build_neighbor_list(
        positions,
        cell,
        cutoff=cutoff,
        skin=0.0,
        backend="periodic_cell_list",
    ).pairs

    mlx_energy, mlx_forces = nb.energy_forces(positions, cell, pairs)
    mx.eval(mlx_energy, mlx_forces)
    mlx_energy_val = float(np.asarray(mlx_energy))
    mlx_forces_np = np.asarray(mlx_forces, dtype=np.float64)

    rel_energy_err = abs(mlx_energy_val - omm_energy) / max(1.0, abs(omm_energy))
    max_force_err = float(np.max(np.abs(mlx_forces_np - omm_forces)))
    rms_force_err = float(np.sqrt(np.mean((mlx_forces_np - omm_forces) ** 2)))
    assert rel_energy_err < 1.0e-4, f"energy mismatch: mlx={mlx_energy_val} vs omm={omm_energy}"
    assert max_force_err < 2.0e-3, f"max force mismatch: {max_force_err}"
    assert rms_force_err < 5.0e-4, f"rms force mismatch: {rms_force_err}"
