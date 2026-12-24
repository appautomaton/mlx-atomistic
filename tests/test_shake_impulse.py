"""Tests for impulse-form SHAKE cluster and generic distance constraints."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.constraints import (
    CompositeConstraints,
    DistanceConstraints,
    SettleWaterConstraints,
    _constraint_step_displacement,
    _ShakeClusterConstraints,
)
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K


class ZeroForce:
    """Zero potential so any energy drift comes solely from integration."""

    supports_virial = True

    def energy_forces(self, positions, cell=None, pairs=None):
        del cell, pairs
        return mx.sum(positions[:, 0] * 0.0), mx.zeros_like(positions)


def _minimum_image_np(vectors: np.ndarray, box: np.ndarray | None) -> np.ndarray:
    if box is None:
        return vectors
    return vectors - box * np.round(vectors / box)


def _fp64_cluster_position_deltas(
    reference: np.ndarray,
    predicted: np.ndarray,
    masses: np.ndarray,
    cluster_atoms: np.ndarray,
    peripheral_counts: np.ndarray,
    distances: np.ndarray,
    box: np.ndarray | None = None,
) -> np.ndarray:
    """Solve coupled cluster SHAKE impulses in FP64 as an independent oracle."""

    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    mass = np.asarray(masses, dtype=np.float64)
    out = np.zeros_like(pred)
    for row, count in enumerate(peripheral_counts.tolist()):
        center = int(cluster_atoms[row, 0])
        outers = [int(cluster_atoms[row, slot]) for slot in range(1, count + 1)]
        old_bonds = np.stack(
            [_minimum_image_np(ref[center] - ref[outer], box) for outer in outers],
            axis=0,
        )
        new_bonds = np.stack(
            [_minimum_image_np(pred[center] - pred[outer], box) for outer in outers],
            axis=0,
        )
        inv_c = 1.0 / mass[center]
        inv_o = np.asarray([1.0 / mass[outer] for outer in outers], dtype=np.float64)
        target_sq = float(distances[row]) ** 2
        multipliers = np.zeros((count,), dtype=np.float64)
        delta_c = np.zeros((3,), dtype=np.float64)
        delta_o = np.zeros((count, 3), dtype=np.float64)
        for _ in range(12):
            bonds = new_bonds + (delta_c[None, :] - delta_o)
            error = target_sq - np.sum(bonds * bonds, axis=-1)
            jacobian = np.zeros((count, count), dtype=np.float64)
            for p in range(count):
                for q in range(count):
                    weight = inv_c + (inv_o[p] if p == q else 0.0)
                    jacobian[p, q] = 2.0 * weight * float(np.dot(bonds[p], old_bonds[q]))
            multipliers = multipliers + np.linalg.solve(jacobian, error)
            delta_c = inv_c * np.sum(multipliers[:, None] * old_bonds, axis=0)
            delta_o = -inv_o[:, None] * multipliers[:, None] * old_bonds
        out[center] += delta_c
        for p, outer in enumerate(outers):
            out[outer] += delta_o[p]
    return out


def _fp64_cluster_velocities(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    cluster_atoms: np.ndarray,
    peripheral_counts: np.ndarray,
    box: np.ndarray | None = None,
) -> np.ndarray:
    """Solve coupled cluster RATTLE velocities in FP64 as an independent oracle."""

    pos = np.asarray(positions, dtype=np.float64)
    vel = np.asarray(velocities, dtype=np.float64).copy()
    mass = np.asarray(masses, dtype=np.float64)
    for row, count in enumerate(peripheral_counts.tolist()):
        center = int(cluster_atoms[row, 0])
        outers = [int(cluster_atoms[row, slot]) for slot in range(1, count + 1)]
        units = []
        for outer in outers:
            vec = _minimum_image_np(pos[center] - pos[outer], box)
            units.append(vec / np.linalg.norm(vec))
        units_arr = np.stack(units, axis=0)
        inv_c = 1.0 / mass[center]
        inv_o = np.asarray([1.0 / mass[outer] for outer in outers], dtype=np.float64)
        matrix = np.zeros((count, count), dtype=np.float64)
        rhs = np.zeros((count,), dtype=np.float64)
        for p in range(count):
            rhs[p] = -float(np.dot(vel[center] - vel[outers[p]], units_arr[p]))
            for q in range(count):
                weight = inv_c + (inv_o[p] if p == q else 0.0)
                matrix[p, q] = weight * float(np.dot(units_arr[p], units_arr[q]))
        multipliers = np.linalg.solve(matrix, rhs)
        vel[center] += inv_c * np.sum(multipliers[:, None] * units_arr, axis=0)
        for p, outer in enumerate(outers):
            vel[outer] -= inv_o[p] * multipliers[p] * units_arr[p]
    return vel


def _mixed_xh_clusters() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build realistic X-H, X-H2, and X-H3 clusters in tetrahedral geometry."""

    tet = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    ) / np.sqrt(3.0)
    d_ch3, d_nh2, d_oh = 1.09, 1.01, 0.96
    c_ch3 = np.asarray([2.5, 3.0, 4.0], dtype=np.float64)
    c_nh2 = np.asarray([7.5, 2.0, 5.0], dtype=np.float64)
    c_oh = np.asarray([11.0, 6.0, 3.5], dtype=np.float64)
    positions = np.asarray(
        [
            c_ch3,
            c_ch3 + d_ch3 * tet[0],
            c_ch3 + d_ch3 * tet[1],
            c_ch3 + d_ch3 * tet[2],
            c_nh2,
            c_nh2 + d_nh2 * tet[0],
            c_nh2 + d_nh2 * tet[1],
            c_oh,
            c_oh + d_oh * tet[2],
        ],
        dtype=np.float32,
    )
    cluster_atoms = np.asarray(
        [
            [0, 1, 2, 3],
            [4, 5, 6, -1],
            [7, 8, -1, -1],
        ],
        dtype=np.int32,
    )
    peripheral_counts = np.asarray([3, 2, 1], dtype=np.int32)
    distances = np.asarray([d_ch3, d_nh2, d_oh], dtype=np.float32)
    masses = np.asarray(
        [12.011, 1.008, 1.008, 1.008, 14.007, 1.008, 1.008, 15.9994, 1.008],
        dtype=np.float32,
    )
    return positions, cluster_atoms, peripheral_counts, distances, masses


def _impulse_bond_max_error(
    predicted: np.ndarray,
    displacement: np.ndarray,
    pairs: np.ndarray,
    distances: np.ndarray,
    box: np.ndarray | None = None,
) -> float:
    """Measure bond-length error from displacement-compensated bond vectors."""

    pred = np.asarray(predicted, dtype=np.float64)
    delta = np.asarray(displacement, dtype=np.float64)
    errors = []
    for (left, right), target in zip(pairs.tolist(), distances.tolist(), strict=True):
        new_bond = _minimum_image_np(pred[left] - pred[right], box)
        constrained_bond = new_bond + (delta[left] - delta[right])
        errors.append(abs(float(np.linalg.norm(constrained_bond)) - float(target)))
    return max(errors, default=0.0)


def test_shake_clusters_converge_within_four_iterations():
    """X-H, X-H2, and X-H3 clusters reach sub-1e-6 A error in at most 4 steps."""

    reference, cluster_atoms, peripheral_counts, distances, masses = _mixed_xh_clusters()
    rng = np.random.default_rng(17)
    predicted = reference + rng.normal(scale=0.02, size=reference.shape).astype(np.float32)

    constraints = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=4,
    )
    displacement = np.asarray(
        _constraint_step_displacement(constraints, reference, predicted, masses)
    )
    constrained, max_error = constraints.apply_position_step(reference, predicted, masses)
    mx.eval(constrained, max_error)

    expected_displacement = _fp64_cluster_position_deltas(
        reference,
        predicted,
        masses,
        cluster_atoms,
        peripheral_counts,
        distances,
    )
    assert float(np.asarray(max_error)) < 1.0e-6
    np.testing.assert_allclose(displacement, expected_displacement, rtol=0.0, atol=3.0e-7)

    # Confirm max_iterations=1 stops after a single Newton step.
    one_step = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=1,
    )
    _, err_one = one_step.apply_position_step(reference, predicted, masses)
    assert float(np.asarray(err_one)) > float(np.asarray(max_error))


def test_shake_clusters_are_invariant_to_large_coordinate_shifts():
    """Large coordinate offsets do not cause FP32 cancellation in SHAKE impulses."""

    shift = np.asarray([1000.0, -2500.0, 4000.0], dtype=np.float32)
    # Exact dyadic offsets remain exact in FP32 after shifting by 4000 A.
    reference = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [4.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [8.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    perturbation = np.asarray(
        [
            [1.0 / 256.0, -1.0 / 256.0, 1.0 / 512.0],
            [-1.0 / 512.0, 1.0 / 256.0, 0.0],
            [0.0, -1.0 / 256.0, 1.0 / 512.0],
            [1.0 / 512.0, 0.0, -1.0 / 256.0],
            [-1.0 / 512.0, 1.0 / 512.0, 0.0],
            [1.0 / 256.0, 0.0, -1.0 / 512.0],
            [0.0, -1.0 / 512.0, 1.0 / 256.0],
            [1.0 / 512.0, -1.0 / 512.0, 0.0],
            [-1.0 / 256.0, 1.0 / 512.0, 1.0 / 512.0],
        ],
        dtype=np.float32,
    )
    predicted = reference + perturbation
    cluster_atoms = np.asarray(
        [[0, 1, 2, 3], [4, 5, 6, -1], [7, 8, -1, -1]],
        dtype=np.int32,
    )
    peripheral_counts = np.asarray([3, 2, 1], dtype=np.int32)
    distances = np.asarray([1.0, 1.0, 1.0], dtype=np.float32)
    masses = np.asarray(
        [12.0, 1.0, 1.0, 1.0, 14.0, 1.0, 1.0, 16.0, 1.0],
        dtype=np.float32,
    )
    constraints = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=4,
    )

    disp_origin = np.asarray(
        _constraint_step_displacement(constraints, reference, predicted, masses)
    )
    disp_shifted = np.asarray(
        _constraint_step_displacement(
            constraints,
            reference + shift,
            predicted + shift,
            masses,
        )
    )

    np.testing.assert_array_equal(disp_shifted, disp_origin)
    pair_distances = np.asarray(constraints._pair_constraints.distances)
    pairs = np.asarray(constraints.pairs)
    assert _impulse_bond_max_error(predicted + shift, disp_shifted, pairs, pair_distances) < 1.0e-6

    # Also verify non-dyadic tetrahedral clusters shifted by [+1000, -2500, +4000] A.
    ref_tet, ca_tet, pc_tet, dist_tet, m_tet = _mixed_xh_clusters()
    rng = np.random.default_rng(29)
    pred_tet = ref_tet + rng.normal(scale=0.015, size=ref_tet.shape).astype(np.float32)
    tet_constraints = _ShakeClusterConstraints(
        ca_tet,
        peripheral_counts=pc_tet,
        distances=dist_tet,
        max_iterations=4,
    )
    disp_tet_shifted = np.asarray(
        _constraint_step_displacement(
            tet_constraints,
            ref_tet + shift,
            pred_tet + shift,
            m_tet,
        )
    )
    tet_err = _impulse_bond_max_error(
        pred_tet + shift,
        disp_tet_shifted,
        np.asarray(tet_constraints.pairs),
        np.asarray(tet_constraints._pair_constraints.distances),
    )
    assert tet_err < 1.0e-6


def test_shake_clusters_across_orthorhombic_boundaries_conserve_momentum():
    """Clusters straddling orthorhombic faces stay exact and momentum-neutral."""

    box = np.asarray([10.5, 11.25, 12.75], dtype=np.float32)
    cell = Cell.orthorhombic(box.tolist())
    reference, cluster_atoms, peripheral_counts, distances, masses = _mixed_xh_clusters()

    # Place each cluster center near a distinct orthorhombic box corner or face.
    shifted_ref = reference.copy()
    shifted_ref[0:4] += np.asarray([10.3, 11.1, 12.5], dtype=np.float32) - shifted_ref[0]
    shifted_ref[4:7] += np.asarray([0.15, 11.05, 6.0], dtype=np.float32) - shifted_ref[4]
    shifted_ref[7:9] += np.asarray([10.4, 0.2, 12.6], dtype=np.float32) - shifted_ref[7]

    rng = np.random.default_rng(31)
    step = rng.normal(scale=0.015, size=shifted_ref.shape).astype(np.float32)
    wrapped_ref = np.mod(shifted_ref, box).astype(np.float32)
    wrapped_pred = np.mod(shifted_ref + step, box).astype(np.float32)

    constraints = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=4,
    )
    disp_periodic = np.asarray(
        _constraint_step_displacement(constraints, wrapped_ref, wrapped_pred, masses, cell)
    )
    disp_free = np.asarray(
        _constraint_step_displacement(
            constraints,
            shifted_ref,
            shifted_ref + step,
            masses,
            None,
        )
    )
    constrained, max_error = constraints.apply_position_step(
        wrapped_ref,
        wrapped_pred,
        masses,
        cell,
    )
    mx.eval(constrained, max_error)

    impulse_err = _impulse_bond_max_error(
        wrapped_pred,
        disp_periodic,
        np.asarray(constraints.pairs),
        np.asarray(constraints._pair_constraints.distances),
        box=box.astype(np.float64),
    )
    assert impulse_err < 1.0e-6
    assert float(np.asarray(max_error)) < 1.0e-6
    assert float(np.max(np.abs(disp_periodic))) < 0.5
    np.testing.assert_allclose(disp_periodic, disp_free, rtol=0.0, atol=2.0e-6)

    for row, count in enumerate(peripheral_counts.tolist()):
        atoms = cluster_atoms[row, : count + 1]
        cluster_momentum = np.sum(masses[atoms, None] * disp_periodic[atoms], axis=0)
        np.testing.assert_allclose(cluster_momentum, 0.0, atol=1.0e-6)


def test_shake_cluster_velocities_orthogonal_and_conserve_momentum():
    """Velocity projection removes bond-parallel motion and conserves momentum."""

    box = np.asarray([10.5, 11.25, 12.75], dtype=np.float32)
    cell = Cell.orthorhombic(box.tolist())
    reference, cluster_atoms, peripheral_counts, distances, masses = _mixed_xh_clusters()
    shifted = reference.copy()
    shifted[0:4] += np.asarray([10.3, 11.1, 12.5], dtype=np.float32) - shifted[0]
    wrapped = np.mod(shifted, box).astype(np.float32)

    rng = np.random.default_rng(43)
    velocities = rng.normal(scale=1.0, size=wrapped.shape).astype(np.float32)
    constraints = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=4,
    )

    projected = np.asarray(constraints.apply_velocities(wrapped, velocities, masses, cell))
    expected = _fp64_cluster_velocities(
        wrapped,
        velocities,
        masses,
        cluster_atoms,
        peripheral_counts,
        box=box.astype(np.float64),
    )

    np.testing.assert_allclose(projected, expected, rtol=0.0, atol=3.0e-7)
    for row, count in enumerate(peripheral_counts.tolist()):
        atoms = cluster_atoms[row, : count + 1]
        center = int(atoms[0])
        p_before = np.sum(masses[atoms, None] * velocities[atoms], axis=0)
        p_after = np.sum(masses[atoms, None] * projected[atoms], axis=0)
        np.testing.assert_allclose(p_after, p_before, atol=1.0e-6)
        for outer in atoms[1:]:
            bond = _minimum_image_np(
                wrapped[center].astype(np.float64) - wrapped[int(outer)].astype(np.float64),
                box.astype(np.float64),
            )
            unit = bond / np.linalg.norm(bond)
            rel_v = projected[center].astype(np.float64) - projected[int(outer)].astype(np.float64)
            assert abs(float(np.dot(rel_v, unit))) < 1.0e-6

    # Thermal-scale velocities stay orthogonal to FP32 relative precision.
    thermal_velocities = rng.normal(scale=12.0, size=wrapped.shape).astype(np.float32)
    thermal_projected = np.asarray(
        constraints.apply_velocities(wrapped, thermal_velocities, masses, cell)
    )
    for row, count in enumerate(peripheral_counts.tolist()):
        atoms = cluster_atoms[row, : count + 1]
        center = int(atoms[0])
        for outer in atoms[1:]:
            bond = _minimum_image_np(
                wrapped[center].astype(np.float64) - wrapped[int(outer)].astype(np.float64),
                box.astype(np.float64),
            )
            unit = bond / np.linalg.norm(bond)
            rel_v = (
                thermal_projected[center].astype(np.float64)
                - thermal_projected[int(outer)].astype(np.float64)
            )
            scale = max(float(np.linalg.norm(rel_v)), 1.0)
            assert abs(float(np.dot(rel_v, unit))) / scale < 1.0e-6


@pytest.mark.parametrize("with_settle", [False, True])
def test_nve_shake_and_composite_conserve_energy_without_heating(with_settle):
    """Multi-step NVE with SHAKE clusters and SETTLE+SHAKE avoids constraint heating."""

    edge = 24.0
    cell = Cell.cubic(edge)
    rng = np.random.default_rng(59)
    n_blocks = 12
    tet = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    ) / np.sqrt(3.0)
    d_ch3, d_nh2, d_oh = 1.09, 1.01, 0.96

    pos_list = []
    mass_list = []
    shake_atoms = []
    shake_counts = []
    shake_distances = []
    water_triplets = []

    oh = 0.9572
    hh = 1.5136
    half_hh = 0.5 * hh
    water_template = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [half_hh, np.sqrt(oh**2 - half_hh**2), 0.0],
            [-half_hh, np.sqrt(oh**2 - half_hh**2), 0.0],
        ],
        dtype=np.float64,
    )

    atom_cursor = 0
    for block in range(n_blocks):
        rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        center = rng.uniform(0.0, edge, size=(3,))
        count = (block % 3) + 1
        dist = [d_oh, d_nh2, d_ch3][count - 1]
        heavy_mass = [15.9994, 14.007, 12.011][count - 1]
        pos_list.append(center)
        mass_list.append(heavy_mass)
        row = [atom_cursor, -1, -1, -1]
        atom_cursor += 1
        for slot in range(count):
            pos_list.append(center + dist * (rot @ tet[slot]))
            mass_list.append(1.008)
            row[slot + 1] = atom_cursor
            atom_cursor += 1
        shake_atoms.append(row)
        shake_counts.append(count)
        shake_distances.append(dist)

        if with_settle:
            w_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            w_center = rng.uniform(0.0, edge, size=(3,))
            w_atoms = (water_template @ w_rot.T) + w_center
            pos_list.extend(w_atoms)
            mass_list.extend([15.9994, 1.008, 1.008])
            water_triplets.append([atom_cursor, atom_cursor + 1, atom_cursor + 2])
            atom_cursor += 3

    positions = np.mod(np.asarray(pos_list, dtype=np.float64), edge).astype(np.float32)
    masses = np.asarray(mass_list, dtype=np.float32)
    thermal = np.sqrt(100.0 * BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0 / masses.astype(np.float64))
    velocities = (rng.normal(size=positions.shape) * thermal[:, None]).astype(np.float32)

    shake = _ShakeClusterConstraints(
        np.asarray(shake_atoms, dtype=np.int32),
        peripheral_counts=np.asarray(shake_counts, dtype=np.int32),
        distances=np.asarray(shake_distances, dtype=np.float32),
        max_iterations=8,
    )
    constraints = (
        CompositeConstraints(
            (
                SettleWaterConstraints(
                    np.asarray(water_triplets, dtype=np.int32),
                    oh_distance=oh,
                    hh_distance=hh,
                ),
                shake,
            )
        )
        if with_settle
        else shake
    )

    steps = 400
    result = simulate_nve(
        positions,
        velocities,
        masses=masses,
        cell=cell,
        force_terms=ZeroForce(),
        constraints=constraints,
        config=SimulationConfig(
            dt=0.0005,
            steps=steps,
            kinetic_energy_scale=0.01,
            force_to_acceleration_scale=100.0,
            boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
            sample_interval=steps,
            diagnostic_interval=50,
            pressure_diagnostics=False,
        ),
    )

    energy = np.asarray(result.kinetic_energy, dtype=np.float64)
    rel_drift = abs(energy[-1] - energy[0]) / max(energy[0], 1.0)
    assert rel_drift < 1.0e-3
    assert float(np.max(np.asarray(result.constraint_max_error))) < 1.0e-5


def test_generic_distance_constraints_shift_invariance_and_topologies():
    """DistanceConstraints displacement step handles chains, rings, and large shifts."""

    shift = np.asarray([1000.0, -2500.0, 4000.0], dtype=np.float32)
    # Combine a 5-atom chain (0-1-2-3-4) and a 4-atom ring (5-6-7-8-5).
    reference = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.5, 0.0],
            [3.0, 0.5, 0.5],
            [4.0, 0.0, 0.5],
            [6.0, 0.0, 0.0],
            [7.0, 0.0, 0.0],
            [7.0, 1.0, 0.0],
            [6.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    pairs = np.asarray(
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 5),
        ],
        dtype=np.int32,
    )
    distances = np.linalg.norm(
        reference[pairs[:, 0]].astype(np.float64) - reference[pairs[:, 1]].astype(np.float64),
        axis=-1,
    ).astype(np.float32)
    # Use dyadic perturbations so shifting by [+1000, -2500, +4000] is exact in FP32.
    rng = np.random.default_rng(71)
    perturbation = (rng.integers(-4, 5, size=reference.shape) / 256.0).astype(np.float32)
    predicted = reference + perturbation
    masses = np.asarray(
        [12.0, 12.0, 14.0, 12.0, 1.0, 12.0, 12.0, 12.0, 12.0],
        dtype=np.float32,
    )
    constraints = DistanceConstraints(pairs, distances=distances, max_iterations=40)

    disp_origin = np.asarray(
        _constraint_step_displacement(constraints, reference, predicted, masses)
    )
    disp_shifted = np.asarray(
        _constraint_step_displacement(
            constraints,
            reference + shift,
            predicted + shift,
            masses,
        )
    )

    np.testing.assert_array_equal(disp_shifted, disp_origin)
    assert _impulse_bond_max_error(predicted + shift, disp_shifted, pairs, distances) < 1.0e-6
    total_momentum = np.sum(masses[:, None] * disp_shifted, axis=0)
    np.testing.assert_allclose(total_momentum, 0.0, atol=1.0e-5)


def test_shake_clusters_degenerate_reference_stays_finite():
    """Coincident reference atoms leave displacements finite without NaN or Inf."""

    constraints = _ShakeClusterConstraints(
        [[0, 1, 2, 3]],
        peripheral_counts=[3],
        distances=[1.0],
        max_iterations=4,
    )
    collapsed = mx.zeros((4, 3), dtype=mx.float32)
    predicted = mx.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=mx.float32,
    )
    velocities = mx.ones((4, 3), dtype=mx.float32)
    masses = mx.array([12.0, 1.0, 1.0, 1.0], dtype=mx.float32)

    projected, _ = constraints.apply_position_step(collapsed, predicted, masses)
    projected_vel = constraints.apply_velocities(collapsed, velocities, masses)
    mx.eval(projected, projected_vel)

    assert np.isfinite(np.asarray(projected)).all()
    assert np.isfinite(np.asarray(projected_vel)).all()


@pytest.mark.gpu
@pytest.mark.parametrize("n_clusters", [1, 3, 10])
def test_shake_and_small_cluster_metal_kernels_match_cpu_impulse_accuracy(n_clusters: int):
    """Verify Metal impulse-form SHAKE and small-cluster kernels match CPU across buffer sizes."""

    if not mx.metal.is_available():
        pytest.skip("Metal backend unavailable")

    base_ref, base_ca, base_pc, base_dist, base_m = _mixed_xh_clusters()
    ref_blocks: list[np.ndarray] = []
    ca_blocks: list[np.ndarray] = []
    pc_blocks: list[int] = []
    dist_blocks: list[float] = []
    mass_blocks: list[np.ndarray] = []
    atom_offset = 0
    for idx in range(n_clusters):
        src = idx % 3
        n_outer = int(base_pc[src])
        src_atoms = base_ca[src, : n_outer + 1]
        coords = base_ref[src_atoms] + np.asarray([3.5 * idx, 0.0, 0.0], dtype=np.float32)
        ref_blocks.append(coords)
        row = np.full((4,), -1, dtype=np.int32)
        row[: n_outer + 1] = np.arange(atom_offset, atom_offset + n_outer + 1, dtype=np.int32)
        ca_blocks.append(row)
        pc_blocks.append(n_outer)
        dist_blocks.append(float(base_dist[src]))
        mass_blocks.append(base_m[src_atoms])
        atom_offset += n_outer + 1

    reference = np.concatenate(ref_blocks, axis=0)
    cluster_atoms = np.stack(ca_blocks, axis=0)
    peripheral_counts = np.asarray(pc_blocks, dtype=np.int32)
    distances = np.asarray(dist_blocks, dtype=np.float32)
    masses = np.concatenate(mass_blocks, axis=0)

    rng = np.random.default_rng(101 + n_clusters)
    shift = np.asarray([1000.0, -2500.0, 4000.0], dtype=np.float32)
    predicted = reference + rng.normal(scale=0.015, size=reference.shape).astype(np.float32)
    velocities = rng.normal(scale=5.0, size=reference.shape).astype(np.float32)
    cell = Cell.orthorhombic([max(16.0, 4.0 * n_clusters + 8.0), 17.0, 18.0])

    shake = _ShakeClusterConstraints(
        cluster_atoms,
        peripheral_counts=peripheral_counts,
        distances=distances,
        max_iterations=4,
    )
    small = DistanceConstraints(
        np.asarray(shake.pairs),
        distances=np.asarray(shake._pair_constraints.distances),
        max_iterations=8,
    )

    prev_device = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        cpu_disp = np.asarray(
            _constraint_step_displacement(shake, reference + shift, predicted + shift, masses)
        )
        cpu_vel = np.asarray(shake.apply_velocities(reference, velocities, masses, cell))
        cpu_small = np.asarray(
            _constraint_step_displacement(small, reference + shift, predicted + shift, masses)
        )

        mx.set_default_device(mx.gpu)
        gpu_disp = np.asarray(
            _constraint_step_displacement(shake, reference + shift, predicted + shift, masses)
        )
        gpu_vel = np.asarray(shake.apply_velocities(reference, velocities, masses, cell))
        gpu_small = np.asarray(
            _constraint_step_displacement(small, reference + shift, predicted + shift, masses)
        )
    finally:
        mx.set_default_device(prev_device)

    np.testing.assert_allclose(gpu_disp, cpu_disp, atol=2.0e-6, rtol=1.0e-5)
    np.testing.assert_allclose(gpu_vel, cpu_vel, atol=1.0e-5, rtol=1.0e-5)
    np.testing.assert_allclose(gpu_small, cpu_small, atol=2.0e-6, rtol=1.0e-5)

    pairs = np.asarray(shake.pairs)
    pair_distances = np.asarray(shake._pair_constraints.distances)
    assert _impulse_bond_max_error(predicted + shift, gpu_disp, pairs, pair_distances) < 1.0e-6
    assert _impulse_bond_max_error(predicted + shift, gpu_small, pairs, pair_distances) < 1.0e-6
