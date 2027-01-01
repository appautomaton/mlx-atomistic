"""Reference potentials and labeled frames for the training tests."""

from __future__ import annotations

import numpy as np

from mlx_atomistic.mlip_frames import LabeledFrame


def _switched_distances(positions, cell, cutoff):
    """Return minimum-image vectors, distances, and a smooth switch with its slope."""
    vectors = positions[None] - positions[:, None]
    vectors -= np.round(vectors @ np.linalg.inv(cell)) @ cell
    distances = np.linalg.norm(vectors, axis=-1)
    np.fill_diagonal(distances, 2 * cutoff)
    x = np.minimum(distances / cutoff, 1.0)
    return vectors, distances, (1 - x * x) ** 3, -6 * x / cutoff * (1 - x * x) ** 2


def lennard_jones(positions, cell, cutoff, epsilon=0.0104, sigma=3.4):
    """Energy in eV and forces of a Lennard-Jones fluid with a smooth cutoff."""
    vectors, r, switch, slope = _switched_distances(positions, cell, cutoff)
    sixth = (sigma / r) ** 6
    value = 4 * epsilon * (sixth**2 - sixth)
    derivative = 4 * epsilon * (-12 * sixth**2 + 6 * sixth) / r
    gradient = (derivative * switch + value * slope) / r
    return 0.5 * np.sum(value * switch), np.sum(gradient[..., None] * vectors, axis=1)


def three_body(positions, cell, cutoff, strength=1.5):
    """Energy in eV and forces of ``sum_i sum_{j<k} (cos t_ijk + 1/3)^2`` with smooth cutoffs."""
    vectors, r, switch, slope = _switched_distances(positions, cell, cutoff)
    count, energy, forces = len(positions), 0.0, np.zeros_like(positions)
    for i in range(count):
        near = np.flatnonzero(r[i] < cutoff)
        for a, j in enumerate(near):
            for k in near[a + 1 :]:
                u, v, ru, rv = vectors[i, j], vectors[i, k], r[i, j], r[i, k]
                cosine = u @ v / (ru * rv)
                term = strength * (cosine + 1 / 3) ** 2
                outer = 2 * strength * (cosine + 1 / 3) * switch[i, j] * switch[i, k]
                energy += term * switch[i, j] * switch[i, k]
                du = outer * (v / (ru * rv) - cosine * u / ru**2)
                dv = outer * (u / (ru * rv) - cosine * v / rv**2)
                du += term * slope[i, j] * switch[i, k] * u / ru
                dv += term * switch[i, j] * slope[i, k] * v / rv
                forces[i] += du + dv
                forces[j] -= du
                forces[k] -= dv
    return energy, forces


FCC = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
DIAMOND = np.concatenate([FCC, FCC + 0.25])


def rattled_frames(potential, basis, lattice, number, *, count, spread, seed, groups=4):
    """Label rattled crystals of one element. The lattice constant varies by 3 %."""
    rng = np.random.default_rng(seed)
    corners = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    sites = (corners + basis).reshape(-1, 3)
    frames = []
    for index in range(count):
        constant = lattice * rng.uniform(0.97, 1.03)
        cell = 2 * constant * np.eye(3)
        positions = sites * constant + rng.normal(0, spread, sites.shape)
        energy, forces = potential(positions, cell)
        frames.append(
            LabeledFrame(
                np.full(len(sites), number), positions, energy, forces, f"run{index % groups}", cell
            )
        )
    return frames
