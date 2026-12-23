"""Generate the frozen plane-wave references of the periodic DFT tests.

The script solves a small plane-wave Kohn-Sham problem with dense FP64 matrices. PySCF
supplies the GTH pseudopotential, the PBE functional and the Ewald energy, and no
``mlx_atomistic`` code runs. Forces are central differences of the converged total
energy, so they do not use the Hellmann-Feynman theorem.

The ``spin_pbe`` section evaluates spin-polarized PBE once, for two densities with
different gradients. ``tests/test_dft_spin_gga.py`` builds the same two densities.

Run it in the external reference environment and pass the output path::

    python3 scripts/run_ref.py scripts/generate_pyscf_silicon_reference.py \
        tests/fixtures/dft/silicon-paired-kpoint-pyscf.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyscf
import scipy
from pyscf.dft import libxc
from pyscf.pbc import gto
from pyscf.pbc.gto.pseudo import pp

LATTICE_BOHR = 10.26
CELL_BOHR = 0.5 * LATTICE_BOHR * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
# The second atom is off its lattice site, so every force component is nonzero.
FRACTIONAL = np.array([[0.0, 0.0, 0.0], [0.27, 0.24, 0.255]])
KPOINTS = np.array([[0.25, 0.125, -0.375], [-0.25, -0.125, 0.375]])
WEIGHTS = np.array([0.5, 0.5])
# An odd grid has no Nyquist mode, and 15 points hold every density component.
GRID = (15, 15, 15)
CUTOFF_HARTREE = 4.5
BANDS = 4
OCCUPATION = 2.0
SPIN_LENGTHS_BOHR = np.array([5.0, 6.0, 7.0])
SPIN_GRID = (5, 7, 9)
# Each channel is mean + sum of amplitude * cos(2 pi (h x / a + k y / b + l z / c) + phase).
SPIN_CHANNELS = [
    {"mean": 0.08, "waves": [[0.03, [1, 0, 0], 0.4], [0.02, [0, 1, 1], 1.1]]},
    {"mean": 0.03, "waves": [[0.012, [0, 1, 0], 2.0], [0.008, [1, 0, -1], 0.3]]},
]
SPIN_STRIDE = 16


def _cell(positions: np.ndarray) -> gto.Cell:
    return gto.M(
        a=CELL_BOHR,
        atom=[("Si", position) for position in positions],
        unit="Bohr",
        basis="gth-szv",
        pseudo="gth-pbe",
        precision=1.0e-13,
        verbose=0,
    )


def _solve(positions: np.ndarray, density: np.ndarray | None = None) -> tuple[dict, np.ndarray]:
    """Return the converged energy terms and the density."""

    cell = _cell(positions)
    volume = abs(np.linalg.det(CELL_BOHR))
    count = int(np.prod(GRID))
    reciprocal = 2.0 * np.pi * np.linalg.inv(CELL_BOHR).T
    axes = [np.rint(np.fft.fftfreq(size) * size).astype(int) for size in GRID]
    miller = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    vectors = miller @ reciprocal
    squared = np.sum(vectors**2, axis=1)
    structure = np.exp(-1j * vectors @ positions.T).T
    local = -np.sum(structure * pp.get_vlocG(cell, vectors), axis=0) / volume
    local = np.fft.ifftn(local.reshape(GRID)).real * count
    coulomb = np.divide(4.0 * np.pi, squared, out=np.zeros_like(squared), where=squared > 1e-12)

    lanes = []
    for kpoint in KPOINTS @ reciprocal:
        shifted = vectors + kpoint
        kinetic = 0.5 * np.sum(shifted**2, axis=1)
        active = np.flatnonzero(kinetic <= CUTOFF_HARTREE)
        difference = miller[active][:, None] - miller[active][None]
        slots = tuple(np.moveaxis(difference, -1, 0) % np.array(GRID)[:, None, None])
        strengths, projectors = pp.get_gth_projG(cell, shifted[active])
        nonlocal_matrix = np.zeros((active.size, active.size), dtype=complex)
        for atom, (atom_strengths, atom_projectors) in enumerate(
            zip(strengths, projectors, strict=True)
        ):
            phase = structure[atom][active]
            for strength, magnetic in zip(atom_strengths, atom_projectors, strict=True):
                for channel in magnetic:
                    beta = phase * np.conj(np.array(channel))
                    nonlocal_matrix += beta.T @ strength @ beta.conj() / volume
        lanes.append((active, kinetic[active], slots, nonlocal_matrix))

    def functional(values: np.ndarray) -> tuple[float, np.ndarray]:
        transformed = np.fft.fftn(values).reshape(-1)
        gradient = [
            np.fft.ifftn((1j * vectors[:, axis] * transformed).reshape(GRID)).real
            for axis in range(3)
        ]
        inputs = np.array([values, *gradient]).reshape(4, -1)
        exchange, (v_density, v_gradient, *_), *_ = libxc.eval_xc("pbe,pbe", inputs, deriv=1)
        flux = [2.0 * v_gradient * component for component in inputs[1:]]
        divergence = sum(
            1j * vectors[:, axis] * np.fft.fftn(flux[axis].reshape(GRID)).reshape(-1)
            for axis in range(3)
        )
        potential = v_density.reshape(GRID) - np.fft.ifftn(divergence.reshape(GRID)).real
        return float(np.sum(exchange * inputs[0]) * volume / count), potential

    electrons = OCCUPATION * BANDS
    if density is None:
        density = np.full(GRID, electrons / volume)
    for _ in range(400):
        transformed = np.fft.fftn(density).reshape(-1) / count
        hartree = np.fft.ifftn((coulomb * transformed).reshape(GRID)).real * count
        exchange_energy, exchange_potential = functional(density)
        effective = np.fft.fftn(local + hartree + exchange_potential) / count
        updated = np.zeros(GRID)
        kinetic_energy = nonlocal_energy = 0.0
        eigenvalues = []
        for weight, (active, kinetic, slots, nonlocal_matrix) in zip(WEIGHTS, lanes, strict=True):
            matrix = np.diag(kinetic) + effective[slots] + nonlocal_matrix
            values, states = np.linalg.eigh(matrix)
            eigenvalues.append(values[:BANDS].tolist())
            for state in states[:, :BANDS].T:
                field = np.zeros(count, dtype=complex)
                field[active] = state
                orbital = np.fft.ifftn(field.reshape(GRID)) * count
                updated += OCCUPATION * weight * np.abs(orbital) ** 2 / volume
                kinetic_energy += OCCUPATION * weight * float(kinetic @ np.abs(state) ** 2)
                nonlocal_energy += (
                    OCCUPATION * weight * float((state.conj() @ nonlocal_matrix @ state).real)
                )
        residual = float(np.abs(updated - density).max())
        if residual < 1.0e-13:
            break
        density = density + 0.6 * (updated - density)
    else:
        raise RuntimeError(f"the reference SCF did not converge: {residual}")
    terms = {
        "kinetic": kinetic_energy,
        "local": float(np.sum(density * local) * volume / count),
        "nonlocal": nonlocal_energy,
        "hartree": 0.5 * volume * float(np.sum(coulomb * np.abs(transformed) ** 2)),
        "xc": exchange_energy,
        "ion_ewald": float(cell.ewald()),
    }
    terms["total"] = sum(terms.values())
    return {"terms": terms, "eigenvalues": eigenvalues}, density


def _forces(positions: np.ndarray, density: np.ndarray, step: float = 2.0e-3) -> np.ndarray:
    """Return fourth-order central differences of the total energy."""

    forces = np.zeros_like(positions)
    for index in np.ndindex(forces.shape):
        energies = {}
        for multiple in (-2, -1, 1, 2):
            moved = positions.copy()
            moved[index] += multiple * step
            energies[multiple] = _solve(moved, density)[0]["terms"]["total"]
        slope = 8.0 * (energies[1] - energies[-1]) - (energies[2] - energies[-2])
        forces[index] = -slope / (12.0 * step)
    return forces


def _spin_pbe() -> dict:
    """Return the spin-PBE energy and both potentials on a small grid."""

    fractional = np.stack(
        np.meshgrid(*[np.arange(size) / size for size in SPIN_GRID], indexing="ij"), axis=-1
    )
    axes = [np.rint(np.fft.fftfreq(size) * size) for size in SPIN_GRID]
    miller = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    vectors = np.moveaxis(2.0 * np.pi * miller / SPIN_LENGTHS_BOHR, -1, 0)
    volume_element = np.prod(SPIN_LENGTHS_BOHR) / np.prod(SPIN_GRID)

    inputs = []
    for channel in SPIN_CHANNELS:
        density = np.full(SPIN_GRID, channel["mean"])
        for amplitude, wave, phase in channel["waves"]:
            density += amplitude * np.cos(2.0 * np.pi * fractional @ np.array(wave) + phase)
        gradient = np.fft.ifftn(1j * vectors * np.fft.fftn(density), axes=(1, 2, 3)).real
        inputs.append(np.concatenate([density[None], gradient]).reshape(4, -1))
    exchange, (v_density, v_gradient, *_), *_ = libxc.eval_xc("pbe,pbe", inputs, spin=1, deriv=1)
    potentials = []
    # v_gradient holds the derivatives for up-up, up-down and down-down products.
    for own, (same, other) in enumerate(((0, 1), (1, 0))):
        flux = 2.0 * v_gradient[:, 2 * own] * inputs[same][1:]
        flux += v_gradient[:, 1] * inputs[other][1:]
        transformed = np.fft.fftn(flux.reshape(3, *SPIN_GRID), axes=(1, 2, 3))
        divergence = np.fft.ifftn(np.sum(1j * vectors * transformed, axis=0)).real
        potentials.append(v_density[:, own] - divergence.reshape(-1))
    density = inputs[0][0] + inputs[1][0]
    return {
        "lengths_bohr": SPIN_LENGTHS_BOHR.tolist(),
        "grid": list(SPIN_GRID),
        "channels": SPIN_CHANNELS,
        "energy_hartree": float(np.sum(exchange * density) * volume_element),
        "stride": SPIN_STRIDE,
        "potentials_hartree": [values[::SPIN_STRIDE].tolist() for values in potentials],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    positions = FRACTIONAL @ CELL_BOHR
    result, density = _solve(positions)
    report = {
        "evidence": "project-derived",
        "generator": "scripts/generate_pyscf_silicon_reference.py",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": "dense FP64 plane-wave SCF with PySCF GTH, libxc PBE and Ewald terms",
        "versions": {
            "pyscf": pyscf.__version__,
            "libxc": libxc.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "cell_bohr": CELL_BOHR.tolist(),
        "positions_bohr": positions.tolist(),
        "grid": list(GRID),
        "cutoff_hartree": CUTOFF_HARTREE,
        "reduced_kpoints": KPOINTS.tolist(),
        "weights": WEIGHTS.tolist(),
        "energy_hartree": result["terms"],
        "eigenvalues_hartree": result["eigenvalues"],
        "forces_hartree_per_bohr": _forces(positions, density).tolist(),
        "spin_pbe": _spin_pbe(),
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["energy_hartree"], indent=2), report["forces_hartree_per_bohr"])


if __name__ == "__main__":
    main()
