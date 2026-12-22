"""FP64 references for the RESP-1 charge coupling, written without the runtime code.

Lengths are in Angstrom, energies in kJ/mol and charges in elementary charges.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erfc

from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from mlx_atomistic.tensornet2 import TensorNet2Config, TensorNet2Weights

ROOT = Path(__file__).resolve().parents[2]
RESP1_DIR = ROOT / "results" / "models" / "aceff_2_resp_1" / "mlx-fp32"
ORACLE = ROOT / "tests" / "fixtures" / "mlip" / "aceff2-resp1-oracle.json"
# e^2 N_A / (4 pi epsilon_0) from the CODATA 2018 constants, in kJ/mol Angstrom.
COULOMB = 1389.3545764438198
EV = 96.48533212331002
# Gate R4: largest minus smallest value of the missing energy over the ten frames.
R4_SPREAD_LIMIT_KJ_MOL = 1.0


def load_resp1():
    """Return the RESP-1 config, MLX weights and the FP64 oracle inputs."""

    directory = Path(os.environ.get("MLX_ATOMISTIC_ACEFF2_RESP1_DIR", RESP1_DIR))
    if not directory.exists():
        pytest.skip(f"Converted AceFF-2-RESP-1 weights not found at {directory}")
    package = load_mlip_safetensors_package(directory)
    config = TensorNet2Config.from_mapping(package.config)
    weights = TensorNet2Weights.from_state_dict(package.weights, config)
    state = {name: np.asarray(value, dtype=np.float64) for name, value in package.weights.items()}
    return config, weights, package.config, state


def alanine_conformers() -> np.ndarray:
    """Return the five relaxed conformers that define the static charges."""

    fixture = json.loads(ORACLE.read_text())
    return np.array(fixture["alanine_dipeptide_relaxed_with_aceff2"]["positions_angstrom"])


def direct_potential(positions, box, solute, charges, alpha) -> np.ndarray:
    """Return the screened potential of all other atoms on each solute atom.

    Every other atom counts once, at its nearest image and without a cutoff.
    """

    others = np.setdiff1d(np.arange(len(positions)), solute)
    delta = positions[solute][:, None] - positions[others][None]
    delta -= box * np.round(delta / box)
    distance = np.sqrt(np.sum(delta**2, axis=-1))
    return COULOMB * np.sum(charges[others] * erfc(alpha * distance) / distance, axis=1)


def reciprocal_potential(positions, box, solute, charges, alpha) -> np.ndarray:
    """Return the Ewald reciprocal-space potential of all other atoms on the solute.

    This plain sum over lattice vectors is the part that the direct-space coupling
    leaves out. It is the ``erf(alpha r) / r`` part of every pair, near and far. It
    shares nothing with OpenMM or with the PME code of the runtime.
    """

    others = np.setdiff1d(np.arange(len(positions)), solute)
    # The first neglected term is smaller than exp(-32).
    limit = 2.0 * alpha * np.sqrt(32.0)
    counts = np.ceil(limit * box / (2.0 * np.pi)).astype(int)
    waves = [np.arange(-n, n + 1) for n in counts]
    phases = [
        np.exp(2.0j * np.pi / box[axis] * np.outer(positions[:, axis], waves[axis]))
        for axis in range(3)
    ]
    kx, ky, kz = (2.0 * np.pi / box[axis] * waves[axis] for axis in range(3))
    potential = np.zeros(len(solute))
    for a, wave in enumerate(kx):
        k2 = wave**2 + ky[:, None] ** 2 + kz[None] ** 2
        inside = (k2 > 0.0) & (k2 < limit**2)
        green = np.zeros_like(k2)
        green[inside] = np.exp(-k2[inside] / (4.0 * alpha**2)) / k2[inside]
        plane = phases[0][:, a]
        structure = np.einsum(
            "j,jb,jc->bc",
            charges[others] * plane[others],
            phases[1][others],
            phases[2][others],
            optimize=True,
        )
        local = np.einsum(
            "i,ib,ic,bc->i",
            plane[solute].conj(),
            phases[1][solute].conj(),
            phases[2][solute].conj(),
            green * structure,
            optimize=True,
        )
        potential += local.real
    return 4.0 * np.pi * COULOMB / np.prod(box) * potential


class OpenMMEwaldCoupling:
    """Full periodic Coulomb energy between solute charges and all other atoms.

    The energy is quadratic in the charges, so ``E(a + b) - E(a) - E(b)`` leaves only the
    coupling of ``a`` with ``b``. Self terms and pairs inside each group cancel. OpenMM
    evaluates each energy with Ewald summation on its FP64 Reference platform.
    """

    def __init__(self, box, solute, charges, *, tolerance: float = 1.0e-7) -> None:
        """Create one context for a fixed box and fixed charges of the other atoms."""

        import openmm as mm

        self.solute = np.asarray(solute)
        self.others = np.array(charges, dtype=np.float64)
        self.others[self.solute] = 0.0
        system = mm.System()
        self.force = mm.NonbondedForce()
        self.force.setNonbondedMethod(mm.NonbondedForce.Ewald)
        self.force.setCutoffDistance(1.2)
        self.force.setEwaldErrorTolerance(tolerance)
        for charge in self.others:
            system.addParticle(1.0)
            self.force.addParticle(charge, 0.1, 0.0)
        system.addForce(self.force)
        edges = np.diag(np.asarray(box, dtype=np.float64) * 0.1)
        system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*edge) for edge in edges))
        self.context = mm.Context(
            system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference")
        )

    def _energy(self, charges) -> float:
        for index, charge in enumerate(charges):
            self.force.setParticleParameters(index, charge, 0.1, 0.0)
        self.force.updateParametersInContext(self.context)
        state = self.context.getState(getEnergy=True)
        return state.getPotentialEnergy()._value

    def __call__(self, positions, solute_charges) -> list[float]:
        """Return the coupling energy of each row of ``solute_charges``."""

        self.context.setPositions(np.asarray(positions, dtype=np.float64) * 0.1)
        others = self._energy(self.others)
        coupling = []
        for row in np.atleast_2d(solute_charges):
            alone = np.zeros_like(self.others)
            alone[self.solute] = row
            both = self._energy(self.others + alone)
            coupling.append(both - self._energy(alone) - others)
        return coupling
