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
# Contraction orders that use matrix products. NumPy picks a much slower order by itself.
STRUCTURE_ORDER = ["einsum_path", (0, 1), (0, 2), (0, 1)]
POTENTIAL_ORDER = ["einsum_path", (2, 3), (1, 2), (0, 1)]
# Gate R4 with the reciprocal part, set before its first run. The energy limit holds for
# the FP32 term itself. The force limit is the one of gate R3.
R4_RESIDUAL_LIMIT_KJ_MOL = 1.0e-4
R4_FORCE_LIMIT_EV_ANGSTROM = 5.0e-4
# Each alpha may miss the full Ewald energy by the limit above, in either direction.
R4_ALPHA_LIMIT_KJ_MOL = 2.0e-4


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


def structure_factors(points, charges, box, alpha, cutoff=None):
    """Return the weighted Ewald structure factor of point charges.

    The sum covers the full sphere of lattice vectors, so no symmetry factor enters. It
    shares nothing with OpenMM or with the PME code of the runtime. Without ``cutoff`` the
    first neglected Gaussian weight is smaller than exp(-32).

    Returns:
        The three axes of the lattice and the complex values on it.
    """

    cutoff = 2.0 * alpha * np.sqrt(32.0) if cutoff is None else cutoff
    axes = []
    for edge in box:
        count = int(np.ceil(cutoff * edge / (2.0 * np.pi)))
        axes.append(2.0 * np.pi / edge * np.arange(-count, count + 1))
    k2 = axes[0][:, None, None] ** 2 + axes[1][:, None] ** 2 + axes[2] ** 2
    inside = (k2 > 0.0) & (k2 < cutoff**2)
    green = np.zeros_like(k2)
    green[inside] = np.exp(-k2[inside] / (4.0 * alpha**2)) / k2[inside]
    x, y, z = (np.exp(1.0j * np.outer(points[:, i], axis)) for i, axis in enumerate(axes))
    values = np.einsum("j,ja,jb,jc->abc", charges, x, y, z, optimize=STRUCTURE_ORDER)
    return axes, 4.0 * np.pi * COULOMB / np.prod(box) * green * values


def potential_at(points, structure) -> np.ndarray:
    """Return the potential of a weighted structure factor at each point."""

    axes, values = structure
    x, y, z = (np.exp(-1.0j * np.outer(points[:, i], axis)) for i, axis in enumerate(axes))
    return np.einsum("ia,ib,ic,abc->i", x, y, z, values, optimize=POTENTIAL_ORDER).real


def reciprocal_potential(positions, box, solute, charges, alpha, cutoff=None) -> np.ndarray:
    """Return the Ewald reciprocal-space potential of all other atoms on the solute.

    This is the ``erf(alpha r) / r`` part of every pair, near and far, which the
    direct-space coupling leaves out.
    """

    others = np.setdiff1d(np.arange(len(positions)), solute)
    structure = structure_factors(positions[others], charges[others], box, alpha, cutoff)
    return potential_at(positions[solute], structure)


class OpenMMEwaldCoupling:
    """Full periodic Coulomb energy between solute charges and all other atoms.

    The energy is quadratic in the charges, so ``E(a + b) - E(a) - E(b)`` leaves only the
    coupling of ``a`` with ``b``. Self terms and pairs inside each group cancel. OpenMM
    evaluates each energy with Ewald summation on its FP64 Reference platform.
    """

    def __init__(self, box, solute, charges, *, tolerance: float = 1.0e-7) -> None:
        """Create one context for a fixed box and fixed charges of the other atoms."""

        mm = pytest.importorskip("openmm")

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

    def _evaluate(self, charges) -> tuple[float, np.ndarray]:
        for index, charge in enumerate(charges):
            self.force.setParticleParameters(index, charge, 0.1, 0.0)
        self.force.updateParametersInContext(self.context)
        state = self.context.getState(getEnergy=True, getForces=True)
        # Forces come in kJ/mol/nm.
        forces = np.array(state.getForces(asNumpy=True)._value)
        return state.getPotentialEnergy()._value, 0.1 * forces

    def __call__(self, positions, solute_charges) -> tuple[np.ndarray, np.ndarray]:
        """Return the coupling energy and forces for each row of ``solute_charges``.

        The forces have shape ``(rows, N, 3)`` and hold the charges fixed.
        """

        self.context.setPositions(np.asarray(positions, dtype=np.float64) * 0.1)
        others = self._evaluate(self.others)
        energies, forces = [], []
        for row in np.atleast_2d(solute_charges):
            alone = np.zeros_like(self.others)
            alone[self.solute] = row
            both, single = self._evaluate(self.others + alone), self._evaluate(alone)
            energies.append(both[0] - single[0] - others[0])
            forces.append(both[1] - single[1] - others[1])
        return np.array(energies), np.array(forces)
