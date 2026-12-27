"""Equilibrium populations of a few distinct states from their free energies."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from mlx_atomistic import _admission
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

__all__ = ["StatePopulations", "compute_state_populations"]


@dataclass(frozen=True)
class StatePopulations:
    """Populations at one temperature. Both arrays are read-only and use float64.

    Attributes:
        temperature_k: Absolute temperature in K.
        log_probabilities: Natural logarithm of each population, in the order of the
            input. It stays finite when the population itself underflows to zero.
        probabilities: Population of each row in the order of the input. A row with
            several equivalent states holds the sum over all of them.
        reference_free_energy_kj_mol: Lowest free energy in the input.
        ensemble_free_energy_kj_mol: Free energy of all states together, relative to
            the reference. It is zero for a single state and negative otherwise.
    """

    temperature_k: float
    log_probabilities: np.ndarray
    probabilities: np.ndarray
    reference_free_energy_kj_mol: float
    ensemble_free_energy_kj_mol: float


def _count_rows(values: object, name: str) -> int:
    """Return the length of a vector without converting it."""

    if hasattr(values, "shape"):
        shape = tuple(values.shape)
    elif isinstance(values, Sequence) and all(
        isinstance(item, (int, float, complex)) or getattr(item, "shape", None) == ()
        for item in values
    ):
        # NumPy turns a truth value among numbers into 0 or 1.
        if any(isinstance(item, (bool, np.bool_)) for item in values):
            raise TypeError(f"{name} must not contain truth values")
        shape = (len(values),)
    else:
        shape = ()
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError(f"{name} must be one-dimensional with at least one number")
    return int(shape[0])


def compute_state_populations(
    free_energies_kj_mol: Sequence[float] | np.ndarray,
    temperature_k: float,
    *,
    multiplicities: Sequence[int] | np.ndarray,
) -> StatePopulations:
    """Calculate equilibrium populations from the free energy of each state.

    A row with free energy ``F`` and multiplicity ``g`` has the weight
    ``g * exp(-(F - min(F)) / (R T))``. The population is its share of the sum of all
    weights. For n-butane with one trans well and two equivalent gauche wells that lie
    0.598 kcal/mol higher::

        populations = compute_state_populations(
            [0.0, 0.598 * 4.184], 298.15, multiplicities=[1, 2]
        )
        trans, both_gauche = populations.probabilities

    **Free energies.** Each one belongs to a single well. All of them need the same
    temperature, standard state and energy zero. Include what is not equal between the
    wells, such as their vibrations and their rotation. The function adds nothing.

    **Multiplicities.** Count distinct states with the same free energy, such as mirror
    images. The number is not the rotational symmetry number, which divides the partition
    function of a single well and belongs in ``F``. A free energy that already covers
    several wells, for example from a torsional spectrum over the full turn, must not be
    multiplied again. Listing equivalent wells as separate rows gives the same populations.

    **Averages.** ``log_probabilities`` can serve as ``log_weights`` for one value per row,
    as in `average_karplus_coupling`. If a row stands for several wells, its value has to be
    the average over them. Wells with the same free energy can still have different values,
    such as torsion angles of opposite sign.

    The populations describe equilibrium between the supplied states. They do not follow
    from counted frames, correct no sampling and carry no uncertainty.

    Args:
        free_energies_kj_mol: Finite free energy of one well for each row in kJ/mol.
        temperature_k: Absolute temperature in K, larger than zero.
        multiplicities: Number of equivalent wells for each row, as integers of at least 1.

    Returns:
        The populations with their logarithms, the reference and the ensemble free energy.

    Raises:
        TypeError: If a value has the wrong type. Multiplicities must be integers.
        ValueError: If the inputs are empty, not one-dimensional or of different lengths, a
            value is out of range or not finite, or a logarithm exceeds the range of float64.
        MemoryError: If the shared memory budget refuses the workspace.
    """

    if isinstance(temperature_k, (bool, np.bool_)) or not isinstance(
        temperature_k, (int, float, np.integer, np.floating)
    ):
        raise TypeError("temperature_k must be a real number")
    temperature = float(temperature_k)
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature_k must be finite and positive, got {temperature:g}")
    n_rows = _count_rows(free_energies_kj_mol, "free_energies_kj_mol")
    if _count_rows(multiplicities, "multiplicities") != n_rows:
        raise ValueError("multiplicities must have one value for each free energy")
    # Both inputs, their logarithms, the two results and the terms of the sum.
    _admission.admit(additional_bytes=48 * n_rows + 65_536)

    energies, counts = np.asarray(free_energies_kj_mol), np.asarray(multiplicities)
    if energies.dtype.kind not in "iuf":
        raise TypeError("free_energies_kj_mol must contain real numbers")
    if counts.dtype.kind not in "iu":
        raise TypeError("multiplicities must contain integers")
    if np.min(counts) < 1:
        raise ValueError("multiplicities must be at least 1")
    energies = np.asarray(energies, dtype=np.float64)
    reference = float(np.min(energies))
    if not (math.isfinite(reference) and math.isfinite(float(np.max(energies)))):
        raise ValueError("free_energies_kj_mol must contain only finite values")

    thermal = BOLTZMANN_CONSTANT_KJ_MOL_K * temperature
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        logs = np.log(np.asarray(counts, dtype=np.float64))
        logs -= (energies - reference) / thermal
        # The heaviest row is taken out of the sum. Its logarithm then keeps its digits when
        # all other rows are rare.
        heaviest = int(np.argmax(logs))
        peak = float(logs[heaviest])
        logs -= peak
        others = np.exp(logs)
        others[heaviest] = 0.0
        log_sum = math.log1p(float(np.sum(others)))
        logs -= log_sum
        probabilities = np.exp(logs, out=others)
    ensemble = 0.0 - thermal * (peak + log_sum)
    if not (math.isfinite(float(np.min(logs))) and math.isfinite(ensemble)):
        raise ValueError("the populations exceed the range of float64")
    for array in (logs, probabilities):
        array.setflags(write=False)
    return StatePopulations(
        temperature_k=temperature,
        log_probabilities=logs,
        probabilities=probabilities,
        reference_free_energy_kj_mol=reference,
        ensemble_free_energy_kj_mol=ensemble,
    )
