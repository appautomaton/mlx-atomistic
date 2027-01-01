"""Frozen limits of the MACE verification gates.

These values were set before the first run of any MACE code. Do not change one after its gate has
run. A missed limit is reported as a miss.
"""

# Gate 1, FP64 on the CPU. Changes of the description must not change the result.
G1_SYMMETRY_RELATIVE = 1e-10  # rotation, inversion, translation, permutation
G1_FORCE_DIFFERENCE = 1e-7  # eV/Angstrom, against central differences
G1_CUTOFF_OFFSET = 1e-6  # Angstrom on both sides of the cutoff
G1_CUTOFF_JUMP = 1e-10  # energy in eV, force in eV/Angstrom, force slope in eV/Angstrom^2
G1_ADDITIVITY_PER_ATOM = 1e-10  # eV/atom, supercells and distant molecules
# Independent invariant products of one to three densities up to degree 3, from characters.
G1_PRODUCT_COUNTS = {1: 1, 2: 4, 3: 8}

# Gate 2, every operator in FP64 against a separate NumPy version with plain loops.
G2_OPERATOR_RELATIVE = 1e-12

# Gate 4, FP32 on Metal against FP64 on the CPU, and the kernel route against the plain route.
G4_ENERGY_PER_ATOM = 1e-5  # eV/atom
G4_FORCE = 5e-5  # eV/Angstrom, any component
# Bound for the cases that tests/test_mace_metal.py lists as misses of the energy limit. It came
# after their first run and only keeps the miss from growing.
G4_LISTED_ENERGY_PER_ATOM = 3e-5  # eV/atom

# A published standard MACE and its conversion to our parameters, energies and forces in FP64.
CONVERSION_RELATIVE = 1e-10

# Messages of higher degree, set before the first run of their tests.
# Root mean square of a message for one output degree at the start, against the published recipe,
# as a factor in both directions.
START_SIZE_FACTOR = 2.0
# Relative change of the energy of a chain of four atoms with its torsion angle. Scalar messages
# cannot see that angle, so their value is the limit of gate 1. Others must see it.
TORSION_SEEN_RELATIVE = 1e-4

# Nonlinear interactions, set before the first run of their tests.
# Root mean square of the features of each degree in a new model, for a disordered crystal.
START_FEATURE_RANGE = (0.01, 10.0)


def check(label, value, limit):
    """Print a measured value, which ``pytest -s`` shows, and compare it with its limit."""
    print(f"\n  {label}: {float(value):.1e} (limit {limit:.0e})", end="")
    assert value <= limit, label
