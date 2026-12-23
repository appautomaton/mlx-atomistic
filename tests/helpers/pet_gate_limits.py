"""Frozen limits of the PET verification gates.

These values were set before the first run with trained weights. Do not change one after
its gate has run. If a gate misses its limit, the port stops there.
"""

# Every gate stops itself after this time and then gives no verdict.
GATE_SECONDS = 300.0

# Gate P0, pinned checkpoint. Every check is exact: file size, SHA-256, settings, tensor
# names, shapes and types. Two conversions must give identical bytes. Each entry is the
# tensor count and the byte total of one group in pet-mad-xs-v1.6.0.
P0_XS_GROUPS = {
    "energy": (78, 17_018_688),
    "direct": (24, 933_984),
    "uncertainty": (12, 3_276_812),
    "scale": (14, 17_284),
}
P0_XS_FP32_VALUES = 4_254_466

# Gate P2, NumPy FP64 oracle in upstream mode against the pet-jax reference values. Each
# limit applies to the largest absolute error of any component in any structure.
P2_STRUCTURES = 12
P2_FORCE_VECTORS = 284
P2_STRESS_TENSORS = 8
P2_ENERGY_PER_ATOM = 1e-9  # eV/atom
P2_FORCE = 1e-8  # eV/Angstrom
P2_STRESS = 1e-9  # eV/Angstrom^3

# Gates P3 to P6 were frozen before any MLX model code existed.

# Gate P3, MLX model in FP64 on the CPU against the oracle in both modes and against the
# pet-jax values. Same rule as P2. The energy limit also holds for each single atom.
P3_ENERGY_PER_ATOM = 1e-9  # eV/atom
P3_FORCE = 1e-8  # eV/Angstrom
P3_STRESS = 1e-9  # eV/Angstrom^3

# Gate P4, MLX model in FP32 on the CPU against the pet-jax values, and against the
# pet-kokkos values, which also hold single-atom energies and all nine stress components.
P4_ENERGY_PER_ATOM = 2e-5  # eV/atom, also for each single atom of the pet-kokkos values
P4_FORCE = 2e-3  # eV/Angstrom
P4_STRESS = 2e-4  # eV/Angstrom^3

# Gate P5, FP64 polished mode against central differences with two steps. The combination
# (4 D(half) - D(full)) / 3 removes the leading error of both. The relative error is the
# largest error of any component divided by the largest component of the same tensor.
P5_FORCE_STEPS = (1e-3, 5e-4)  # Angstrom
P5_STRAIN_STEPS = (2.5e-4, 1.25e-4)
P5_RELATIVE = 1e-6

# Gate P6, FP64 polished mode. Changes of the description must not change the result.
# Rotated and inverted systems are compared with the oracle at the P3 limits.
P6_ENERGY_PER_ATOM = 1e-10  # eV/atom
P6_FORCE = 1e-9  # eV/Angstrom, also for the net force

# Gates P5 and P6 repeated through the ASE and MD interfaces, with the limits above. Both
# interfaces store positions and cells in FP32. The structures lie on this grid and the steps
# are powers of two, so FP32 holds every position and cell exactly. The virial and the stress
# are also compared with the oracle at the P3 limits.
INTERFACE_GRID = 2.0**-8  # Angstrom
INTERFACE_FORCE_STEPS = (2.0**-10, 2.0**-11)  # Angstrom
INTERFACE_STRAIN_STEPS = (2.0**-12, 2.0**-13)
