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
