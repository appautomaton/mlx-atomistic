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

# Gates P7 to P9 were frozen before the first PET run on Metal. They need MLX_ENABLE_TF32=0.
# A CPU pilot chose the time steps of P8 and the sample size of P9. The limits of P8 come from
# the plan, which is older than the pilot.

# Gate P7, MLX model in FP32 on Metal. The P4 comparisons repeat at the P4 limits. A larger
# array width and a larger skin must give the same result at the P4 limits. Repeated calls
# with the same input must agree within one tenth of the P4 limits.
P7_WIDE_CAPACITY = 96
P7_WIDE_SKIN = 1.5  # Angstrom
P7_REPEATS = 5
P7_REPEAT_ENERGY_PER_ATOM = 2e-6  # eV/atom, for each single atom
P7_REPEAT_FORCE = 2e-4  # eV/Angstrom
P7_REPEAT_STRESS = 2e-5  # eV/Angstrom^3

# Gate P8, NVE of 64 silicon atoms on Metal in polished mode. Velocities for 600 K on the
# perfect lattice give about 300 K. The pilot runs P8_PILOT_STEPS at the longer time step from
# there and must finish in P8_PILOT_SECONDS. Both runs start from its last frame. Its second
# half sets their length and nothing else: the largest whole number of ps that fits in
# P8_RUN_SECONDS for both runs together, at most P8_PICOSECONDS[1]. If it is below
# P8_PICOSECONDS[0], the gate gives no verdict.
P8_LATTICE_CONSTANT = 5.431  # Angstrom
P8_VELOCITY_TEMPERATURE = 600.0  # K
P8_SEED = 20261222
P8_TIME_STEPS = (0.002, 0.001)  # ps
P8_SAMPLE_PERIOD = 0.008  # ps
P8_PILOT_STEPS = 500
P8_PILOT_SECONDS = 60.0
P8_RUN_SECONDS = 180.0
P8_PICOSECONDS = (4, 10)
# A line is fitted to the total energy, summed in FP64. The standard error of its slope comes
# from the scatter of the block averages. The bound is the size of the slope plus the two-sided
# 95% Student factor times this error. It must hold for both time steps. The ratio is the root
# mean square around the line at the longer time step divided by that at the shorter one.
P8_BLOCKS = 20
P8_DRIFT_BOUND_PER_ATOM = 0.005  # kJ/mol/ps
P8_FLUCTUATION_RATIO = (3.0, 4.5)

# Gate P9, comparison with DFT on Metal in upstream mode. The sample is the first
# P9_XS_SAMPLE entries of numpy.random.default_rng(P9_SEED).permutation(P9_STRUCTURES), where an
# entry is the position of a structure in the file. The energy error is the absolute error of
# atomization_energy divided by the number of atoms, averaged over structures. The force error
# is the absolute error averaged over all components of all atoms. The 95% intervals are
# percentiles of a bootstrap over structures. For XS this gate only reports.
P9_FILE_BYTES = 80_618_275
P9_FILE_SHA256 = "586ca0d2cf7fa4a3d74b25c0835b5c3a4c10584d499ba9cf453e21e99c1122d1"
P9_STRUCTURES = 23_671
P9_SEED = 20261222
P9_XS_SAMPLE = 6_000
P9_RESAMPLES = 2_000
P9_XS_PUBLISHED = (15.01, 71.64)  # meV/atom, meV/Angstrom, arXiv 2603.02089 v3, Table IV

# Gates of S and M. This part was frozen before any trained S or M parameter was read. Timing
# pilots with random weights chose the number of directions, the P8 plan and the P9 samples.
# Gates P0, P3, P5 and P6 keep the limits above. PET now avoids TF32 itself, so the Metal gates
# of all sizes run with and without MLX_ENABLE_TF32=0.
S, M = "pet-mad-s-v1.6.0", "pet-mad-m-v1.6.0"

# Gate P0. The numbers come from the metadata of the two files.
P0_GROUPS = {
    S: {
        "energy": (110, 99_994_432),
        "direct": (24, 3_702_880),
        "uncertainty": (12, 9_699_340),
        "scale": (14, 17_284),
    },
    M: {
        "energy": (167, 426_213_184),
        "direct": (24, 8_306_784),
        "uncertainty": (12, 19_267_596),
        "scale": (14, 17_284),
    },
}
P0_FP32_VALUES = {S: 24_998_402, M: 106_553_090}

# Gates P3 and P6. No upstream values exist for S and M, so the oracle is the reference. It
# gives every single atom energy, and derivatives along random directions with entries of plus
# or minus one instead of every component. A direction moves all atoms or strains the cell. Its
# error is the error of the sum of all components with these signs, at the P3 limits.
DIRECTIONS = 4
DIRECTION_SEED = 20261222

# Gates P4 and P7. The reference is the MLX model in FP64 on the CPU, which P3 checks. Order of
# the limits: eV/atom, eV/Angstrom, eV/Angstrom^3. Repeated calls on Metal must agree within one
# tenth of them, and the energy limit then holds for each single atom.
FP32_LIMITS = {S: (2e-5, 2e-3, 2e-4), M: (5e-5, 3e-3, 3e-4)}

# Gate P8. The method, the start, the drift bound and the ratio are the same as for XS. The
# time steps are longer, because one step costs more. The pilot covers the same time as for XS.
P8_SIZES_TIME_STEPS = (0.004, 0.002)  # ps
P8_SIZES_PILOT_STEPS = 250
P8_SIZES_RUN_SECONDS = 220.0
P8_SIZES_PICOSECONDS = (2, 10)
P8_SIZES_BLOCKS = 10

# Gate P9 is required for S and M. The published force error must lie inside the 95% interval of
# the sample, and half the width of this interval must be at most P9_HALF_WIDTH times the
# published value. A wider interval gives no verdict. The energy error is only reported. The
# samples start at the same place of the same permutation as for XS.
P9_SAMPLE = {S: 4_000, M: 1_500}
P9_PUBLISHED = {S: (9.62, 41.65), M: (8.10, 29.73)}  # meV/atom, meV/Angstrom, same table
P9_HALF_WIDTH = 0.10
