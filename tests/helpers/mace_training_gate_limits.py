"""Frozen limits of the MACE training gates, set before the first run like the other limits."""

# Gate 3 and stage 0, parameter gradient of v . grad_x E against a central difference of
# grad_theta E along v.
G3_SECOND_DERIVATIVE_RELATIVE = 1e-6

# Gate 4, FP32 on Metal against FP64 on the CPU, for the gradient of a loss on energy and forces.
G4_PARAMETER_GRADIENT_RELATIVE = 1e-3  # for each tensor

# Gate 5, training.
G5_LEAST_SQUARES_EXCESS = 0.01  # relative to the exact minimum, which is also a lower bound
G5_RECOVERY_FACTOR = 1000.0  # reduction of the loss after a perturbation of 1 %
G5_PERTURBATION = 0.01
G5_RESTART_STEPS = 200

# Force error on frames of a trajectory that was not used, relative to the root mean square force.
G5_PAIR_FORCE_RELATIVE = 0.05
G5_TRIPLET_FORCE_RELATIVE = 0.10
# A model with one density per product sees no angles. It must fail on the three-body data.
G5_BLIND_FORCE_RELATIVE = 0.20

# Gate 6, short constant-energy run. The limit is the one of PET gate P8.
G6_DRIFT_BOUND_PER_ATOM = 0.005  # kJ/mol/ps
