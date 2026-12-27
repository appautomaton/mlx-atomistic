# Real Molecular Mechanics Core

This page covers the system-level molecular mechanics layer: typed systems,
force-field parameter assignment, combined nonbonded and bonded kernels,
constraints, ensembles, I/O, and ecosystem bridges.

## Systems and Parameters

`MMSystem` stores molecular state:

```text
symbols, atom_names, atom_types
masses, charges
positions, velocities
topology, optional cell
```

`ForceField` assigns parameters from atom types:

- `AtomType`
- `NonbondedParameter`
- `BondParameter`
- `AngleParameter`
- `DihedralParameter`

Bond parameters match atom-type pairs without order sensitivity. Angle and
dihedral parameters match forward or reverse type tuples. Missing parameters
raise errors naming the atom indices and type tuples.

## Force Terms and Periodic Geometry

`NonbondedPotential` combines Lennard-Jones and direct or PME Coulomb terms in
one evaluation path. It supports:

- per-atom `σ`, `ε`, and charge
- Lorentz-Berthelot mixing and CHARMM NBFIX overrides
- Long-range LJ correction for PME, including type-pair NBFIX overrides. Atom-pair
  overrides are refused with this correction
- topology exclusions and explicit nonbonded exceptions
- independent LJ and Coulomb 1-4 scaling
- switching functions, cutoffs, and order-2, order-4, or order-5 PME
- orthorhombic and full-rank triclinic `Cell` minimum-image geometry (with
  exact MLX gradients through `Cell.matrix` for stress and cell optimization)

`Cell.minimum_image`, the `periodic_cell_list` neighbor backend and the link
atoms of QM/MM find the shortest image whichever vectors describe the lattice.
The `float64` PME reference path still searches only the cells next to the
declared vectors. It always finds distances below half of the smallest value in
`Cell.perpendicular_heights`, so keep cutoffs below that or use a cell without a
long tilt.

Bonded and specialized force terms compose alongside `NonbondedPotential`:
harmonic bonds and angles, periodic and Ryckaert-Bellemans torsions, harmonic
impropers, CHARMM Urey-Bradley and bicubic spline CMAP terms, positional
restraints, virtual sites (`VirtualSiteManager`, including TIP4P-Ew M-sites),
implicit GBSA/OBC solvent, and symbolic `CustomForcePotential` expressions.

A `PositionalRestraintPotential` evaluated with a cell holds each atom to the
nearest image of its reference. Wrapping an atom or its reference therefore does
not change the energy or force. Earlier versions ignored the cell, and an atom
that wrapped across a face was pulled by a full cell length. Results change only
for runs in which a restrained atom and its reference were in different images.
Such a checkpoint can store the old force. Resuming it evaluates the force once
from the saved coordinates and then continues as usual. All other checkpoints
reuse their stored force. The steps before the save still contain the false pull,
so repeat the restrained stage if you need its trajectory. Calls without a cell
use absolute positions, for a spring fixed in the laboratory frame.

MD diagnostics record combined nonbonded components as:

```text
nonbonded.lj
nonbonded.coulomb
```

On Apple Silicon, eligible prepared PME runs automatically use the 32-atom Metal
interaction engine (`mlx_interaction32`). See
[when a run uses it](./metal-interaction-engine.md#when-a-run-uses-this-engine)
for the conditions and fallbacks.

## Constraints and Ensembles

`DistanceConstraints`, `SettleWaterConstraints`, and `CompositeConstraints`
enforce rigid bonds and rigid water geometry with iterative position and
velocity projection and a three-step Newton SETTLE solve for O-H-H water
triangles. Dense `constraint_max_error` diagnostics track residuals on every
step.

Available integrators and ensembles:

- `simulate_nve(...)` for microcanonical dynamics and energy-drift verification
- `simulate_nvt(...)` with `LangevinThermostat` or `NoseHooverThermostat`
- `simulate_npt(...)` with `MonteCarloBarostat` or `CRescaleBarostat`
  (Bernetti-Bussi stochastic cell rescaling) for isotropic, anisotropic, and
  membrane-mode constant-pressure sampling with full `3 x 3` analytic PME and
  nonbonded virials on both orthorhombic and triclinic cells
- Born-Oppenheimer MD by passing `mlx_atomistic.bomd.PeriodicDFTForceTerm` as
  a `ForceTerm` into `simulate_nve(...)` or `simulate_nvt(...)`

## I/O and Ecosystem Bridges

Native structure and trajectory helpers include:

- `read_xyz(...)` and `write_xyz(...)` for quick coordinate interchange
- `save_npz_trajectory(...)`, `load_npz_trajectory(...)`, and
  `restart_state_from_trajectory(...)` for full-fidelity native trajectories
  and checkpoints
- `.dcd` and `.xtc` trajectory export alongside optional MDAnalysis and
  MDTraj adapters (`mlx_atomistic.trajectory_adapters`) and streaming `.dcd`
  output
- Optional ASE and Phonopy bridges in `mlx_atomistic.ase` (`atoms_from_ase`,
  `atoms_to_ase`, `trajectory_record_to_ase`, `MLXCalculator`, and
  `evaluate_phonopy_supercells`)

## Examples

Programmatic examples include:

- water-like constrained molecule
- butane-like torsion system
- small ionic cluster
- mixed typed LJ fluid

The notebook `notebooks/workflows/01-md-molecular-mechanics.ipynb` walks
through system construction, force-field assignment, constraints, trajectory
diagnostics, and energy decomposition.

## Remaining Boundaries

Current boundaries still outside production certification:

- accelerated GPU Interaction32 and tile-kernel paths remain orthorhombic-only
  (triclinic PME runs on validated minimum-image cell-list and full FFT paths)
- broad multi-nanosecond NPT equilibrium certification beyond validated water
  and DHFR gates
- unrestricted AMBER, CHARMM, and GROMACS force-field coverage beyond the
  accepted fail-closed native importer subsets
- polarizable and Drude force fields
