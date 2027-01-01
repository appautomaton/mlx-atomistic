# DFT SCF Core

This page describes the self-consistent field (SCF) building blocks shared
across the legacy `DFTSystem`/`run_scf` prototype and the periodic
`PeriodicDFTSystem`/`run_periodic_scf` plane-wave runtime.

For full periodic materials workflows (GTH and scalar norm-conserving UPF
pseudopotentials, collinear spin, Fermi-Dirac smearing, analytic stress,
variable-cell relaxation, frozen-density bands, DOS, band unfolding, and
finite-displacement phonons), see [DFT production core](./dft-production-core.md).

## Exchange-Correlation

In Kohn-Sham DFT, auxiliary orbitals generate the electron density `ρ(r)` and
an exchange-correlation functional approximates the remaining many-electron
interaction.

The package provides two tiers:

- **Legacy and diagnostic functionals:** `DiracExchange`, `LDACorrelationPZ81`,
  `LDACorrelationPW92`, `LDAExchangeCorrelation`, and `PBEExchangeCorrelation`
  (a PBE gradient form paired with PZ81 uniform correlation).
- **Periodic production functionals:** `ProductionPBEExchangeCorrelation`
  (PBE-PW92) and `ProductionSpinPBEExchangeCorrelation` (collinear spin-PBE).

Each functional returns an energy density, total energy, and real-space
potential `v_xc`.

## SCF Mixing

Direct density replacement between SCF steps often oscillates, so both SCF
loops support two mixers:

- `LinearMixer`: conservative damping controlled by `mixing_beta`.
- `PulayDIISMixer`: residual-history extrapolation for faster convergence.

`SCFResult` and `PeriodicSCFResult` record density residual, energy delta,
convergence status, cycle count, per-term energy decomposition, and phase
timings.

## Restartable State and Warm Starts

Both `run_scf(...)` and `run_periodic_scf(...)` accept `initial_density` and
initial orbital coefficients (`initial_orbitals` or `initial_coefficients`). A
supplied starting density is renormalized to the target electron count before
the first cycle so continuation never drifts total charge.

A collinear spin calculation splits `initial_density` with one ratio for the
whole grid. Pass `initial_spin_densities=(up, down)` to `run_periodic_scf(...)`
instead to keep the shape of the spin polarization, for example from the
`spin_channels` of a converged result at a nearby geometry. A fixed
magnetization scales each channel to its electron count. An unconstrained
calculation keeps the ratio between the channels and scales their sum.
Antiparallel moments with zero net magnetization need this argument, because
one ratio starts them without spin polarization.

On the periodic path, geometry relaxation (`optimize_periodic_geometry`),
variable-cell relaxation (`optimize_periodic_cell`), the optional ASE bridge
(`mlx_atomistic.ase.MLXCalculator.from_periodic_dft`), and Born-Oppenheimer MD
(`mlx_atomistic.bomd.PeriodicDFTForceTerm`) reuse converged densities and
orbital continuation coefficients across steps. `PeriodicDFTForceTerm` adds
clamped, renormalized step-to-step density extrapolation to cut SCF iterations
during MD trajectories. With collinear spin it extrapolates the up and down
densities separately. Its first step still uses one ratio, so an MD run at zero
net magnetization stays without spin polarization.

A failed or interrupted evaluation of `PeriodicDFTForceTerm` keeps the last
result, its warm start and `scf_history`, even if the new geometry would have
reset them. The old densities, orbitals and projectors therefore stay in memory
until the new result is complete. After a large jump or a change of the cell or
atom count, the shared memory budget can thus refuse the new SCF with a
`MemoryError`, and `reset_history()` frees the old result. Repeating a small
step that failed starts from the same density again. Call `reset_history()`
first to start it without a warm start. The term reads positions on the host, so
MD evaluates it outside `mx.compile` even with `compile_force_evaluator=True`.

`energy(...)` and `potential_energy(...)` of this term run the SCF only. The
first query for forces at the same geometry uses that SCF result and runs no
second SCF. If the forces fail, the energy stays valid and the next query tries
them again. A k-point mesh reduced by point-group symmetry is refused for every
query, because its energy is wrong once an atom leaves its symmetric site.

### Host Memory Pressure During a Run

Periodic SCF reserves its estimated peak before the first iteration. Other
programs can still use up host memory later. After an accepted iteration,
`run_periodic_scf(...)` rechecks host pressure if more iterations remain and
at least a second has passed since the last check. A successful refresh
requests no additional memory and evaluates no arrays. A converged, paused
or final iteration returns its result without another check.

A refusal raises `PeriodicSCFAdmissionError`, a `MemoryError`, before the next
iteration starts. Its `continuation` holds the density, orbitals and mixing
history of the last accepted iteration without copying them. Free memory, then
continue in the same process with the same inputs.

```python
from mlx_atomistic.dft import PeriodicSCFAdmissionError, run_periodic_scf

saved = None
try:
    result = run_periodic_scf(**inputs)
except PeriodicSCFAdmissionError as error:
    saved = error.continuation
    if saved is None:
        raise

# After other work has released memory:
if saved is not None:
    result = run_periodic_scf(**inputs, continue_from=saved)
```

Pass a starting guess only to the first call. Keep the calculation inputs
unchanged throughout the solve, including during observer callbacks. The
identity check compares the inputs at entry and handoff. It cannot detect
an edit that was undone in between. Keep the handle alone after a refusal
so the exception traceback can release caller data. The continued run
reserves its own workspace, so it can also be refused. The handle stays valid.
Nothing is written to disk, and the state ends with the process.

`continuation` is `None` for a custom functional, for the fixed plane-wave
bases inside variable-cell work and for `run_periodic_scf_checkpointed(...)`.
It is also `None` if the handle would exceed `continuation_max_array_bytes`, if
the input identities differ, or if an input has no stable identity, such as
a NumPy float32 scalar in a GTH parameter.
Relaxation, phonon and MD drivers pass the error on, and the last accepted
step of a relaxation survives only in its own checkpoint. A check can happen
only between complete SCF iterations over every k-point and spin channel, so
a long iteration delays the response.

## Forces and Stress

- On the legacy Gamma-point path, `local_pseudopotential_forces(...)` computes
  diagnostic Hellmann-Feynman forces on Gaussian centers, and
  `finite_difference_stress(...)` provides an orthorhombic teaching oracle.
  Both DFT paths take compression as positive. Hydrostatic pressure is the
  mean of the three diagonal stresses, equal to `-dE/dV` under uniform
  scaling. Earlier versions of the Gamma-point diagnostic negated the mean
  a second time. For old records, recover pressure from the stored diagonal.
- On the periodic plane-wave path, `periodic_scf_forces(...)` evaluates
  analytic local, nonlocal, and Ewald forces for both GTH and scalar
  norm-conserving UPF systems, including Fermi-Dirac occupations and collinear
  spin. `periodic_analytic_stress(...)` and
  `periodic_finite_difference_stress(...)` evaluate symmetric stress tensors
  for unpolarized GTH and scalar norm-conserving UPF systems without
  point-group mesh reduction, and on CPU or Metal for fixed-magnetization
  collinear spin GTH and scalar norm-conserving UPF systems (with or without
  nonlinear core correction) with fixed integer occupations as documented in
  [DFT Periodic Collinear Spin](./dft-periodic-spin.md). Analytic stress
  requires MLX PBE.

## Performance Evidence

The legacy benchmark `python -m mlx_atomistic.benchmarks.dft_scf` reports
small-grid Hartree, XC, kinetic, mixer, force, and FFT timings. Periodic
Apple M5 Max SCF performance decisions and the reduction of complete 8-atom
diamond Si SCF wall time from `152.291 s` (historical baseline) to `44.914 s`
(paired diagnostic) are recorded in the
[DFT performance decision ledger](./benchmarks/dft-performance-decisions-m5max.md).
