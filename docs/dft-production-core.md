# DFT Production-Core Milestone

The DFT package contains two intentionally different surfaces. The legacy
`DFTSystem`/`run_scf` surface supplies tiny Γ-point teaching, dense-reference,
spin, occupation, finite-difference stress, and restart diagnostics. The
periodic `PeriodicDFTSystem`/`run_periodic_scf` surface supplies the
materials-workload path: PBE-PW92, reciprocal-space GTH and scalar
norm-conserving UPF operators,
Monkhorst-Pack integration, block-Davidson/Rayleigh-Ritz solves,
fixed or Fermi-Dirac occupations, frozen-density band paths, and periodic
forces across ordinary fixed full-rank cells. Analytic periodic stress and a
restartable variable-cell surface are verified for one bounded 2H-Silicon
workflow.

For a spin-paired GTH/PBE insulator, [static linear response](dft-periodic-response.md)
computes the first-order density and forces for a cell-periodic perturbation
on the CPU. It uses a converged fixed-occupation result.

The periodic implementation has verified results for specific workloads, but
is not broadly chemically certified. Capability claims are tied to the
[material-validation summary](./benchmarks/dft-material-validation.md).

## Hamiltonian precision on Metal

`source` Set `PeriodicSCFConfig(hpsi_precision="compensated")` to use
compensated direct Fourier sums for the local Hamiltonian action and shorter
GTH projector reductions. This mode requires Metal. It keeps complex64
storage and can cost more than the default FFT, especially on large grids.
The selection applies to one solve and is recorded in the batch policy.
It does not change the XC functional or the convergence thresholds.

Use a tighter inner Davidson tolerance if the returned orbitals need
additional accuracy. The [60 Ha cold-start check](./dft-gth-transferability.md#cold-start-metal-precision-check-at-60-ha)
uses `1.45e-6` internally and checks every orbital against `2e-6` using
an independent complex128 application.

## Nonlocal Pseudopotentials

The legacy UPF and GTH metadata path converts projectors into normalized
real-space separable forms. The operator applies:

```text
V̂_NL ψ = Σᵢ |βᵢ⟩ Dᵢ ⟨βᵢ|ψ⟩
```

The UPF parser preserves radial quadrature and the complete `PP_DIJ` matrix
after Ry-to-Hartree conversion, while the legacy proof operator still consumes
only its diagonal. The periodic scalar norm-conserving path implements the
source-matched local transform, compact nonlocal SCF and bands, analytic
fixed-cell forces, unpolarized analytic stress and content-bound checkpoints.
Scalar norm-conserving UPF inputs with `PP_NLCC` nonlinear core correction
have two explicitly bounded routes. For spin-unpolarized fixed-occupation
`ProductionPBEExchangeCorrelation`, SCF (including same-process pause
continuation via `pause_after_iteration` and `continue_from`), frozen-density
bands, analytic fixed-cell forces and analytic or finite-difference stress run
on CPU or Metal. For collinear `fixed_magnetization` fixed-occupation
`ProductionSpinPBEExchangeCorrelation`, `run_periodic_scf` (including
same-process pause continuation via `pause_after_iteration` and
`continue_from`), `run_periodic_spin_band_energies`, `periodic_scf_forces`,
and `frozen_variational` analytic or finite-difference stress
(`periodic_analytic_stress` and `periodic_finite_difference_stress` with
standard `Hpsi` precision and unreduced k-point meshes) run on CPU or Metal,
splitting the
frozen core equally across both channels only inside exchange-correlation
evaluation and contracting the core force against the average of the two
total-density potentials in host float64. The frozen core density is built once
per geometry and grid in float64 host preprocessing, enters only float32 MLX
exchange-correlation evaluation on the selected device, and is excluded from
valence electron count, Hartree electrostatics, double-counting subtraction and
Ewald charges. Analytic stress retains float64 host spline and Ewald setup,
float64 grid reductions on CPU, and double-float compensated forward and
backward grid reductions on Metal. Geometry and cell optimization, durable
checkpoints, smearing, point-group-reduced meshes and other functionals fail
closed for NLCC inputs. Collinear spin with NLCC also stays closed for
unconstrained spin, reconverged spin stress, phonons and session adapters.
Synthetic UPF force and stress checks do not establish external material
accuracy. Ultrasoft augmentation, PAW and spin-orbit terms fail closed.
The production periodic GTH path retains its separate analytic radial
operators.

SCF applies nonlocal projectors by default when available. `SCFConfig(apply_nonlocal=False)` keeps the old local-only path available for debugging and comparison.

## Solvers

Dense diagonalization remains the tiny-grid reference for the legacy path.
Periodic SCF and bands use the MLX-native block-Davidson/Rayleigh-Ritz solver
without building the full plane-wave Hamiltonian. Diagnostics expose residuals,
orthonormality error, subspace work, and convergence metadata.
Physical `run_periodic_scf`, `run_cutoff_convergence_ladder`, band calculations,
and cell-optimization reference capture verify before admission that the FFT
grid represents the full wavefunction sphere `0.5 |G + k|^2 <= cutoff_hartree`
for every requested k-point without clipping, while preserving transported
fixed-integer strain bases, direct `PlaneWaveBasis` construction, and explicit
caller density-grid choices.

Periodic SCF reports one device-inclusive `effective_potential` timing for the
independent Hartree and exchange-correlation branches. They share a single MLX
materialization boundary so phase accounting does not serialize the runtime.

Adaptive periodic SCF uses paired subspace residuals only while its requested
eigensolver tolerance is looser than the final Davidson tolerance. It restores
direct-operator residual validation at the final tolerance, and SCF convergence
requires that directly validated result. Fixed-tolerance and standalone
eigensolves always retain direct validation.

### Final band energies on Metal

Davidson and frozen-orbital energies use the real part of
⟨ψ|Hψ⟩ divided by ⟨ψ|ψ⟩ for each band. On Metal, a compensated reduction
keeps both complex64 arrays on the device. It returns eight float32 values
per band, including the low words of the two sums and four accuracy checks.
The host combines the words and divides in float64. Davidson evaluates the
summaries for all ready k-points together. The small projected eigensolve
still uses CPU complex128.

If cancellation, discarded terms or the floating-point range make a band
unsafe, the solver reads that band's coefficients and Hamiltonian action
and recomputes the quotient in complex128. This is also the CPU path.
With detailed events enabled, a `RuntimeObserver` reports the number of
bands and `cpu_fallback_bands` in each `rayleigh_reduction` event on Metal.
`cpu_bridge_elements` includes the summaries and any rows read for fallback.
It counts converted array elements. Physical memory traffic depends on the
device and allocation layout.

## Spin, Occupations, k-Points, And Bands

Periodic SCF requires reduced coordinates. For a single Γ point, use
`GammaCenteredGrid((1, 1, 1))`. Both `KPoint.gamma()` and
`KPointMesh.gamma()` use Cartesian coordinates, even though the vector is
zero in either convention.

`MonkhorstPackGrid` includes zero on each axis with an odd count and shifts
each even axis by half a grid spacing. It includes Γ only if all three
counts are odd. `GammaCenteredGrid` includes Γ for any size.

Time-reversal partners can share a solution because they contribute the
same real-space density. For a scalar invariant under time reversal, the
following sums agree on a mesh without point-group reduction.

- Sum `kp.weight * value(kp)` over `scf.kpoints` for all explicit points.
- Sum `kp.integration_weight * value(kp)` over `scf.owned_kpoints` once per owner.

For example, each point of `MonkhorstPackGrid((4, 4, 4))` has weight 1/64.
When all 32 pairs share solutions, both members of each pair report
`integration_weight` of 2/64. Summing that field over all 64 entries
counts each pair twice. Quantities that change under reversal require the
partner's transformed contribution.

General point-group reduction retains every full-mesh member, original
weight, and reciprocal operation. Periodic SCF applies
exact device-resident FFT-grid permutations to reconstruct scalar and collinear-
spin densities before mixing. The caller must still establish that the supplied
operations are symmetries of the cell, ions, and Hamiltonian. Incompatible grid
operations fail closed. Forces and stress reject point-group-reduced results
until their vector and tensor orbit reconstruction is implemented.

The new spin layer is collinear only:

- `unpolarized`: one total density `ρ(r)`.
- `polarized`: separate `ρ↑(r)` and `ρ↓(r)` diagnostics.

The legacy layer exposes fixed and Fermi-Dirac occupation diagnostics. The
periodic layer supports two complete occupation paths:

- The default fixed path computes exactly `N/2` doubly occupied bands. It
  retains the cached-density fast path used by the verified insulating
  workloads.
- `PeriodicFermiDiracSmearing(width_hartree=...)` resolves one global chemical
  potential over the weighted k-point mesh. The caller supplies enough
  computed bands that `2 * n_bands > electron_count`.

The smeared density and band energy use the resolved occupation of every band,
not a post-hoc scalar density correction. SCF convergence follows the
variational electronic free energy `F = E - (k_B T) S`; `PeriodicSCFResult`
separately reports internal energy, chemical potential, dimensionless electronic
entropy,
and smearing width. Checkpoints bind the smearing method and width and reproduce
the same occupations after resume. Periodic nonlocal forces also consume those
occupations, so a converged smeared result yields the stationary free-energy
force.

Both occupation paths use reduced-coordinate k-points and `0.5|G + k|²`,
including Bloch-phase local and nonlocal pseudopotential evaluation.
`run_periodic_band_structure` reuses a converged unpolarized SCF or portable
frozen density and solves non-self-consistently along a high-symmetry path.
A bound `PeriodicSCFResult` must carry verified exchange-correlation provenance
matching the requested `xc_functional` (defaulting to production PBE), while an
unbound `PeriodicFrozenDensity` allows explicit cross-functional comparisons
without rerunning SCF.
`run_periodic_spin_band_energies` takes a converged `fixed_magnetization`
fixed-occupation collinear spin `PeriodicSCFResult` using
`ProductionSpinPBEExchangeCorrelation` and standard `Hpsi` precision, evaluates
both spin potentials once, and returns energies and direct residuals for both
channels without retaining eigenspaces or inferring a Fermi level or band gap.

`occupied_berry_phase` turns the occupied eigenvectors of one scalar band result
into their geometric phase around a closed string of k-points. List N points in
steps of 1/N along one reduced axis, leave out the repeated endpoint and solve at
least one empty band.

```python
string = BandPath([KPoint((i / 5, 0, 0), coordinate_system="reduced") for i in range(5)])
bands = run_periodic_band_structure(system, scf, string, n_bands=occupied + 1)
result = occupied_berry_phase(bands, axis=0)
print(result.phase_rad, result.minimum_link_singular_value)
```

The phase counts each spatial band once, without a factor for spin. Moving all
atoms by a fraction `t` of the first lattice vector adds `2πt` for each occupied
band, so compare phases modulo `2π`. Add k-points until the phase stops changing,
because the built-in checks do not test that. One string is not a bulk
polarization. That needs a mesh of strings, one consistent branch and the ionic
charges.

`occupied_berry_phase_change` compares two band results on one complete uniform
mesh, for example before and after a small displacement. Both need the same cell,
grid, cutoff and occupied count. Their points can come in any order.

```python
change = occupied_berry_phase_change(
    initial, final, mesh_shape=(3, 3, 3), max_phase_step_rad=0.5
)
print(change.mean_phase_change_rad, change.largest_phase_step_rad)
```

It pairs equal strings, reduces each difference to the branch from `-π` to `π` and
averages the differences for each axis. A string that jumps between `π` and `-π`
therefore does not spoil the mean. `max_phase_step_rad` is the largest change you
accept for one string. Choose displacements small enough to stay well below it,
because two endpoints cannot show that a string did not wind around between them.
The result compares electronic phases only and contains no ionic term.

## Stress, Relaxation, And Restart

The legacy finite-difference stress remains an orthorhombic teaching surface.
The periodic stress oracle transports one converged variational state across
full-rank cells, reevaluates every energy term on a fixed integer-G topology,
and requires primary and doubled strain derivatives to agree. The periodic
`optimize_periodic_geometry` workflow handles fixed-cell ions. The separate
`optimize_periodic_cell` workflow composes cell-only or ion/cell steps with an
enthalpy Armijo line search and an atomic accepted-cell checkpoint. Both outer
workflows reuse accepted electronic state and reject failed trials.

The periodic workflow is current-verified for one displaced eight-atom Silicon
crystal. It converged in seven accepted steps to a maximum force of
`8.832e-5 Ha/bohr` and a translation-aligned ideal-geometry error of
`0.000312 A`. This is a bounded fixed-cell result, not variable-cell or broad
materials certification.

The same workflow is current-verified in one four-atom hexagonal 2H-Silicon
cell. It converged in three accepted steps to a maximum force of
`1.715e-5 Ha/bohr`. Full-rank geometry is implemented across grids, reciprocal
bases, Ewald, GTH operators, forces, fingerprints, and state metadata. Stress
and variable-cell control pass deterministic oracles. A source-bound cell
trajectory from `0.995` of the accepted scale converged after one accepted step
at scale `0.9981142`, with final pressure `2.66553e-6 Ha/bohr³`. A fresh 35 Ha
stress differed from the 25 Ha result by only `2.17019e-7 Ha/bohr³`, closing
the locked Pulay gate. This is a bounded 2H-Silicon result, not broad material
certification.

Dense SCF restart files store density, orbitals, ion positions, cell lengths, spin metadata, and Γ k-point metadata for small-system continuation workflows.

## Reference Validation

Reference comparison is intentionally static and lightweight. Fixtures are JSON summaries; QE/CP2K are not imported, built, or required in CI. The comparison helper records observed energy, expected energy, error, and pass/fail against a documented tolerance.

## DFT/QM Platform Scope

`get_dft_qm_scope_report()` classifies local DFT/QM capability against CP2K and
Quantum ESPRESSO reference families without changing the runtime dependency
boundary.

| Feature | Local Status | Reference Family |
| --- | --- | --- |
| Plane-wave SCF core | verified for fixed-occupation bulk-Si EOS and one Fermi-Dirac fcc-Al EOS | CP2K Quickstep, QE PWscf |
| Full-rank fixed periodic cells | verified for one bounded 2H-Si relaxation and low-symmetry numerical oracles | CP2K cell matrix, QE CELL_PARAMETERS |
| UPF/GTH pseudopotentials and nonlocal projectors | GTH material evidence remains blocked; scalar norm-conserving UPF has source-bound execution and numerical gates but no material certification | QE UPF, CP2K GTH |
| Fixed-cell periodic geometry relaxation | verified for bounded orthorhombic and hexagonal Si workloads | CP2K MOTION/GEO_OPT, QE relax |
| Analytic periodic stress | verified for deterministic derivatives and one cutoff-converged 2H-Si material path | CP2K stress, QE stress |
| Variable-cell relaxation and restart | verified for one bounded 2H-Si cell-only path; deterministic coupled and resume gates pass | CP2K CELL_OPT, QE vc-relax |
| Static reference comparison | supported | static CP2K/QE fixture summaries |
| QM/MM force-environment orchestration | deferred | CP2K FORCE_EVAL/QMMM |
| PH/EPW/NEB/TDDFT/MPI/offload suite breadth | deferred | QE and CP2K production suites |
| Importing, wrapping, building, or running CP2K/QE | anti-goal | external executables |

Plane-wave SCF has source-bound equation-of-state validation for bulk Silicon
and simple-metal fcc Aluminum. Aluminum uses a matching GTH family,
Fermi-Dirac convention, converged weighted k-point mesh, and Helmholtz
free-energy definition. Broader chemistry stays proof-level, and the separate
MLX-versus-QE PWscf cross-engine parity is still diagnostic, not closed.

`dft_qm_scope_readiness_report()` returns a shared readiness payload for these
features. Deferred, anti-goal, and unknown features report blockers before any
production-suite claim can be emitted.

## Validation by workflow

Use the [material results](./benchmarks/dft-material-validation.md) to match
the cell, pseudopotential, functional and observable to a tested case.

- For metallic occupations, check the [aluminum reference](./dft-metallic-validation.md)
  and its free-energy convention. For magnets, check the
  [spin calculation](./dft-periodic-spin.md).
- For structural changes, distinguish [fixed-cell relaxation](./dft-periodic-relaxation.md)
  in a [general cell](./dft-general-cell-geometry.md) from
  [stress and variable-cell relaxation](./dft-stress-variable-cell.md).
- For spectra, see [density of states and convergence](./dft-core-observables.md)
  and the [Gamma-point phonon checks](./dft-finite-displacement-phonons.md).
- For a new material, check [pseudopotential support](./dft-pseudopotentials.md)
  and [GTH transferability](./dft-gth-transferability.md). The MgO force and
  equation-of-state discrepancies and missing provenance for older results
  limit claims across materials.

## Hot-Path Recommendation

Hamiltonian application remains the largest periodic DFT phase, but retained
evidence does not justify another narrow custom Metal wrapper. One-dimensional
and three-dimensional scatter/gather kernels improved isolated boundaries but
did not clear the complete-run retention gate. A compiled local FFT wrapper
also changed the convergence trajectory and regressed complete wall time.

The current route instead removes algorithmic work. Final-tolerance Davidson
inverse FFTs are reused by density construction, while earlier adaptive cycles
defer direct validation and perform only the inverse FFT needed for density.
Further Hpsi work should likewise reduce FFT applications or useful
vector-equivalents while preserving final direct-residual validation.
Orthogonalization is the second measured target. The current measurements and
rejected boundaries are maintained in the
[DFT performance decision ledger](./benchmarks/dft-performance-decisions-m5max.md).
