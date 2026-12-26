# Engineering roadmap

The next mVenus milestone is to **predict the delayed-fluorescence decay
rate at a light intensity withheld from calibration**. Start with the
independent molecular and optical checks below. They can run in parallel.

This page lists open work. See the [delivery history](./delivery-history.md)
for merged changes and their limits, and the [validation protocol](./mvenus-validation.md)
for the scientific comparisons. Proposed criteria below are `project-derived`.

## Next checks

| Work | Evidence needed to close it |
| --- | --- |
| Compare the capped 7PNN chromophore (Q0) with PySCF | Solve both codes on the [same unrelaxed 31-atom input](../tests/fixtures/qc/README.md#mvenus_q0_7pnnjson). Require converged density-fitted RHF, total energies within `1e-8` Ha and occupied orbital energies within `1e-6` Ha. Retain the inputs, settings and signed differences. |
| Fit the optical decay | Fit resolved pump-off traces at several secondary intensities. Inspect residual curvature and report the uncertainty on the zero-intensity rate. Keep one measured intensity hidden. |
| Qualify the prepared protein | [Inspect the pocket](./mvenus-validation.md#check-the-prepared-pocket) before and after relaxation. Resolve two sodium contacts in the historical input. Document the origin of waters and ions, protonation choices, buffer composition and charge balance. |
| Isolate the effect of embedding | Change only the MM charge selection on one frame. Match the same excited state and document the selected atoms, total charge and energy change before varying the quantum region. |
| Verify CI test selection | Compare proposed and actual coverage on eligible and broad pull requests. Check for missed cross-module failures on main before enabling narrower runs. Keep [broad fallback](./testing.md) for uncertain inputs. |

## mVenus validation

Follow the [measurement and molecular protocol](./mvenus-validation.md).
The Q0 vacuum comparison checks numerical agreement. Use a protein model
with physically justified boundaries for predictions.

1. **Establish the triplet reference.** Check orbital stability, spin
   purity and state character against an independent reference. Resolve
   ambiguous state assignments before using spin–orbit couplings. Evaluate
   `T1 → Tn` absorption at 830 nm on appropriate triplet geometries.
2. **Validate emission geometries.** Pair the parent and H148S on matched
   structures. Test protonation, successive quantum regions and solvent
   treatment separately. Require the geometry contribution to the change
   in predicted Stokes shift to stay below 15 meV on every paired case.
3. **Select an ensemble method.** Compare global and range-separated hybrids
   and any candidate ML model on the same small panel. Check excitation
   energies, state character, oscillator strengths and tracked gradients
   before scaling up.
4. **Test the prediction.** Sample ground, emitting and triplet ensembles
   separately. Quantify sampling uncertainty, freeze the complete model and
   measurement protocol, then reveal the held-out observation. Check the
   mechanism against independent evidence before assigning a slow component.

## In-memory calculation workflows

Keep each solver's state in the process that owns it. Use the
[runtime boundaries](./runtime-boundaries.md#calculation-state-and-outputs)
to distinguish reuse, continuation and durable recovery.

- **Molecular dynamics.** Use a [live session](production-md.md#interactive-in-memory-simulation-runtime)
  for decisions between segments. Use [shared samples](md-shared-memory.md)
  only for independent observers. Check that adding readers leaves the
  trajectory and random streams unchanged and adds no frame copies.
- **Molecular QC.** On a fixed frame, vary the embedding field without
  rebuilding the density-fitting factors. Verify state assignments and
  gradients against independent builds before extending reuse to other
  response operators. Retain the independent precision check near close roots.
- **Periodic DFT.** Check split and uninterrupted self-consistent field
  (SCF) iterations with spin, mixing and occupations. Reject incompatible
  continuation inputs before the next iteration. Preserve existing file
  checkpoints for recovery after process exit.
- **Diagnostics and benchmarks.** Bound retained event history. Keep short
  in-process probes free of temporary density files. Preserve explicit
  reference artifacts and process isolation for formal validation.

## Molecular QC architecture

Keep molecule-specific choices outside solver code. Preserve separate
self-consistent field (SCF) loops for different occupation and rotation
constraints. Develop these general capabilities independently of mVenus.

- **Returned states.** Check returned orbitals, density, energy and the
  unshifted Fock matrix in the remaining Hartree–Fock and polarizable
  embedding paths. Distinguish stationarity, stability and state selection.
  Report unchecked stability as unknown and preserve explicit state targets.
- **Near-degenerate roots.** Track a subspace when individual roots cannot
  be distinguished. Check for skipped lower roots in hybrid Casida solves.
  Withhold single-state forces if the requested state remains ambiguous.
- **Electronic response.** Share spin Fock responses where perturbations
  and spin channels agree. Test actions against finite differences along
  allowed rotations. Reuse a trust-region step once a second solver needs
  it. Keep orbital updates and occupation constraints in each solver.
- **Exchange and correlation.** Before adding a functional family, validate
  every required potential, response and gradient against independent
  float64 references. Keep pointwise formulas separate from molecular and
  periodic integration. A meta-GGA such as r²SCAN also needs orbital kinetic
  energy density and its operator and derivative contributions.

## Independent validation work

Track long-run sampling separately in [production MD](./production-md.md#remaining-production-gaps).

### Machine learning and molecular mechanics

- Resolve the [explicit-water integration-order discrepancy](./mlmm-explicit-water.md#results-for-gate-8)
  before claiming that check passes. Keep the energy drift check separate.
- Assess dispersion for PET-MAD, polarization, batched graphs, GPU neighbor
  construction and periodic position-dependent charges against the
  [model validation checks](./validation-and-performance.md#model-validation-criteria).
- Revisit `AceFF-2-OMOL` only when active regions need Na, K, Mg or Zn.
  Verify the units of its separate `RepulsionZBL` term before enabling it.

### Periodic DFT

Resolve the [MgO transferability and provenance gaps](./dft-roadmap.md#phase-7-expand-pseudopotential-transferability)
before claiming general GTH support. Separately compare primitive diamond
Si with Quantum ESPRESSO using the same ONCVPSP file, a displacement and
a strain. Check relative energies, forces and full stress. Verify nonlinear
core corrections before admitting inputs that require them.

For the Si comparison, lock input hashes, PBE conventions, k points,
occupations, cutoff and grid convergence, pressure sign, reference build
and tolerances. Check the core-density contribution to the potential,
forces and strain derivatives. Only validated settings may supply labels.

Evaluate Kerker mixing, atomic-density initialization and an analytic
PBE potential against the autodiff reference at matched residuals.
Qualify cold and Methfessel–Paxton smearing separately. Require
independent force and stress checks for r²SCAN and D3/D4 dispersion.

### Device placement

Use the [device and precision checks](./testing.md#device-placement)
to locate avoidable transfers, synchronization and simultaneous buffers on
representative workloads. Compare each optimized path with CPU float64.
Keep dispatch thresholds fixed until an approved quiescent calibration.
