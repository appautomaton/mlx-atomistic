# Engineering roadmap

Build reusable tools for molecular dynamics (MD), molecular quantum
chemistry (QC) and periodic density functional theory (DFT). Keep model
versions, reference inputs and acceptance thresholds with each scientific
case. See the [delivery history](./delivery-history.md) for implemented
capabilities and their limits.

## Next checks

`project-derived` Start with the smallest comparison that could change a
decision. The materials and electronic structure checks can run independently.

| Decision | First check | When to proceed |
| --- | --- | --- |
| Evaluate a new interatomic potential | Use [PET-MAD XS v1.6](./pet-mad.md) as a baseline on a distorted crystal and a short compression path. Fix the energy reference and stress convention. | Check the same weights against the upstream implementation, then compare forces and stress with independent DFT data. Count edges, padding and live bytes on Metal. |
| Use a potential for ion migration | Check one periodic vacancy hop with the [nudged elastic band solver](../src/mlx_atomistic/neb.py). Retain both endpoint energies, the saddle, the force residual and any failure. | Compare forward and reverse barriers with a converged independent path. Validate transport separately before reporting diffusivity or conductivity. |
| Optimize periodic DFT | Compare a local-potential application and the retained real-space orbitals on the same small cell. Then check a split and uninterrupted self-consistent field calculation. | Preserve normalization, energy, occupations and the final residual. Require fewer transfers, transforms or simultaneous buffers on the actual device. |
| Extend electronic response | Hold geometry and basis fixed. Change only the external charges and match the same excitation in a common orbital frame. | Compare gradients with independent integral builds and check near-degenerate subspaces before expanding reuse. |
| Verify CI test selection | Compare proposed and actual coverage on eligible and broad pull requests. Check for missed cross-module failures on main before enabling narrower runs. Keep [broad fallback](./testing.md) for uncertain inputs. |

Run small numerical controls on CPU and verify the production kernel on
[the intended device](./testing.md#device-placement). For a performance change, require less work
at matched accuracy or better accuracy at the same cost.
A larger time step alone cannot establish faster sampling at the same error.

## mVenus validation

The next mVenus milestone is to **predict the delayed-fluorescence decay
rate at a light intensity withheld from calibration**. Start with the
independent molecular and optical checks below. They can run in parallel.

| Work | Evidence needed to close it |
| --- | --- |
| Compare the capped 7PNN chromophore (Q0) with PySCF | Solve both codes on the [same unrelaxed 31-atom input](../tests/fixtures/qc/README.md#mvenus_q0_7pnnjson). Require converged density-fitted RHF, total energies within `1e-8` Ha and occupied orbital energies within `1e-6` Ha. Retain the inputs, settings and signed differences. |
| Fit the optical decay | Fit resolved pump-off traces at several secondary intensities. Inspect residual curvature and report the uncertainty on the zero-intensity rate. Keep one measured intensity hidden. |
| Qualify the prepared protein | [Inspect the pocket](./mvenus-validation.md#check-the-prepared-pocket) before and after relaxation. Resolve two sodium contacts in the historical input. Document the origin of waters and ions, protonation choices, buffer composition and charge balance. |
| Isolate the effect of embedding | Change only the MM charge selection on one frame. Match the same excited state and document the selected atoms, total charge and energy change before varying the quantum region. |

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
- **Molecular QC.** Keep the independent precision check near close roots.
  Reuse only factors whose geometry, basis and precision still match.
- **Periodic DFT.** Account for simultaneously live solver workspaces,
  retained snapshots and Metal caches. Check spin and smearing on the target
  device before scaling up.
- **Diagnostics and benchmarks.** Keep short in-process probes free of
  temporary density files. Preserve requested reference artifacts and process
  isolation for formal validation.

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
