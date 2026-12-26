# Engineering delivery history

Use this page to find the implementation and the evidence behind a
capability. The [roadmap](./roadmap.md) tracks remaining work. A merged
solver or a passing fixture establishes only the behavior tested.
See [validation and performance](./validation-and-performance.md) for
measurements and [runtime boundaries](./runtime-boundaries.md) for scope.

## Calculation state and reuse

`source` These changes describe what can be reused and where it remains valid.

| Delivery | Capability | Limit |
| --- | --- | --- |
| [#179](https://github.com/appautomaton/mlx-atomistic/pull/179) | [MD sessions](./production-md.md#interactive-in-memory-simulation-runtime) continue with live integrator state and bounded retention. Outputs are opt-in. | Recovery after process exit needs a durable checkpoint. |
| [#185](https://github.com/appautomaton/mlx-atomistic/pull/185) | Bound retained frames and diagnostics and stream requested XTC output. | A frame budget excludes the solver workspace and device caches. |
| [#184](https://github.com/appautomaton/mlx-atomistic/pull/184) | [Local readers](./md-shared-memory.md) borrow samples from a bounded shared ring. The publisher copies each selected array into its slot once, independent of reader count. | Only the owning process can continue the live calculation. Readers must release each slot before reuse. |
| [#180](https://github.com/appautomaton/mlx-atomistic/pull/180) | Reuse vacuum density-fitting factors when changing external point charges at fixed geometry. | Recompute the field-dependent potential and electronic state. A new geometry needs new factors. |
| [#181](https://github.com/appautomaton/mlx-atomistic/pull/181) | Pause periodic PBE in memory and continue with solver history. Limit snapshot arrays and retain a bounded tail of diagnostic events. | The handle belongs to one process. Its array budget excludes other live allocations. |
| [#177](https://github.com/appautomaton/mlx-atomistic/pull/177) and [#182](https://github.com/appautomaton/mlx-atomistic/pull/182) | Transport reference amplitudes between orbital frames and check reference identity for excited-state gradients. | Near-degenerate states can still require joint subspace tracking. |

## Molecular quantum chemistry

`source` Each entry links to a merged change and describes the limits of
its evidence. Performance results refer to the recorded system and revision.

| Delivery | What changed | Evidence boundary |
| --- | --- | --- |
| [#169](https://github.com/appautomaton/mlx-atomistic/pull/169) and [#174](https://github.com/appautomaton/mlx-atomistic/pull/174) | The [7PNN Q0 fixture](../tests/fixtures/qc/mvenus_q0_7pnn.json) fixes the capped geometry. The [comparison tool](../scripts/prepare_mvenus_q0_reference.py) records settings, convergence, energies and signed differences and can verify or reuse reference data. | Water exercises the energy comparison. The Q0 file contains inputs, not a measured spectrum or a certified energy. |
| [#171](https://github.com/appautomaton/mlx-atomistic/pull/171) and [#173](https://github.com/appautomaton/mlx-atomistic/pull/173) | Restricted and unrestricted Kohn–Sham solvers return the state that satisfied the convergence checks. TDA tracking compares recorded functional parameters across frames. | [State consistency](../tests/test_qc_ks_state_consistency.py) and [reference identity](../tests/test_qc_tda_reference_identity.py) cover small systems. Direct amplitude arrays have no method metadata. |
| [#166](https://github.com/appautomaton/mlx-atomistic/pull/166) and [#167](https://github.com/appautomaton/mlx-atomistic/pull/167) | The CPU integral executor serves CIS and both spins of open-shell coupled-perturbed HF. XC components declare potential and response requirements, including the triplet limit for spin flip. | [Spin response](../tests/test_qc_spin_response.py) and [XC capabilities](../tests/test_qc_xc_capabilities.py) check these contracts. The latter covers the existing functional families. |
| [#163](https://github.com/appautomaton/mlx-atomistic/pull/163) and [#164](https://github.com/appautomaton/mlx-atomistic/pull/164) | Responses and gradients carry the full functional, grid identity and density floor. CPU and Metal integral workspaces have memory limits. Close-root checks refine or reject uncertain inputs. | [Root selection](../tests/test_qc_supplied_root_order.py) distinguishes energy order from overlap tracking. The missing-root probe cannot certify completeness. |
| [#156](https://github.com/appautomaton/mlx-atomistic/pull/156), [#157](https://github.com/appautomaton/mlx-atomistic/pull/157), [#158](https://github.com/appautomaton/mlx-atomistic/pull/158), [#159](https://github.com/appautomaton/mlx-atomistic/pull/159), [#160](https://github.com/appautomaton/mlx-atomistic/pull/160), [#161](https://github.com/appautomaton/mlx-atomistic/pull/161) and [#162](https://github.com/appautomaton/mlx-atomistic/pull/162) | Improved PBE spin handling, supplied-state checks, CIS precision and Davidson root checks. Added ROHF orbital-gradient convergence, curvature diagnostics and [PySCF fixtures](../tests/fixtures/qc/README.md). | The independent molecular references cover small systems. Local stability does not establish a global minimum. |

`current-verified` For converged RKS and UKS results, the tested density
has its own orbitals, Fock and XC matrices and energy. If an occupied
orbital lies above an empty one, the solver checks whether changing
occupations lowers the energy. UKS with PBE correlation continues iterating
in that situation. A solver that does not settle returns `converged=False`.
It warns when leaving a caller-selected stationary state. Other instabilities
can still exist.

## mVenus capabilities and evidence

`source` [#126](https://github.com/appautomaton/mlx-atomistic/pull/126), [#128](https://github.com/appautomaton/mlx-atomistic/pull/128), [#130](https://github.com/appautomaton/mlx-atomistic/pull/130) through [#140](https://github.com/appautomaton/mlx-atomistic/pull/140), [#145](https://github.com/appautomaton/mlx-atomistic/pull/145) and [#148](https://github.com/appautomaton/mlx-atomistic/pull/148)
added the molecular and optical tools below. The unit fixtures and the
synthetic integration test have different scopes.

| Capability | Evidence and runtime module | Regression and integration coverage |
| --- | --- | --- |
| Three-observable photophysics (`CW`, `SAFIRe`, `OADF`) | `current-verified` [`photophysics.py`](../src/mlx_atomistic/qc/photophysics.py) | Conserves population across switches and photons across gates, verifies cycle closure and first-harmonic amplitude/phase, and subtracts matched blanks. |
| Decay-rate inference | `current-verified` [`oadf_inference.py`](../src/mlx_atomistic/qc/oadf_inference.py) | Recovers known intercepts, predicts decay rates at withheld irradiances, and suppresses unresolved lifetimes. |
| Electronic-state tracking and nonadiabatic dynamics | `current-verified` [`state_tracking.py`](../src/mlx_atomistic/qc/state_tracking.py), [`nonadiabatic.py`](../src/mlx_atomistic/qc/nonadiabatic.py) | Tracks phase-invariant 1-to-1 assignments across orbital bases and geometries, and provides time-derivative NACs plus Tully `FSSH`. Multi-step `FSSH` runs must carry state signs with `align_overlap_signs`. |
| Matched intersystem crossing | `current-verified` [`isc_channels.py`](../src/mlx_atomistic/qc/isc_channels.py) | Pairs each spin-orbit coupling with its signed adiabatic gap and enforces channel-order invariance. |
| Paired variants and nested QM regions | `current-verified` [`paired_variants.py`](../src/mlx_atomistic/prep/paired_variants.py) | Maps `7PNN` chain A residues, audits both `CR2` peptide linkages, ranks clash-free rotamers on identical backbones, enumerates pocket protonation states, and extracts nested link-capped `Q0`/`Q1`/`Q2` regions. |
| Neutral, periodic, and polarizable embedding plus dispersion | `current-verified` [`embedding_selection.py`](../src/mlx_atomistic/qc/embedding_selection.py), [`periodic_embedding.py`](../src/mlx_atomistic/qc/periodic_embedding.py), [`polarizable_embedding.py`](../src/mlx_atomistic/qc/polarizable_embedding.py), [`dispersion.py`](../src/mlx_atomistic/qc/dispersion.py) | Keeps whole neutral MM groups across cutoffs, compensates finite shells with 3D Ewald outer-sphere surface charges, couples AMOEBA Thole induced dipoles, and adds Grimme `DFT-D3(BJ)` energies and gradients. |
| Spin-pure open-shell reference and triplet NIR | `current-verified` [`rohf.py`](../src/mlx_atomistic/qc/rohf.py), [`stability.py`](../src/mlx_atomistic/qc/stability.py), [`rohf_excited.py`](../src/mlx_atomistic/qc/rohf_excited.py) | Provides density-fitted `RI-ROHF`, matrix-free `RHF`/`ROHF`/`UHF` orbital stability and `<S^2>` spin-purity gates, and spin-pure `RI-ROCIS` `T1 -> Tn` NIR diagnostics. |
| Molecular DFT, gradients, and TDDFT | `current-verified` [`mol_grids.py`](../src/mlx_atomistic/qc/mol_grids.py), [`mol_xc.py`](../src/mlx_atomistic/qc/mol_xc.py), [`mol_ks.py`](../src/mlx_atomistic/qc/mol_ks.py), [`mol_ks_grad.py`](../src/mlx_atomistic/qc/mol_ks_grad.py), [`mol_tddft.py`](../src/mlx_atomistic/qc/mol_tddft.py) | Delivers Becke-Lebedev quadrature grids, semilocal/global/range-separated hybrid `RI-RKS`/`RI-UKS`, analytical `KSForceTerm` nuclear gradients, and `RI-TDA`/`RI-TDDFT`/`RI-UTDA`/`RI-SF-TDA`. The opt-in Metal FP32 routes have separate GPU tests. |
| `RI-TDA` excited-state gradients | `current-verified` on small molecules, [`mol_tda_grad.py`](../src/mlx_atomistic/qc/mol_tda_grad.py) | Provides `run_ri_tda_gradient` and `TDAForceTerm` for closed-shell singlets and triplets with LDA, GGA, global-hybrid and range-separated functionals, frozen cores, MM point charges and state tracking. [CPU float64 tests](../tests/test_qc_mol_tda_grad.py) match finite differences on water. Opt-in GPU tests match Metal FP32 forces to CPU within `5e-5` Hartree/bohr on water and formaldehyde, up to 74 basis functions. With `auto` on a Metal default device, grid work moves to Metal from 32 basis functions and 4,096 grid points. No production `mVenus` run exists. Grids from `build_molecular_grid` record their atoms. Gradients reject a grid built for other positions or elements, and hand-built grids without that record. |
| Ensemble spectroscopy, model panel, and frozen protocol | `current-verified` [`ensemble_spectroscopy.py`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py), [`model_eval.py`](../src/mlx_atomistic/qc/model_eval.py), [`prediction_protocol.py`](../src/mlx_atomistic/qc/prediction_protocol.py) | Runs replica decorrelation, weighted conformer clustering, chromophore mode summaries, batched ensemble spectra, the 15 meV paired Stokes gate, candidate model fallback gating, SHA-256 protocol fingerprints, withheld-intensity OADF checks, and BIC dark-state selection. |

**First integration (`current-verified` on synthetic fixtures, `project-derived`
for production `mVenus`).**
[`tests/test_mvenus_photophysics_pipeline.py`](../tests/test_mvenus_photophysics_pipeline.py)
composes paired variant construction, whole-group neutral and
periodic-compensated embedding, embedded `RI-RKS` + `RI-TDA` + `DFT-D3(BJ)`,
cross-basis state tracking, Breit-Pauli SOC, matched ISC rates, all three
optical observables (`CW`, `SAFIRe`, `OADF`), a frozen protocol, dark-state BIC
selection, and the paired Stokes and model-evaluation gates in memory on CPU.
It checks that the interfaces fit together and does not test accuracy:

- The electronic-structure stages use a four-atom formaldehyde proxy. It runs
  alongside the `CR2` region extraction check and does not consume its output.
- The ISC rate uses vertical gaps and an assumed bath. The other kinetic
  constants are fixture values.
- The pocket charges, emission ensembles, panel predictions and mechanism
  observations are constructed inputs.
- The withheld-intensity check is a self-consistency test, because one
  simulator supplies both the calibration and the holdout.

See the [mVenus validation protocol](./mvenus-validation.md) for the
limits of earlier calculations and the separate optical measurements.

## Development workflow

| Change | Delivered behavior |
| --- | --- |
| [#168](https://github.com/appautomaton/mlx-atomistic/pull/168) | New independent [worktrees](../scripts/worktree.py) fetch and pin `origin/main` by default. Explicit offline use can read a stale cached ref. |
| [#165](https://github.com/appautomaton/mlx-atomistic/pull/165) and [#170](https://github.com/appautomaton/mlx-atomistic/pull/170) | GitHub Actions reports a candidate test set for molecular QC and periodic DFT changes. The default job still runs all non-slow CPU tests. See [testing](./testing.md). |
| [#172](https://github.com/appautomaton/mlx-atomistic/pull/172) | ROHF tests reuse immutable inputs within a module. Distribution checks cover errors in process and retain real CLI checks. |

## Runtime milestones

`source` The original development waves identify related changes. These
records cover implementations and the checks named in each row.

| Area | Delivery |
| --- | --- |
| A · Preparation and dynamics | [#105](https://github.com/appautomaton/mlx-atomistic/pull/105) and [#106](https://github.com/appautomaton/mlx-atomistic/pull/106) added automatic PME planning, streaming DCD and thermodynamic reporting, compensated SHAKE impulses, the native biomolecular builder, covalent ML/MM boundaries and the staged CLI. See [production MD](./production-md.md). |
| B · Dynamics and analysis | [#107](https://github.com/appautomaton/mlx-atomistic/pull/107) and [#108](https://github.com/appautomaton/mlx-atomistic/pull/108) added triclinic PME and virials, stochastic cell rescaling, trajectory analysis, local electric fields, PET-MAD coupling and BioEmu-2 preparation. Short stability checks do not certify equilibrium sampling. |
| C · Quantum chemistry | [#109](https://github.com/appautomaton/mlx-atomistic/pull/109) and [#110](https://github.com/appautomaton/mlx-atomistic/pull/110) added three-center integrals, point-charge embedding, UHF and UMP2 gradients, excited states, spin–orbit coupling and rate models. |
| D · Metal quantum chemistry | [#113](https://github.com/appautomaton/mlx-atomistic/pull/113), [#117](https://github.com/appautomaton/mlx-atomistic/pull/117) and [#119](https://github.com/appautomaton/mlx-atomistic/pull/119) accelerated selected excited-state, embedding, gradient and transformation operations. |
| E and F · Residency and precision | [#111](https://github.com/appautomaton/mlx-atomistic/pull/111) and [#112](https://github.com/appautomaton/mlx-atomistic/pull/112) removed specific host transfers and added compensated reductions and bounded analysis memory. |
| Dispatch | [#114](https://github.com/appautomaton/mlx-atomistic/pull/114) and [#115](https://github.com/appautomaton/mlx-atomistic/pull/115) added Ozaki-II checks, buffer reuse and automatic backend selection for four solvers. See [device placement](./testing.md#device-placement). |

### Preparation and classical dynamics

`source` The [native builder](../src/mlx_atomistic/prep/builder/__init__.py)
reads PDB and mmCIF, selects chains and alternate locations, identifies
covalent links, rebuilds side chains and hydrogens, and accepts protonation
overrides. The XML matcher supports bundled ff14SB and TIP3P, user XML and
converted CHARMM residues. Covalent ML/MM projects link-atom forces back
to both boundary atoms and redistributes boundary charges once.

The [MD drivers](./production-md.md) bind missing periodic PME plans,
apply compensated impulse updates to X–H constraints, and stream DCD
frames and scalar records. The [analysis module](../src/mlx_atomistic/analysis.py)
covers DCD input, periodic imaging, Kabsch alignment, RMSD, RMSF, radius
of gyration, internal coordinates, hydrogen bonds and local electric fields.

### ML potentials and conformational sampling

1. **AceFF-2.0 in explicit water (landed).** Mechanical embedding with fixed
   classical solute charges in a fixed periodic box. The
   [explicit-water ML/MM plan](./mlmm-explicit-water.md) defines energy
   accounting, adapter contracts, and gates 1 to 7 (all passing). Gate 8, four
   20 ps NVE runs, [did not pass](./mlmm-explicit-water.md#results-for-gate-8)
   the integration-order check (1.05 vs 3.0 to 4.5) because FP32 energy readout
   and the 12 A cutoff mask timestep error, while drift stayed within limits at
   0.004 kJ/mol/ps (isolated) and 0.014 kJ/mol/ps (hybrid).
2. **AceFF-2-RESP-1 (landed).** Geometry-dependent solute charges coupled to
   water through a complete Ewald sum (direct and reciprocal space with exact
   `-(dq/dR)^T (dE/dq)`). `historical-frozen` at `07b4c64`, all
   [gates R0 to R7](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) pass
   under an explicit waiver of Gate 8's integration-order check.
3. **PET-MAD with `Graph v2` (landed).** Cartesian Transformer without
   spherical harmonics in sizes XS, S, and M covering elements 1 to 102 for
   molecules, slabs, and crystals (`historical-frozen` at `cdd021c`, all
   applicable [gates](./pet-mad.md#results) pass). Forces and stress are exact
   energy derivatives. Wave B added classical MM coupling for whole molecules
   and covalent active regions. The [PET-MAD model](./pet-mad.md) still
   lacks a dispersion correction.
4. **Conformational sampling and normalizing flows (landed).**
   [`scripts/demo_bioemu2_chignolin.py`](../scripts/demo_bioemu2_chignolin.py)
   and `_bioemu2_model.py` run BioEmu-2 in strict FP32 MLX (`MLX_ENABLE_TF32=0`)
   with bundled upstream notices in
   [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](../src/mlx_atomistic/BIOEMU2_NOTICES.txt).
   PR #100 (`265a9ec`, `historical-frozen`) verified upstream `equilibrium` mode
   (`method_feature=4`, `step_scale=1.0`), denoising trajectories, chunked
   ensemble sampling, and pure-MLX `RealNVPFlow` Boltzmann generators with FP64
   reweighting.

### Molecular solvers

1. **Metal GPU 3-center RI integral kernel and QM/MM electrostatic embedding (landed).**
   Added parallel Metal GPU `(mu nu | P)` 3-center ERI evaluation
   (`compute_eri_3c_metal`, wired into `compute_eri_3c` and
   `build_ri_integrals`) with exact Cauchy-Schwarz screening, overflow-free
   scaled Hermite recurrence, MLX 0.33 `constant`/`device` template safety,
   bounded Metal cache management, and clean float64 CPU fallback, running the
   25-atom `p-HBI` chromophore (`260` AOs, `1,313` auxiliary functions) in
   under `1 s` on Apple Silicon Metal. Added `PointChargeField` QM/MM
   electrostatic embedding (`qc/embedding.py`) across `build_ri_integrals`,
   `run_ri_rhf`, `run_ri_uhf`, `run_ri_mp2`, `run_ri_ump2`, all analytic
   gradients, and `QCForceTerm` with exact analytic QM and MM forces.
2. **Open-shell `RI-UHF` and `RI-UMP2` analytic nuclear gradients (landed).**
   Implemented `run_uhf_gradient` (`ri_uhf_gradient`) and
   `run_riump2_gradient` (`ri_ump2_gradient`) with spin-separated Z-vector
   CPHF orbital relaxation, frozen-core and split-auxiliary support, dropped
   subspace corrections, and optional QM/MM embedding, and wired
   `method="ri-uhf"` / `"ri-ump2"` into `QCForceTerm` for open-shell triplet
   `T1` geometry relaxation and MD.
3. **Closed- and open-shell excited states, spin-orbit coupling, and kinetics (landed).**
   Implemented block-preconditioned Davidson excited-state solvers and exact
   GTO electric dipole integrals (`compute_dipole_integrals`), closed-shell
   `run_ri_cis` (singlet and triplet), `run_ri_cis_d`, and strict 2nd-order
   `run_ri_adc2`, open-shell `run_ri_ucis` and `run_ri_uadc2` for triplet-triplet
   absorption (`T1 -> Tn`) with excited-state `<S^2>`
   diagnostics, exact closed-shell `RI-CIS` analytic nuclear gradients
   (`run_ri_cis_gradient` and `CISForceTerm`) for `S1` geometry relaxation and
   Stokes shifts, exact 1-electron Breit-Pauli spin-orbit coupling
   (`compute_soc_1e_integrals`, `compute_cis_soc`, `compute_s0_triplet_soc`),
   and photophysical rate/kinetics modeling (`einstein_radiative_rate`,
   `broadened_spectrum`, `marcus_jortner_isc_rate`, `solve_master_equation`,
   `compute_optical_modulation_curve`).

### Metal kernels

1. **Excited states and open-shell calculations (landed).** `source`
   The Metal paths cover selected contractions in CIS, CIS(D), ADC(2),
   UCIS and UADC(2), along with UHF and UMP2. See the
   [solver tests](../tests/test_qc_excited_uhf_metal.py).
2. **Electrostatic embedding and gradients (landed in #117).** `source`
   Metal kernels split normalized charges into high and low FP32 parts
   for the embedding potential and its derivatives. The
   [embedding and gradient tests](../tests/test_qc_embedding_and_grad_metal.py)
   cover a 39,999-charge fixture, multiple charge tiles, three-center integral
   derivatives, coupled-perturbed Hartree-Fock response and analytic
   ground-state and excited-state gradients. These tests establish numerical
   behavior on their fixtures. Molecular predictions require the checks above.
3. **Transforms and solver options (landed in #119).** `source`
   The [operation and driver tests](../tests/test_qc_metal_ops_and_api.py)
   cover Metal Coulomb builds, half transforms, fitted integral tensors and
   integral option propagation. Preserve explicit CPU selection and keep
   `mlx_fp32` opt-in under the [automatic QC policy](./testing.md#checking-automatic-qc-dispatch).

### Residency and precision

- **Wave E (landed).** `source` BioEmu-2 alignment, PET graph cache hits,
  triclinic field evaluation and DFT Fourier transforms avoid specific
  CPU operations. The [residency tests](../tests/test_wave_e_gpu_residency.py)
  identify the paths covered.
- **Wave F (landed).** `source` DFT grid integrals use compensated reductions.
  Analysis bounds hydrogen-bond and Ewald work by tiling. NPT reuses static
  nonbonded state when only the PME plan changes. The minimizer reads
  scalar finiteness checks. See the [regression tests](../tests/test_wave_f_handoff_residency.py).

## Earlier implementation and benchmark records

These records describe the `bba2594` baseline. Performance numbers apply
to the named systems and configurations at that revision.

| Area | Evidence | Landed capabilities and key evidence |
| --- | --- | --- |
| Classical Metal MD | `historical-frozen` | `mlx_interaction32` SIMD32 Metal kernel, CHARMM36/AMBER/GROMACS topology importers, type-pair NBFIX, CMAP, CHARMM harmonic impropers, PME, SETTLE/SHAKE, HMR, deterministic fixed-point replay (`0.0` A split replay on DHFR NPT). On Apple M5 Max (`39,710`-atom solvated `mVenus` PDB `7PNN`, `2` fs, `PME 64^3`, `cutoff=10.0` A, `25` NBFIX pairs, `3,500` steps), `mlx_atomistic` reached `103.32 ns/day` (`1.672 ms/step`, `37.2 MB` active / `93.3 MB` peak, `RMS\|dF\| = 0.00164 kJ/(mol*A)` vs OpenMM 8.7 FP64 `Reference`) against `110.85 ns/day` (`single`) and `113.75 ns/day` (`mixed`) on OpenMM 8.7 native Metal (`91%` to `93%`). |
| Local ML/MM and MLIP | `historical-frozen` | Native Torch-free `AceFF-2.0`, `AceFF-2-RESP-1` (geometry-dependent charges with complete Ewald coupling and exact `-(dq/dR)^T (dE/dq)`, gates R0 to R7 pass), `PET-MAD` XS/S/M (`Graph v2`, elements 1 to 102, analytic stress), charged-solute ML/MM, gas-phase `MLIPForceTerm`, and `BehlerParrinelloMLP` trainer. |
| Post-HF Quantum Chemistry (`qc`) | `historical-frozen` | Autonomous pure-Python GTO integrals (`l <= 6`) and 8 bundled basis sets (`Z = 1..36`), `RI-RHF`, `RI-UHF`, `RI-MP2`, `RI-UMP2`, `RI-CCSD`, `RI-CCSD(T)`, Ozaki-II FP64 emulation, and closed-shell analytic `RI-RHF`/`RI-MP2` nuclear gradients with `QCForceTerm`. |
| Enhanced Sampling and Free Energy | `historical-frozen` | Metadynamics, 1D collective variables, harmonic umbrella sampling, correlated Woodbury 1D MBAR PMF, momentum-conserving steering, native NEB and CI-NEB, Beutler soft-core LJ and PME alchemical potentials, COM and 6-DOF Boresch restraints, zero-cancellation FP64 `evaluate_alchemical_u_kn`, and `assemble_abfe_cycle`. |
| Conformational Sampling | `historical-frozen` | Torch-free BioEmu-2 structure and verified `equilibrium` modes, denoising trajectories, chunked ensemble sampling, pure-MLX `RealNVPFlow` Boltzmann generator, and FP64 reweighting. |
| Periodic DFT and Atomic Reference | `historical-frozen` | Periodic PBE plane-wave DFT with stress, phonons, BOMD, UPF `PP_PSWFC`, FP64 radial atomic DFT, and constant-density PME reciprocal grids. See [DFT roadmap](./dft-roadmap.md) for periodic pseudopotential gates. |
