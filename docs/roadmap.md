# Engineering Roadmap

`mlx_atomistic` combines molecular dynamics (MD), machine learning potentials,
quantum chemistry (QC), periodic density functional theory (DFT) and
conformational sampling in one Python process on Apple Silicon. The priority
is to connect native structure preparation, differentiable hybrid models
and excited-state calculations on MLX and Metal. Classical MD provides the
solvent and protein environment.

## Delivery and next steps

Track [molecular QC architecture](#molecular-qc-architecture) separately
from application milestones. Each new method needs its own numerical checks.
An mVenus prediction tests only the methods and execution paths it uses.

**The next mVenus milestone is to predict a decay rate at a held-out
light intensity.** The runtime modules and a synthetic check of the
measurement model are in place. Next, close the
[remaining small checks](#parallel-development-for-mvenus), then start the
[molecular study](#mvenus-validation). Use the [device plan](#device-placement)
to choose the smallest check for each operation.
The independent MD task is to certify equilibrium sampling in bulk water and
dihydrofolate reductase (DHFR) at constant pressure and temperature (NPT).

As of 24 December 2026, seven of the eight numbered items in Waves A to C
are marked landed (`project-derived`), and the core mVenus photophysics,
paired-variant preparation, molecular DFT/TDDFT, and frozen-protocol runtime
modules are implemented and unit-tested (`current-verified`). Full `mVenus`
production MD and QM/MM ensemble campaigns have not been executed yet and
remain `project-derived` and uncalibrated. The remaining Wave B item, B1,
has working code and an open equilibrium study. Scientific acceptance and
optional extensions are tracked separately. The `AceFF-2-OMOL` port depends
on a need for metal ions in the active region.

| Track | Selected deliveries (`source`) | What remains |
| --- | --- | --- |
| A · Native preparation and MD | [#105](https://github.com/appautomaton/mlx-atomistic/pull/105) and [#106](https://github.com/appautomaton/mlx-atomistic/pull/106) delivered both items. | Keep preparation, boundary forces and restart behavior covered by regression tests. |
| B · Production MD and analysis | [#107](https://github.com/appautomaton/mlx-atomistic/pull/107) added triclinic PME, virials and cell rescaling. [#108](https://github.com/appautomaton/mlx-atomistic/pull/108) delivered analysis, PET-MAD coupling and the BioEmu-2 bridge. | Complete the two multi-nanosecond NPT studies with uncertainty and effective sample size estimates. |
| C · Quantum chemistry | [#109](https://github.com/appautomaton/mlx-atomistic/pull/109) and [#110](https://github.com/appautomaton/mlx-atomistic/pull/110) delivered all three solver and photophysics items. | Validate [optical signals, state identity and spectra](#mvenus-validation) before testing predictions on unseen variants. |
| D · Metal QC | [#113](https://github.com/appautomaton/mlx-atomistic/pull/113) accelerated excited states, UHF and UMP2. [#117](https://github.com/appautomaton/mlx-atomistic/pull/117) added Metal embedding and gradients. [#119](https://github.com/appautomaton/mlx-atomistic/pull/119) added [transforms and driver options](#wave-d-metal-quantum-chemistry). | Check route selection, numerical parity and memory on representative cases as drivers change. |
| E and F · Device residency and precision | [#111](https://github.com/appautomaton/mlx-atomistic/pull/111) and [#112](https://github.com/appautomaton/mlx-atomistic/pull/112) removed targeted host transfers and added compensated reductions. | Measure remaining transfers, synchronization and memory on complete workloads. |
| QC backend selection | [#114](https://github.com/appautomaton/mlx-atomistic/pull/114) added Ozaki-II precision checks and buffer reuse. [#115](https://github.com/appautomaton/mlx-atomistic/pull/115) made four solvers select a backend automatically. | Keep the defaults until an approved [calibration run](./testing.md#checking-automatic-qc-dispatch) on a quiescent host. |
| Molecular DFT, TDDFT and mVenus photophysics stack | [#126](https://github.com/appautomaton/mlx-atomistic/pull/126), [#128](https://github.com/appautomaton/mlx-atomistic/pull/128), and [#130](https://github.com/appautomaton/mlx-atomistic/pull/130) to [#137](https://github.com/appautomaton/mlx-atomistic/pull/137) delivered the solvers and structure tools. [#138](https://github.com/appautomaton/mlx-atomistic/pull/138) added [dispersion](../src/mlx_atomistic/qc/dispersion.py) and [periodic embedding](../src/mlx_atomistic/qc/periodic_embedding.py), [#139](https://github.com/appautomaton/mlx-atomistic/pull/139) the [prediction protocol](../src/mlx_atomistic/qc/prediction_protocol.py), and [#140](https://github.com/appautomaton/mlx-atomistic/pull/140) [ensemble spectroscopy](../src/mlx_atomistic/qc/ensemble_spectroscopy.py). All have lazy [`qc`](../src/mlx_atomistic/qc/__init__.py) / [`prep`](../src/mlx_atomistic/prep/__init__.py) exports (`current-verified` by unit tests, with a subset composed in a synthetic CPU integration test). | Run production `mVenus` parent and `H148S` ensembles, benchmark hybrid `RI-TDA` against reference calculations, use the [`RI-TDA` gradients](../src/mlx_atomistic/qc/mol_tda_grad.py) for `S1` relaxation if `RI-CIS` exceeds the 15 meV Stokes budget, and run blind holdout validation (`project-derived`, uncalibrated). |

Periodic DFT follows its own
[eight-phase roadmap](./dft-roadmap.md#general-core-exit-criteria).
See [runtime boundaries](./runtime-boundaries.md) and the
[validation ledger](./validation-and-performance.md) for supported uses.

## Device placement

Plan each operation before assigning work. Describe the production shape
or batch, where its inputs and outputs live, the required precision and
the cost of synchronizing with the next operation. Choose the CPU, Metal
GPU or a split between them. For automatic dispatch, specify when each
route is eligible and what happens if hardware, accuracy or memory limits
exclude it. Revisit the choice when the workload changes.

`project-derived` These are planning targets. The linked implementations
and tests identify current coverage. A target alone gives no timing evidence.

| Operation and workload | Production placement and rationale | Smallest useful check |
| --- | --- | --- |
| Four or five state kinetics, gate counts, lifetime fits and sums of channel rates | CPU float64 for small matrices and scalar statistics. Consider batching only when many independent protocols dominate the run. | Use analytic photon counts and hold out one intensity. Check signed gaps and spin factors. |
| Protein preparation, atom mapping and [whole-group charge selection](../src/mlx_atomistic/qc/embedding_selection.py) | CPU for topology, spatial queries and discrete selections. Reuse indices for the same frame and selection. | Keep a complete water across a cutoff and check atom order and total charge. |
| State assignment and excited-state forces | CPU for matching a few roots in a common orbital basis. Eligible [tensor contractions](../src/mlx_atomistic/qc/_excited_metal.py) and [gradients](../tests/test_qc_embedding_and_grad_metal.py) can run on Metal. | Change orbital phases without changing the physical state. Compare a matched gradient on both paths. |
| [Embedding potentials](../src/mlx_atomistic/qc/_embedding_metal.py), exchange and correlation | Use the existing size and precision policies. Small or accuracy-sensitive work can stay on CPU. Eligible large contractions use Metal within the workspace budget. | Check a CPU case and a case that reaches the intended kernel. Verify the reason for any fallback. |
| Repeated MD force evaluation, periodic DFT grid transforms and ML potential inference | Target Metal for supported repeated array work. Keep intermediates on device across steps. Prepare inputs and summarize results on CPU where needed. | Run one representative step, transform or batch. Check [device residency](../tests/test_wave_e_gpu_residency.py) and numerical parity. |
| New ML models | Establish a CPU reference on a small case. Identify candidate Metal operations before designing the data layout. | Compare energies, gradients or state order at fixed inputs. Verify each accelerated operation before claiming GPU coverage. |
| [Molecular DFT](../src/mlx_atomistic/qc/mol_ks.py), [TDDFT](../src/mlx_atomistic/qc/mol_tddft.py), [dispersion](../src/mlx_atomistic/qc/dispersion.py), [periodic](../src/mlx_atomistic/qc/periodic_embedding.py) and [polarizable embedding](../src/mlx_atomistic/qc/polarizable_embedding.py), and [ensemble spectroscopy](../src/mlx_atomistic/qc/ensemble_spectroscopy.py) | CPU float64 for reference quadrature, [D3(BJ) dispersion](../src/mlx_atomistic/qc/dispersion.py), exchange-correlation and Becke-weight terms of [KS nuclear gradients](../src/mlx_atomistic/qc/mol_ks_grad.py) (their three-center integral and point-charge terms can use Metal), [RHF/UHF stability and spin-purity gates](../src/mlx_atomistic/qc/stability.py), [FSSH](../src/mlx_atomistic/qc/nonadiabatic.py), and small systems. Opt-in Metal FP32 uses IEEE-754 24-bit `_gpu_gemm_fp32_nn` and `_gpu_gemm_fp32_nt` contractions (never raw 10-bit TF32 `mx.matmul`) with bounded cache caps for grid XC contractions, RI exchange/response builds, Ewald reciprocal sums, induced-dipole iterations, and batched cross-frame spectra. | Compare energies, gradients, excitation spectra, and state order on matched CPU and Metal fixtures. Verify each accelerated kernel before claiming GPU coverage. |

Three architectural rules govern the molecular DFT, TDDFT, and mVenus
photophysics runtime:

1. **Precision and screening on Metal.** `source` Molecular DFT and
   TDDFT contractions on Metal keep IEEE-754 24-bit precision through
   `_gpu_gemm_fp32_nn` and `_gpu_gemm_fp32_nt` (never raw 10-bit TF32
   `mx.matmul`) inside bounded scratch and cache limits. Three-center
   integral builds screen primitive pairs and can apply Cauchy-Schwarz
   bounds. Molecular grids prune angular points and negligible weights, and
   XC kernels mask low densities. `current-verified`
   [`eval_ao_on_grid`](../src/mlx_atomistic/qc/mol_grids.py) screens
   atomic-orbital shells against each grid chunk bounding box and point
   using conservative `1e-15` upper-bound cutoffs, while
   [`eval_ao_on_grid_deriv2`](../src/mlx_atomistic/qc/mol_ks_grad.py)
   remains unscreened so GGA nuclear gradients gain no AO speedup there.
2. **Ensemble batching and frozen holdouts.** `current-verified`
   [`ensemble_spectroscopy.py`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py)
   batches the broadening of precomputed transitions across frames.
   [`prediction_protocol.py`](../src/mlx_atomistic/qc/prediction_protocol.py)
   fingerprints a declared protocol with SHA-256 and compares dark-state
   mechanisms by BIC. See [what it covers](#mvenus-validation) in step 5.
3. **Excited-state gradient quantum fallback and responsive dynamics (`project-derived` fallback policy, `current-verified` supporting modules).**
   If paired `S1` geometry relaxation exceeds the `15 meV` `RI-CIS` Stokes-shift
   budget, use the `RI-TDA` hybrid and range-separated excited-state analytical
   gradients in [`mol_tda_grad.py`](../src/mlx_atomistic/qc/mol_tda_grad.py) as
   the quantum fallback. They are tested on small molecules only and have not
   run on `mVenus`. The other supporting modules are
   [`nonadiabatic.py`](../src/mlx_atomistic/qc/nonadiabatic.py) (`FSSH` surface
   hopping) and [`polarizable_embedding.py`](../src/mlx_atomistic/qc/polarizable_embedding.py)
   (AMOEBA Thole induced dipoles).

For each task, name the analytic or CPU reference, tolerance and the
[check on the intended device](./testing.md#verifying-the-execution-device).
Independent CPU checks can run in parallel. Coordinate Metal checks across
worktrees so one job uses the GPU at a time.

## Foundation before Wave A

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

## Active and Planned Engineering Waves

### Wave A (Landed): Zero-Friction Foundation and Native Data Prep

Wave A removes the two remaining adoption walls exposed by running a raw RCSB
crystal structure (`7PNN` `mVenus`) end to end.

1. **Runtime acceleration un-gating, auto-PME binding, streaming I/O, and SHAKE precision (landed).**
   - Automatically bind `pme_plan` inside `simulate_nve()`, `simulate_nvt()`,
     and `simulate_npt()` whenever a periodic orthorhombic PME term arrives with
     `pme_plan is None` (eliminating a silent `100x` fallback from
     `1.67 ms/step` to `280 ms/step`).
   - Lift hardcoded atom-count windows (`23k-31k` and `90k-100k`) and rigid
     `cutoff=9.0` / `skin=5.5` gates in `prep/runner.py` so `mlx_interaction32`
     serves general orthorhombic GPU PME workloads (`2k` to `150k+` atoms,
     cutoffs `6.0` to `15.0` A, fixed-cell NVT and per-segment NPT).
   - Wire `StreamingDCDReporter` into `run_mlx()` with incremental scalar
     thermodynamic logging (`.csv` / `.jsonl`) instead of buffering all frames
     in RAM and writing at exit through `mdtraj`.
   - Upgrade `_ShakeClusterConstraints` to compensated impulse-form updates
     matching SETTLE to tighten FP32 X-H constraint residuals.
2. **Zero-OpenMM native biomolecular builder, covalent ML/MM, and CLI (landed).**
   - Ship `mlx_atomistic.prep.builder` in pure Python + NumPy + SciPy (zero
     required OpenMM, `gemmi`, or `rdkit`, with optional fast paths when those
     packages are installed): PDB and mmCIF parsing and cleaning, chain and
     altloc selection, disulfide and covalent `LINK` detection, missing
     sidechain heavy-atom and terminal `OXT` reconstruction, deterministic pH
     protonation with explicit per-residue overrides (such as
     `{("A", 221): "GLH"}`), clash-free geometric hydrogen addition, a
     pure-Python OpenMM-format XML force-field matcher (`XMLForceField`) with
     bundled open-license `ff14SB` + `TIP3P` plus arbitrary user XML and CHARMM
     `.str`/`.rtf`/`.prm` conversion (`charmm_residue_to_xml`), periodic
     `cKDTree` solvation and salt ionization, and `XYZ`/`SDF`/`MOL2`/SMILES
     small-molecule import.
   - Extend `prep/mlmm.py` and `mlmm.py` to support **covalent-boundary ML/MM**
     (`strip_covalent_active_region()`, `LinkAtomSpec`, `project_link_atoms()`,
     `project_link_forces()`, and `CovalentMLMMForceTerm`) with link-atom
     projection `L = R_Q1 + g * (R_M1 - R_Q1)`, exact analytic chain-rule force
     redistribution, boundary charge-shift redistribution (`M1 -> M2`), and
     classical-environment `nbfix_type_pairs` compatibility so covalently
     embedded active sites such as `mVenus` `CR2 + Glu221` run natively without
     rejecting cross-boundary bonds.
   - Expose a user-facing `mlx-atomistic` CLI (`prep`, `run`, `inspect`) with
     declarative staged equilibration (`minimize -> restrained heat -> NPT/NVT -> production`).

### Wave B: Production MD Maturation, Core Analysis, and ML/MM Breadth

1. **Production NPT (implemented, validation open).** General triclinic PME (including
   truncated-octahedral and rhombic-dodecahedral boxes with exact
   perpendicular-height cutoff validation), full `3 x 3` analytic PME and
   nonbonded virials, and the stochastic cell-rescaling (`CRescaleBarostat`,
   Bernetti-Bussi JCP 2020) barostat are implemented. For both bulk water
   and DHFR, run multi-nanosecond trajectories and report the equilibration
   interval, block uncertainties and effective sample sizes. Keep short
   stability and deterministic restart checks separate from this analysis.
2. **Lightweight core trajectory analysis (`mlx_atomistic.analysis`, landed).**
   Pure NumPy/MLX core diagnostics without heavy visualization extras: native
   CHARMM/NAMD/OpenMM binary DCD reader (`read_dcd_trajectory`), PBC molecule
   unwrapping and imaging (`unwrap_molecules`, `wrap_molecules_to_box`), Kabsch
   alignment (`kabsch_align`), RMSD, RMSF, radius of gyration, internal
   distances, angles, dihedrals, hydrogen-bond occupancy (`compute_hbonds`),
   and a **local electric-field Stark-shift probe**
   (`compute_local_electric_field`, `stark_shift_from_field`) supporting
   minimum-image, Ewald, and PME fields along user-selected chromophore axes.
3. **ML/MM breadth and BioEmu-2 integration (landed).** Coupled `PET-MAD`
   (`PET_ELEMENT_SYMBOLS`, elements 1 to 102) cleanly to classical MM for both
   non-covalent and covalent active regions via `strip_solute_internal_terms()`,
   `strip_covalent_active_region()`, `CovalentMLMMForceTerm`, and
   `build_covalent_mlmm_system()`, and generalized `BioEmu-2` to arbitrary
   canonical single-chain sequences (`load_a3m_msa`, `build_bioemu2_features`)
   with a direct builder bridge (`bioemu2_sample_to_structure`,
   `write_bioemu2_pdb`) into `prepare_pdb()`. `AceFF-2-OMOL` remains deferred
   until an upstream checkpoint unit check is needed for `Na`, `K`, `Mg`, or
   `Zn` active sites.

### Wave C: Metal-Accelerated Quantum Chemistry and Excited-State Photophysics

Wave C develops molecular solvers, gradients and photophysics for use
across systems. Study visible absorption and emission, dark-state kinetics
and near-infrared modulation above 700 nm in mVenus and its variants.
Treat anionic `CR2` and protonated `Glu221` as a starting model. Test that
protonation choice and the role of the lowest triplet (T1) against independent
observations.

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

#### Molecular QC architecture

`project-derived` This plan extends checks that individual solvers already
perform. Preserve the public entry points and keep each self-consistent
field (SCF) loop separate during migration. Keep molecule-specific choices
in the calling application.

**Separate the electronic model from orbital optimization.** The model
should compute the energy, spin Fock matrices and the first-order change in
those matrices under a perturbation. Reuse this response in optimization,
stability analysis and excited-state calculations for compatible
perturbations and spin channels. Each solver controls occupations, allowed
rotations and orbital updates. For example, restricted open-shell
Hartree–Fock builds its effective Fock matrix from the spin matrices and the
current closed, open and virtual orbital subspaces.

1. **Preserve method and state identity.** Molecular Kohn–Sham results
   record the functional name, grid level and point count. Carry the full
   functional parameters, density floor and grid identity, including points
   and weights, into response and gradients alongside the basis, embedding,
   spin and occupations. The RI-TDA gradient already rebuilds the Fock
   matrix for a supplied result. Test that changing coefficients under the
   same name or weights at fixed grid size invalidates a previous solution.
   Distinguish an initial guess from a solution valid for the current
   inputs. The low-level `run_uks` receives prebuilt integrals and defaults
   to `spin = n_electrons % 2`. Check that callers with a molecule pass its
   spin explicitly, as `run_ri_uks` does.
2. **Check the returned state.** Verify the energy, density and orbital
   gradient without a level shift against the returned orbitals. Report
   stationarity, local stability and state selection separately. Mark
   unchecked stability as unknown. Preserve an explicitly targeted state.
   RI-CIS and RI-TDA gradients check supplied roots and reject degenerate
   targets. Apply the same residual and state identity checks to fresh and
   reused roots. Track nearly degenerate states together and withhold a
   single-state force if the requested state remains ambiguous.
   `current-verified` Converged molecular RKS and UKS results return the
   density that was tested, with its own orbitals, Fock and XC matrices and
   energy. If an occupied orbital lies above an empty one, the SCF keeps the
   state only if moving the electrons down does not lower the energy.
   Otherwise, and always for UKS with PBE correlation, it continues and
   reports `converged=False` if it does not settle. It warns if it leaves a stationary state that the caller chose.
   Other instabilities remain untested.
3. **Extend the exchange-correlation (XC) interface before adding a new
   family.** `FunctionalSpec` holds mixing weights, the range-separation
   parameter and a flag for density gradients. Have each component declare
   its inputs, spin channels and supported derivative orders. Reject
   unsupported requests before allocating solver workspaces. Keep pointwise
   XC evaluation separate from molecular and periodic grid integration,
   exact exchange and dispersion. Share the molecular code that turns grid
   derivatives into orbital operators and their response. A meta-GGA such as
   r²SCAN, which is not supported yet, also needs the contribution from
   orbital kinetic energy density. For range-separated hybrids, carry the
   exchange fractions and range parameters through every stage. As each
   functional moves to this interface, compare energies, potentials,
   response and gradients with independent float64 references.
4. **Reuse numerical operations.** Where more than one solver needs a
   trust-region step, share one routine that minimizes a quadratic model
   within a step limit. Each method supplies a symmetric Hessian-vector
   product in its allowed rotation space. Check the Fock response against
   finite differences along an allowed rotation. If incremental Coulomb and
   exchange builds are added, test them separately from nonlinear XC
   updates. Count all buffers in use at the same time against the memory
   budget. Follow the [device plan](#device-placement), record the actual
   backend, precision and fallback reason, and compare each optimized path
   with CPU float64.

#### Parallel development for mVenus

`current-verified` The runtime modules below are implemented, lazily exported
from [`mlx_atomistic.qc`](../src/mlx_atomistic/qc/__init__.py) and
[`mlx_atomistic.prep`](../src/mlx_atomistic/prep/__init__.py), and verified by
unit tests. A subset is also composed in the synthetic CPU integration test
[`tests/test_mvenus_photophysics_pipeline.py`](../tests/test_mvenus_photophysics_pipeline.py).
`project-derived` Full `mVenus` production MD and QM/MM ensemble campaigns,
external reference benchmarks, and experimental blind validation have not been
executed yet and remain uncalibrated.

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

Combine optical and molecular results for `mVenus` only after state identity,
structural pairing and charge selection pass.

**Remaining small checks.** `project-derived` Close these before the
[molecular study](#mvenus-validation):

- Compare a capped chromophore with an independent double-precision reference.
- Fit rates from resolved pump-off traces and inspect the residuals for curvature.
- Change the charge selection alone before changing the quantum region or geometry.
- Evaluate each new molecular DFT method or machine learning model on the same
  small panel before committing to a native implementation.

**Compute budget.** Keep daily checks to seconds, with bounded in-memory
fixtures, numerical tolerances and structural checks. Label any timing
`dev-qualitative` with `calibration_eligible=false`. Reserve production
trajectories and ensemble convergence studies for the scientific validation
stage. Schedule formal performance sweeps separately with explicit approval.

#### mVenus validation

**What the earlier calculations establish.** `historical-frozen` The
exploratory 7PNN runs used a capped 31-atom quantum region, the `def2-SVP`
orbital basis and 19 frozen orbitals. The local `photophysics_e2e_summary.json`
snapshot (SHA-256 prefix `31044d2e232b`) combines earlier results with
partial full-box checkpoints. Use these single-geometry diagnostics to
design checks. They do not establish ensemble predictions.

| Check | Recorded result | Interpretation |
| --- | --- | --- |
| Vertical RI-ADC(2) absorption | The first excited singlet (S1) was 513.8 nm with 3,823 charges in the protein and a 16 Å hydration shell. The full-box selection gave 529.5 nm with 39,648 nonzero MM charges and net MM charge `+1.000003 e`. | The difference is about +15.7 nm or −71 meV (`project-derived`). Both values are absorption energies. The second does not establish emission at 528 nm. Recheck the shift with identical inputs apart from the charge selection. |
| State matching | Absolute CIS–ADC(2) singles overlaps were 0.943 for S1, 0.944 for T1 and 0.080 for T2 in the full-box checkpoint. | T2 is unresolved. Low overlap alone cannot identify a root swap. Exclude its spin–orbit coupling (SOC) from rate estimates until the assignment is secure. |
| Open-shell reference | The earlier UHF triplet gave `<S²> = 3.0825` versus 2 for a pure triplet. The UMP2 ground-to-triplet gap was 5.705 eV. | Exclude this reference and its UMP2 gap from quantitative predictions. Suspend UADC(2) on this reference until step 2 passes. The cause of the gap remains open. |

**1. Distinguish the optical measurements.** `source`
[Peng et al. (2021), Fig. 3c and the mVenus results](https://pmc.ncbi.nlm.nih.gov/articles/PMC8767457/)
report a roughly 0.5 ms component in parent mVenus and a
delayed-fluorescence decay rate that varies with 830 nm secondary intensity.
For mVenus/H148S, the text gives about 100 ms for a second modulation
component and [Figure S5](https://doi.org/10.1021/acs.jpcb.1c00649.s001)
gives about 50 ms. Use the additional component as a qualitative check.
The two-component fit in Figure S4 and the simulations in Figure 7 concern
EYFP/H148S. Table 1 lists optical recovery products for T → S0 and D → S0
but omits the T → S1 product in Equation 1. Identify any value assumed or
fitted for that branch. The former 25 µs test value was an assumption.

`project-derived` Keep the default S0, S1, T1, Tn model and its continuous
illumination behavior. Reuse the population solver across constant segments.
Add independent nonemissive Tn → S0 recovery and an optional dark state D.
The paper's D is distinct from Tn. Before replacing Tn by effective return
rates, compare gated counts with the explicit model at the intended pulse
widths and intensities. Count each exit once.

| Observable | Acceptance check |
| --- | --- |
| Continuous-wave (CW) enhancement | Compare steady emission under both beams with primary-only illumination. A separate nonemissive return to the ground state must be able to increase CW fluorescence with zero delayed photons. |
| Synchronously amplified fluorescence image recovery (SAFIRe) | With the primary on, find the periodic state reachable from the preparation. Check cycle closure and the complex first harmonic against a first-order response at `ω = 2πf`. Report the mean F0, depth `2 abs(F1) / F0` for positive F0, and phase relative to the drive. Zero amplitude has no phase. |
| Optically activated delayed fluorescence (OADF) | Prepare with the pump pulse, switch it off and integrate delayed photons in the detector gate. Subtract matched pump-only and secondary-only traces and add back the dark blank. Check the photon counter against an exponential with a decay shorter than the sampling interval. |

Integrate the detected emission rate over each gate with an augmented
matrix exponential. Fit the resolved pump-off decay at each secondary
intensity. A blank with no delayed photons supplies no decay time. Never
fill a missing measurement with a population or the slowest eigenvalue.
Fit the pump-on frequency response separately.

Use `fit_oadf_intensity_series` on a single resolved mode in the low-flux
regime. Fit rates before inverting the zero-intensity intercept and its
confidence bounds. The slope constrains
the product of absorption cross section and depletion yield. It cannot
separate absorption from branching. Keep calibration and test traces apart.
Test protonation, isomerization and charge separation against independent
observations before assigning a molecular identity to the slow component.

**2. Establish the T1 reference and track states.** First compare Fock
matrices and energies at the same geometry, basis, charge field and starting
density against an independent double-precision reference. Then compare
high-spin occupations and orbital stability, spin density, natural
occupations and correlation denominators on matched small fixtures.
Use restricted open-shell Hartree–Fock (ROHF) as a control with a compatible
response method. Recheck state character and energies against an independent
reference. Keep the [limitations of open-shell ADC](https://doi.org/10.1063/5.0207684)
in view. Spin scaling alone cannot repair the state vectors.

Match transition densities or amplitudes in a common orbital basis across
methods and geometries. Require one-to-one assignments or track a nearly
degenerate subspace jointly. Preserve the mapping on restart and apply it
to gradients and SOC. For near-infrared absorption, compute `T1 → Tn`
moments on relaxed or sampled T1 geometries. A ground-to-T1 gap cannot
supply this transition. Report whether a bright root lies strictly above
700 nm and separately predict the response at fixed experimental laser
wavelengths, including 830 nm.

**3. Check S1 relaxation and the quantum region.** `source`
[Lee et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11971446/#Tab1)
reports 515/532 nm excitation/emission for mVenus. FPbase lists 515/527 nm
for [mVenus](https://www.fpbase.org/protein/mvenus/) and 515/528 nm for
[Venus](https://www.fpbase.org/protein/venus/). Match construct, buffer,
temperature, pH, oxygenation, illumination and detection before comparing
results. An excitation scan alone cannot validate an absorption spectrum.

`project-derived` The nominal 515 to 528 nm separation is 59.3 meV.
Use RI-CIS relaxation followed by an RI-ADC(2) vertical emission energy
as an intermediate check, graded by
[`evaluate_ensemble_stokes_shift`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py).
Compare with better S1 geometries or correlated derivatives along bond-length
alternation, ring torsions and key hydrogen bonds. Hold the vertical
energy method fixed. The proposed geometry budget requires the absolute
change in predicted Stokes shift to be **less than 15 meV** on each paired
validation case. Report uncertainty and tighten the budget for smaller
mutant effects. If paired `S1` relaxation exceeds the `15 meV` `RI-CIS`
Stokes budget, switch to the `RI-TDA` hybrid and range-separated
excited-state analytical gradients before scaling up. They have not run on
`mVenus` yet.

`source` Use [7PNN](https://www.rcsb.org/structure/7PNN) chain A author
numbering. Conventional GFP Tyr203, His148, Glu222, Ser205 and Arg96 map
to Tyr202, His147, Glu221, Ser204 and Arg95, respectively.
[6VIO](https://www.rcsb.org/structure/6VIO) is EYFP/H148S at 3.60 Å.
Use it for structural comparison. Build mVenus/H148S from the same 1.43 Å
7PNN parent as the control. Repack and relax local side chains. Record
missing residues, caps, both CR2 linkages, protonation and solvent composition.
Identify any departure from the experimental phosphate-buffered saline.
Compare nested quantum regions on identical frames.

| Region | Composition and purpose |
| --- | --- |
| Q0 | CR2 A66 with two link hydrogens. Retain it for regression. |
| Q1 | Add the Tyr202 ring, His147, Arg95, Glu221 and the water site occupied by HOH434 in the crystal. Track water exchange across frames. |
| Q2 | Add Ser204, Gln93 and other waters or groups selected by occupancy and electronic response. For proton transfer, include the complete participating chain from the outset. |

Check boundary charges, protonation and force projection for each region.
For a finite field, apply imaging and boundary charge shifts and exclude
quantum atoms before calling `select_embedding_shell`. Record the imaging
convention, distance rule, selected atom indices and net charge. A nearest-atom
cutoff and a molecular centroid cutoff can select different waters even at
the same radius.
Vary environment size and polarization separately. A finite box of point
charges does not reproduce periodic electrostatics by construction. Compare
spectra, state ordering and mutant shifts against a larger quantum region
or [responsive embedding](https://doi.org/10.1021/acs.jctc.5b00650).

**4. Select the ensemble solver before a blind test.** Native molecular
Kohn-Sham DFT and `RI-TD-DFT` (`RI-RKS`/`RI-UKS`, analytical `KSForceTerm`
nuclear gradients, `RI-TDA`, full Casida `RI-TDDFT`, `RI-UTDA`, and
`RI-SF-TDA`) are landed (`current-verified` on unit fixtures). Compare a
range-separated (`CAM-B3LYP`) and a global hybrid (`PBE0`, `B3LYP`) in the
Tamm-Dancoff approximation against correlated reference calculations on the
same `mVenus` geometries (`project-derived`, unexecuted). Check state
character and oscillator strengths. Check the `RI-TDA` gradients against finite
differences on tracked `mVenus` states. Keep the [periodic DFT roadmap](./dft-roadmap.md)
independent.

`project-derived` Evaluate machine learning candidates by the observable
they can supply using [`model_eval.py`](../src/mlx_atomistic/qc/model_eval.py).
Test [OMNI-P3x](https://zenodo.org/records/24344108)
on anionic singlet cases with a matched embedding baseline. Compare
[UMA](https://facebookresearch.github.io/fairchem/uma) on ground-state
energies and forces. Treat [LOGOS](https://arxiv.org/abs/2606.16905)
sequence scores as proposals. Require separate evidence for triplet
transitions and couplings. Keep external reference engines off the runtime
path and retain a quantum fallback for unvalidated states.

Use separate ground, emitting and triplet ensembles via
[`ensemble_spectroscopy.py`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py).
Select by error in observables and mutant differences, state identity,
convergence failures, wall time and memory. Use independent replicas,
decorrelated frames and block uncertainty estimates. Preserve sampling
weights when clustering.

**5. Freeze the prediction protocol.** Use `compute_isc_channel_rates` for
matched channels with a common initial state and bath parameters. Pair each
SOC with the signed final-minus-initial energy difference for the same states
and sum the rates. A vertical gap is only exploratory input to a model requiring
adiabatic energies. Test reverse intersystem crossing against competing
relaxation channels. Label assumed or fitted rates, sweep their uncertainty,
discriminate competing dark-state hypotheses by BIC, and keep calibration data
separate using [`prediction_protocol.py`](../src/mlx_atomistic/qc/prediction_protocol.py).
Freeze the SHA-256 source and geometry hashes, state mapping, charge selection,
method, parameters, measurement protocol and error budgets before revealing
held-out variant or illumination data. Invalidate the comparison when an input
changes. The known H148S response is a positive control.

`current-verified` The fingerprint covers every field of `ProtocolInputs`,
including the MM positions and charges, QM charge and spin, complete rate model,
calibration data and all holdout settings. A test changes each field in turn. The
held-out observation is the only new input after the freeze. Protocols frozen
before these fields were added cannot be verified. Freeze them again before the
held-out data are known.

`source` The geometry, method, rates and software revision are recorded as
declared. Nothing checks that a calculation really used them. SAFIRe,
Stokes-shift and dark-state comparisons do not go through the frozen evaluation.

### Wave D: Metal quantum chemistry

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

### Waves E and F: Device residency and precision

- **Wave E (landed).** `source` BioEmu-2 alignment, PET graph cache hits,
  triclinic field evaluation and DFT Fourier transforms avoid specific
  CPU operations. The [residency tests](../tests/test_wave_e_gpu_residency.py)
  identify the paths covered.
- **Wave F (landed).** `source` DFT grid integrals use compensated reductions.
  Analysis bounds hydrogen-bond and Ewald work by tiling. NPT reuses static
  nonbonded state when only the PME plan changes. The minimizer reads
  scalar finiteness checks. See the [regression tests](../tests/test_wave_f_handoff_residency.py).

### Explicit Non-Goals (Scope Guardrails)

Keep engineering focus tight by leaving the following out of core scope:

- General classical small-molecule parameterizers (Antechamber, CGenFF,
  AM1-BCC, or torsion-fitting engines). Native MLIP and covalent ML/MM solve
  novel chemistry directly, while custom residue XML, `.str`/`.frcmod` files,
  and an optional OpenFF Interchange adapter cover classical fallback needs.
- Homology or multi-residue missing-loop modeling (MODELLER or Rosetta).
  Reconstruct missing sidechain heavy atoms from templates, report multi-residue
  chain gaps cleanly, and let external structure predictors or `BioEmu-2`
  supply missing loops.
- Empirical pKa titration solvers (PROPKA or H++). Support deterministic pH
  defaults, explicit residue overrides, and an optional external `propka` hook.
- Asymmetric lipid-bilayer membrane packers (CHARMM-GUI Membrane Builder or
  Packmol-Memgen). Continue using the native CHARMM PSF, AMBER, and GROMACS
  importers for pre-built membranes.
- Full visualization GUIs or heavy trajectory suites (MDAnalysis, MDTraj, or
  PyMOL). Ship the core 80% analysis helpers and keep `trajectory_adapters.py`
  for external tools.
- Chasing isolated single-digit classical PME speedups ahead of the open
  scientific checks. Kernel fusion and two-level neighbor schedules remain
  optional performance work.

## 1. Local ML/MM Architecture and Verified Models

Choose a whole molecule in explicit water or a covalently embedded active
region. `AceFF-2.0` and `AceFF-2-RESP-1` supply the
active region's internal energy while classical MM keeps the surrounding
solvent, protein scaffold, and coupling interactions. The active region's
classical internal terms must be removed first so interactions are never double
counted.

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

| Milestone | Evidence needed before moving on |
| --- | --- |
| Periodic neighbor graph | Reconstruct directed edge vectors from integer image shifts. Check skin crossings, atom reordering, active-region indices, and zero gradients on excluded atoms against independent geometry. |
| Native energy and forces | Compare energy, forces, and a parameter gradient with a reference model on identical structures. Check finite differences, total force, translations, rotations, and permutations. Exercise an actual MD step with an MM term. |
| Covalent hybrid accounting | Specify removed MM terms and preserved cross-boundary terms. Differentiate link-atom placement back to both boundary atoms `Q1` and `M1` against central finite differences. Validate mechanical embedding first, then PME electrostatic embedding with boundary charge redistribution accounted for once. |
| Pressure and long trajectories | Verify the full `3 x 3` virial against cell derivatives, including embedding and constraints. Reject NPT for any term without that support. |

Use an optional inbound ASE calculator outside the core runtime only for
external parity checks. Keep PyTorch and JAX out of core installation,
verification suites, and benchmark runners. Choose additional model ports by
measured force accuracy, supported chemistry, FP32 stability, and complete-step
latency.

- **Deferred, `AceFF-2-OMOL`.** Revisit when active regions require
  `Na`, `K`, `Mg`, or `Zn`. `source` The upstream checkpoint uses a separate
  `RepulsionZBL` module with weighted Coulomb interactions that the loader
  currently rejects. Verify its exact units against the pinned source before
  enabling it.
- **Baselines and unscheduled models.** Keep `AIMNet2-2025` (in `OpenMM-ML 1.9`)
  as an optional latency baseline and `OrbMol-v2` (charge and spin conditioning)
  as a compact fallback for 20 to 150 active atoms. `UMA-1.2.1`, `MACE-POLAR-1`,
  and `FeNNix-Bio1` stay unscheduled.
- **External Apple Silicon ecosystem context (December 2026).** Always benchmark
  small-molecule MLX runs against CPU rather than assuming Metal wins at small
  atom counts (`matgl` `v4.2.0` showed JAX CPU beating Metal on 64-atom
  TensorNet). `SMTG-Bham/TurboMACE` `v0.1.1` ships an Apple Metal FP32 backend,
  `Acellera/tensornet` `v2.0.0` documents legacy weight remapping, and released
  OpenMM 8.7 includes native `platforms/metal` (`#5488` and DF64 mixed precision
  `#5519`), distinct from the archived `philipturner/openmm-metal` plugin.

### Run AceFF 2.0 locally

`source` [Acellera/AceFF-2.0](https://huggingface.co/Acellera/AceFF-2.0/tree/67ad6a3b06ee9b44cfbac3bc32117dd6276e9122)
provides the checkpoint under Apache 2.0. The trained elements are H, B, C,
N, O, F, Si, P, S, Cl, Br, and I. Molecular charges range from -2 to +2 in
integer steps. The force term supports isolated molecules and has no periodic
embedding, cell virial, or NPT support.

From a checkout with the Hugging Face CLI, download and convert once. The
converter checks the source size and SHA-256 before reading any tensors. Use a
new output directory. An existing shared package can be linked at
`results/models/aceff_2_0` with `mlx-fp32/` inside it.

```bash
model=results/models/aceff_2_0
hf download Acellera/AceFF-2.0 aceff_v2.0.ckpt \
  --revision 67ad6a3b06ee9b44cfbac3bc32117dd6276e9122 \
  --local-dir "$model/original"
uv run --locked python scripts/convert_aceff2_weights.py \
  --ckpt "$model/original/aceff_v2.0.ckpt" --output "$model/mlx-fp32"
```

Run the two gas-phase examples at a force tolerance of 0.001 eV/A. Each JSON
file contains atomic numbers, relaxed coordinates in A, interaction energies in
eV, the largest absolute force component, and the reason each optimization
stopped.

```bash
uv run --locked python scripts/demo_aceff_conformers.py --system alanine \
  --force-tolerance 0.001 --output results/demos/alanine.json
uv run --locked python scripts/demo_aceff_conformers.py --system ejm_31 \
  --force-tolerance 0.001 --output results/demos/ejm_31.json
```

`source` The runtime reads 86 tensors from MLX safetensors and keeps
coordinate-independent reference energies separate from the FP32 interaction
energy. On Metal a one-time numerical check selects an exact FP32 matrix product
when the default kernel rounds inputs to TF32. The scripts default to
`MLX_ENABLE_TF32=0` before importing MLX.

`historical-frozen` The [OpenMM-ML 1.9 toluene test](https://github.com/openmm/openmm-ml/blob/1.9/test/TestTorchMDNetPotential.py)
supplies one energy and the first atom's three force components (12 A reaction
field, dielectric 78.3, no atom references).

```bash
MLX_ENABLE_TF32=0 uv run --locked python -m pytest tests/test_aceff2_verification.py \
  --run-data --run-gpu
for molecule in toluene alanine ejm_31 acetate methylammonium
do
  uv run --locked python scripts/benchmark_aceff2.py --fixture "$molecule" \
    --batch-sizes 1 32 --warmup 3 --repeats 9
done
```

`historical-frozen` at `e0c8759` on an M5 Max with MLX 0.31.2: converting the
12,047,031-byte source twice produced the same 3,989,651-byte safetensors file
(SHA-256 `09b0fc5b2d30a79a4c7dcc1699531793e56c5a86f48146848313ddd54fd2a66c`).
Against the frozen toluene energy (-362.461298 kJ/mol), MLX returned -362.461243
on CPU, -362.461456 on default Metal with the precision check, and -362.461395
on Metal with TF32 disabled. Across all five molecules in both Coulomb modes,
the largest absolute difference from NumPy FP64 was 3.73e-6 eV for energy,
8.65e-5 eV/A for a force component, and 4.09e-6 e for a charge channel.

`historical-frozen` at `0d0d98a`: the demo uses
[FIRE](https://doi.org/10.1103/PhysRevLett.97.170201) fallback inside the
500-step budget when L-BFGS stops short of 0.001 eV/A, reaching the tighter
target on all nine conformer starts. The table below records both slot medians
in **ms per batch** (energy plus forces with sync, Low Power Mode, AC power)
plus the larger batch-32 Metal peak memory in decimal MB.

| Molecule | Atoms | CPU x1 | Metal x1 | CPU x32 | Metal x32 | Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acetate (-1) | 7 | 6.61 / 6.58 | 5.59 / 5.58 | 42.31 / 42.14 | 8.76 / 8.80 | 326 |
| Methylammonium (+1) | 8 | 6.89 / 6.79 | 5.81 / 5.88 | 50.21 / 50.64 | 9.18 / 9.31 | 392 |
| Toluene | 15 | 8.35 / 8.42 | 6.37 / 5.28 | 125.15 / 126.90 | 15.83 / 26.14 | 990 |
| Alanine dipeptide | 22 | 11.52 / 11.75 | 5.87 / 5.69 | 240.01 / 235.79 | 23.50 / 51.60 | 1,619 |
| `ejm_31` | 32 | 17.16 / 17.24 | 6.33 / 6.33 | 440.90 / 440.25 | 80.26 / 99.37 | 2,214 |

Gate R6 recorded
[7.4 to 8.4 ms per hybrid MD step](./mlmm-explicit-water.md#short-dynamics-in-gate-r6)
with `AceFF-2-RESP-1` in Low Power Mode as a validation run rather than a
normal-power benchmark.

### `Graph v2` and embedding notes

`Graph v2` landed with `PET-MAD` in `mlx_atomistic.mlip_graph`, providing
multi-image crystal graphs alongside non-periodic mode, the split
`E_total = E_ref + E_interaction(R)` avoiding FP32 loss of `0.094` to
`0.754 kJ/mol`, fixed-step capacity padding, and exact cell and strain
derivatives at fixed fractional coordinates. Waves A and B added covalent
link atoms and PET-MAD coupling to classical MM. Open work includes
polarization, batched multi-structure graphs, GPU graph construction and
periodic position-dependent charges.

### Try a differentiable active region

`source` The first interface is `mlx_atomistic.mlip.MLIPForceTerm`. Pass a
callable that maps an `MLIPGraph` to one scalar MLX energy in the simulation's
units. The following example uses an analytic energy to make the force
derivative easy to inspect. No model weights are included.

```python
import mlx.core as mx
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.neighbors import build_neighbor_list

def correction(g):
    distance2 = mx.sum(g.edge_vectors**2, axis=1)
    envelope = 1.0 - distance2 / 25.0
    return 0.5 * mx.sum(mx.where(g.edge_mask, envelope**3, 0.0))

cell = Cell.cubic(20.0)
x = mx.array([[0.5, 0, 0], [19.0, 0, 0], [2.0, 1, 0]])
pairs = build_neighbor_list(x, cell, cutoff=5.0, skin=1.0).pairs
term = MLIPForceTerm(correction, [6, 8, 1], cutoff=5.0, active_indices=[0, 1])
energy, forces = term.energy_forces(x, cell, pairs)
```

Each active pair produces two directed edges, hence the one-half factor for this
symmetric pair energy. Use `edge_mask` before summing messages, since the Verlet
list can contain pairs outside the model cutoff. For MD, supply a matching
periodic `NeighborListManager` with a physical cutoff at least as large as the
model cutoff, and use fixed-cell NVE or NVT unless the active term provides a
verified virial.

### 5DFR graph check

`historical-frozen` at `e4bacfb` on CPU and M5 Max Metal: a 5 A model cutoff and
1 A skin gave 1,034,062 candidate pairs on the 23,558-atom prepared system and
matched an independent periodic SciPy tree search exactly across rigid
translation, wrapping, and small displacements. Against independent float64
analytic derivatives, the largest force component error was `4.04e-7` on CPU and
`3.45e-7` on Metal, with inactive forces identically zero.

```bash
uv run --locked --no-default-groups --extra prep --group test python -m pytest \
  tests/test_mlip.py tests/test_mlip_dhfr.py --run-data --run-gpu
```

### How to measure the benefit

`historical-frozen` at `a219226`: the 94,232-atom fixed-cell JAC 4-cell workload
took `1.8169 ms/step` on M5 Max in normal power mode
([ledger](./benchmarks/md-performance-decisions-m5max.md)). `historical-frozen`
at `bba2594`: the 39,710-atom monomeric `mVenus` CHARMM36+NBFIX+CMAP+PME box
took `1.672 ms/step` (`103.32 ns/day`, `skin=3.5` A, 3,500 steps) on M5 Max
Metal against `1.559 ms/step` (`110.85 ns/day`, single) and `1.519 ms/step`
(`113.75 ns/day`, mixed) on OpenMM 8.7 native Metal.

During an approved calibration window, measure MLX CPU and MLX Metal
head to head on matched non-periodic frames before
evaluating hybrid MM-plus-model steps. Keep cutoff, neighbor rebuilds, timestep,
and diagnostics fixed. Record cold first call, graph build, warm-up, median and
tail latency, active plus cache plus peak memory, host transfers,
synchronization, device, power mode, thermal pressure, and precision. Label any
optional OpenMM CPU, OpenCL, or Metal baseline explicitly with its release
version and precision mode.

## 2. Make derivatives and numerical precision observable

`source` The default `backend="auto"` in `RHFConfig`, `UHFConfig`,
`RIMP2Config` and `RIUMP2Config` chooses CPU float64 or Ozaki-II once
per solve. The [planner](../src/mlx_atomistic/qc/_dispatch.py) checks
device and memory constraints, exchange tolerances, or active spin
channels and energy gaps before rounding inputs. Inspect `backend_used`
and `gemm_info` to see what ran. Production solves do not time both
backends or repeat a calculation for parity.

`project-derived` The [Ozaki-II tests](./testing.md#ozaki-ii-precision-checks)
check admitted raw dots against a single rounding to IEEE 754 binary64.
QC row rounding and the double-float energy reduction need separate
[analytic energy checks](../tests/test_qc_auto.py). Use the
[structural planner](./testing.md#checking-automatic-qc-dispatch) during
development. Change thresholds only after an approved offline calibration
on a quiescent host with normal power mode and AC power. Compare warmed wall
times, numerical differences and actual routes. Include active and cached
memory in performance reports.

Keep a pure MLX energy path as the derivative reference. Check forces with
coordinate perturbations, virials with homogeneous strain, and parameter
gradients with a short fixed-seed trajectory. Track neighbor-list validity over
the entire perturbation, keep discrete choices such as image indices outside the
gradient, and add custom vector-Jacobian products only after matching the
reference.

| Operation | Precision experiment | Decision criterion |
| --- | --- | --- |
| Model message passing | Compare FP16 and BF16 with FP32 on supported hardware | Force tails and derivative errors at a measured latency and memory cost |
| Geometry and integration | Compare FP32 with compensated / dual-single position, velocity, and SHAKE updates | Long-run drift, constraint residuals, and restart reproducibility |
| Compact DFT and QC reductions | Compare device sums with Ozaki-II and selective CPU FP64 over shared memory | SCF residuals, force balance, stress, and wall time including synchronization |

Do not infer storage traffic, accelerator use, power, or throughput from unified
memory capacity. The
[MgO frozen-operator study](./dft-gth-transferability.md#precision-at-higher-cutoffs)
shows why an accurate final scalar sum alone can leave inaccurate orbital
actions. Test higher-precision kernels where the measured error originates.

## 3. Establish a small-cell DFT reference

`source` The [DFT roadmap](./dft-roadmap.md#general-core-exit-criteria)
records seven closed phases. [Phase 7](./dft-roadmap.md#phase-7-expand-pseudopotential-transferability)
has an implementation, but MgO transferability failures and incomplete
identities for older calculations still block a general pseudopotential
claim. Retain the failed cases as regression evidence.

The next comparison uses the **same scalar norm-conserving ONCVPSP
(UPF) file** in MLX and Quantum ESPRESSO. Begin with primitive diamond Si, a
nonzero atomic displacement, and a cell strain. Lock input hashes, PBE
conventions, k points, occupations, cutoff and grid convergence, pressure sign,
reference build, and tolerances before collecting results. Compare relative
energies, forces, and the full stress tensor.

The Si ONCV execution fixture exercises a real file without nonlinear core
correction (NLCC). Before admitting PseudoDojo inputs that require NLCC,
implement core density in the exchange-correlation energy and potential plus its
force and strain derivatives, then verify against a matched source. PseudoDojo
PBE Standard v0.5 keeps `Mg` as q10 at 42 Ha and requires NLCC for `Si` and `O`,
so switching pseudopotentials alone does not eliminate high-cutoff or NLCC work.
See the [DFT roadmap](./dft-roadmap.md) for the separate GTH exit criteria.

Prioritize Kerker preconditioning for charge mixing, superposition of atomic
densities for initialization, and an analytic PBE potential checked against the
current autodiff derivative. Compare iterations and full SCF wall time at
identical residual gates. Cold and Methfessel-Paxton smearing need separate
occupation, energy, and stress checks. `r2SCAN` and D3/D4 dispersion follow with
independent force and stress references. Only validated configurations should
supply active-learning labels.
