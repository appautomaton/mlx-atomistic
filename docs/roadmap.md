# Engineering Roadmap

`mlx_atomistic` is an Apple-Silicon-native, Torch-free, differentiable
five-scale atomistic platform built on MLX and Metal. One Python process on
unified memory brings together classical molecular dynamics (MD), machine
learning interatomic potentials and ML/MM, all-electron post-Hartree-Fock
quantum chemistry (`qc`), periodic plane-wave DFT (`dft`), and conformational
sampling (`BioEmu-2` and normalizing flows).

The strategic goal is not to chase single-digit throughput wins over OpenMM's
C++ Metal backend on standalone classical protein MD. Classical Metal MD already
reaches `91%` to `93%` of OpenMM 8.7 native Metal speed on realistic solvated
proteins and serves as the fast solvent and environment engine. The primary
product differentiators are zero-OpenMM native structure preparation,
differentiable covalent ML/MM, Metal-accelerated quantum chemistry and
excited-state photophysics, and bit-reproducible deterministic trajectories in a
single MLX graph.

This is the active engineering plan. The
[runtime boundaries](./runtime-boundaries.md) and
[validation ledger](./validation-and-performance.md) describe what users can
rely on today.

## Completed Foundation (`main @ bba2594`)

| Area | Status | Landed capabilities and key evidence |
| --- | --- | --- |
| Classical Metal MD | `current-verified` | `mlx_interaction32` SIMD32 Metal kernel, CHARMM36/AMBER/GROMACS topology importers, type-pair NBFIX, CMAP, CHARMM harmonic impropers, PME, SETTLE/SHAKE, HMR, deterministic fixed-point replay (`0.0` A split replay on DHFR NPT). On Apple M5 Max (`39,710`-atom solvated `mVenus` PDB `7PNN`, `2` fs, `PME 64^3`, `cutoff=10.0` A, `25` NBFIX pairs, `3,500` steps), `mlx_atomistic` reaches `103.32 ns/day` (`1.672 ms/step`, `37.2 MB` active / `93.3 MB` peak, `RMS\|dF\| = 0.00164 kJ/(mol*A)` vs OpenMM 8.7 FP64 `Reference`) against `110.85 ns/day` (`single`) and `113.75 ns/day` (`mixed`) on OpenMM 8.7 native Metal (`91%` to `93%`). |
| Local ML/MM and MLIP | `current-verified` | Native Torch-free `AceFF-2.0`, `AceFF-2-RESP-1` (geometry-dependent charges with complete Ewald coupling and exact `-(dq/dR)^T (dE/dq)`, gates R0 to R7 pass), `PET-MAD` XS/S/M (`Graph v2`, elements 1 to 102, analytic stress), charged-solute ML/MM, gas-phase `MLIPForceTerm`, and `BehlerParrinelloMLP` trainer. |
| Post-HF Quantum Chemistry (`qc`) | `current-verified` | Autonomous pure-Python GTO integrals (`l <= 6`) and 8 bundled basis sets (`Z = 1..36`), `RI-RHF`, `RI-UHF`, `RI-MP2`, `RI-UMP2`, `RI-CCSD`, `RI-CCSD(T)`, Ozaki-II FP64 emulation, and closed-shell analytic `RI-RHF`/`RI-MP2` nuclear gradients with `QCForceTerm`. |
| Enhanced Sampling and Free Energy | `current-verified` | Metadynamics, 1D collective variables, harmonic umbrella sampling, correlated Woodbury 1D MBAR PMF, momentum-conserving steering, native NEB and CI-NEB, Beutler soft-core LJ and PME alchemical potentials, COM and 6-DOF Boresch restraints, zero-cancellation FP64 `evaluate_alchemical_u_kn`, and `assemble_abfe_cycle`. |
| Conformational Sampling | `current-verified` | Torch-free BioEmu-2 structure and verified `equilibrium` modes, denoising trajectories, chunked ensemble sampling, pure-MLX `RealNVPFlow` Boltzmann generator, and FP64 reweighting. |
| Periodic DFT and Atomic Reference | `current-verified` | Periodic PBE plane-wave DFT with stress, phonons, BOMD, UPF `PP_PSWFC`, FP64 radial atomic DFT, and constant-density PME reciprocal grids. See [DFT roadmap](./dft-roadmap.md) for periodic pseudopotential gates. |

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

1. **Production NPT maturation.** General triclinic PME (including
   truncated-octahedral and rhombic-dodecahedral boxes with exact
   perpendicular-height cutoff validation), full `3 x 3` analytic PME and
   nonbonded virials, and the stochastic cell-rescaling (`CRescaleBarostat`,
   Bernetti-Bussi JCP 2020) barostat are now implemented in `mlx_atomistic`.
   Multi-nanosecond equilibrium certification on bulk water and DHFR with block
   uncertainties and effective sample sizes remains queued.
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

Wave C targets end-to-end photophysics on Apple Silicon, using monomeric
`mVenus` (`7PNN`, anionic `CR2` + protonated `Glu221` in explicit buffer) as the
flagship scientific benchmark covering absorption (`~515 nm`), fluorescence
emission (`~528 nm`), `~25 us` triplet dark-state (`T1`) kinetics, and `> 700 nm`
optical modulation (`T1 -> Tn -> rISC -> S1`).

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
   NIR absorption (`T1 -> Tn` above `700 nm`) with excited-state `<S^2>`
   diagnostics, exact closed-shell `RI-CIS` analytic nuclear gradients
   (`run_ri_cis_gradient` and `CISForceTerm`) for `S1` geometry relaxation and
   Stokes shifts, exact 1-electron Breit-Pauli spin-orbit coupling
   (`compute_soc_1e_integrals`, `compute_cis_soc`, `compute_s0_triplet_soc`),
   and photophysical rate/kinetics modeling (`einstein_radiative_rate`,
   `broadened_spectrum`, `marcus_jortner_isc_rate`, `solve_master_equation`,
   `compute_optical_modulation_curve`). `RI-TD-DFT` remains optional future
   work alongside the landed `RI-CIS`/`RI-CIS(D)`/`RI-ADC(2)`/`RI-UADC(2)`
   wavefunction stack.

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
- Chasing isolated single-digit classical PME micro-optimizations ahead of
  Waves A to C. Multi-kernel step fusion and two-level neighbor schedules remain
  an optional later performance track once general atom counts and NPT are
  unlocked.

## 1. Local ML/MM Architecture and Verified Models

Start with one whole molecule in explicit water, then extend to covalently
embedded active regions in Wave A. `AceFF-2.0` and `AceFF-2-RESP-1` supply the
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
   `-(dq/dR)^T (dE/dq)`). `current-verified` at `07b4c64`, all
   [gates R0 to R7](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) pass
   under an explicit waiver of Gate 8's integration-order check.
3. **PET-MAD with `Graph v2` (landed).** Cartesian Transformer without
   spherical harmonics in sizes XS, S, and M covering elements 1 to 102 for
   molecules, slabs, and crystals (`current-verified` at `cdd021c`, all
   applicable [gates](./pet-mad.md#results) pass). Forces and stress are exact
   energy derivatives. Coupling to classical MM and dispersion support remain
   planned for Wave B.
4. **Conformational sampling and normalizing flows (landed).**
   [`scripts/demo_bioemu2_chignolin.py`](../scripts/demo_bioemu2_chignolin.py)
   and `_bioemu2_model.py` run BioEmu-2 in strict FP32 MLX (`MLX_ENABLE_TF32=0`)
   with bundled upstream notices in
   [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](../src/mlx_atomistic/BIOEMU2_NOTICES.txt).
   PR #100 (`265a9ec`, `current-verified`) verified upstream `equilibrium` mode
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

- **Deferred, `AceFF-2-OMOL`.** Schedule in Wave B when active regions require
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
derivatives at fixed fractional coordinates. Open items carried into Waves A and
B are coupling `PET-MAD` to classical MM, covalent link atoms and polarization,
batched multi-structure graphs, GPU graph construction, and periodic
position-dependent charges.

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
([ledger](./benchmarks/md-performance-decisions-m5max.md)). `current-verified`
at `bba2594`: the 39,710-atom monomeric `mVenus` CHARMM36+NBFIX+CMAP+PME box
took `1.672 ms/step` (`103.32 ns/day`, `skin=3.5` A, 3,500 steps) on M5 Max
Metal against `1.559 ms/step` (`110.85 ns/day`, single) and `1.519 ms/step`
(`113.75 ns/day`, mixed) on OpenMM 8.7 native Metal.

Measure MLX CPU and MLX Metal head to head on matched non-periodic frames before
evaluating hybrid MM-plus-model steps. Keep cutoff, neighbor rebuilds, timestep,
and diagnostics fixed. Record cold first call, graph build, warm-up, median and
tail latency, active plus cache plus peak memory, host transfers,
synchronization, device, power mode, thermal pressure, and precision. Label any
optional OpenMM CPU, OpenCL, or Metal baseline explicitly with its release
version and precision mode.

## 2. Make derivatives and numerical precision observable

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

Keep existing periodic DFT code and gates intact. When periodic DFT work resumes
in Wave D, the bounded return point is the **same scalar norm-conserving ONCVPSP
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
