# Validation and Performance

Use the force and stability checks below to test numerical accuracy.
For performance comparisons, match the workload, device, precision and
timing window. The following Apple M5 Max measurements apply to the
revisions recorded in each report.

- [Fixed-cell MD](./benchmarks/md-performance-decisions-m5max.md#fixed-cell-nvt-on-2026-08-24) measures time per step. The JAC comparison used OpenMM on OpenCL. It does not test pressure control or ensemble averages.
- [Periodic DFT](./benchmarks/dft-performance-decisions-m5max.md) measures the time to converge a silicon calculation. Use the [material validation results](./benchmarks/dft-material-validation.md) for errors in physical observables.

## Force Validation

`mlx_atomistic.validation` compares each force term against central
finite-difference forces:

```python
from mlx_atomistic.validation import run_force_validation_suite

results = run_force_validation_suite(seed=7, cases_per_term=1)
```

Each `ForceValidationResult` reports:

- maximum absolute force error
- RMS force error
- atom and coordinate of the worst error
- seed, tolerance, and pass/fail status

The command-line gauntlet emits JSON or CSV:

```bash
uv run python -m mlx_atomistic.benchmarks.validation_gauntlet --json
uv run python -m mlx_atomistic.benchmarks.validation_gauntlet --csv validation.csv
```

The default suite is intentionally small for rapid checks. Increase
`--cases-per-term` before trusting a larger change.

## Stability Diagnostics

The stability benchmark runs:

- bonded-chain NVE at multiple `dt` values
- LJ-liquid NVE
- LJ-liquid Langevin NVT

It records energy drift, relative drift, mean and final temperature, pair
counts, neighbor-list rebuilds, and nonfinite diagnostics:

```bash
uv run python -m mlx_atomistic.benchmarks.stability --json
uv run python -m mlx_atomistic.benchmarks.stability --sizes 128,512,2048 --csv stability.csv
```

`8192` particles is supported as an opt-in size and stays out of routine checks.

## Performance Harnesses

The LJ MD benchmark supports JSON and CSV output:

```bash
uv run python -m mlx_atomistic.benchmarks.lj_md --sizes 128,512,2048 --steps 20 --json
uv run python -m mlx_atomistic.benchmarks.lj_md --sizes 128,512,2048 --steps 20 --csv lj.csv
```

The MM force-term benchmark separates individual kernel paths:

- bonded terms
- neighbor-list construction
- LJ pair-list evaluation
- direct cutoff Coulomb evaluation
- combined mixed LJ and Coulomb nonbonded evaluation
- distance-constraint projection

```bash
uv run python -m mlx_atomistic.benchmarks.mm_force_terms --particles 128 --evaluations 20 --json
```

For full production MD runs across 5DFR, JAC, GPCRmd, water, and ApoA1, use
the canonical suite documented in [`docs/benchmarks/md-suite.md`](./benchmarks/md-suite.md):

```bash
uv run python -m mlx_atomistic.benchmarks.md_suite list
```

## Development Gate

For routine local development:

```bash
uv run --locked --no-default-groups --group test ruff check src tests scripts
uv run --locked --no-default-groups --extra prep --group test python -m pytest -m "not slow" -n 4 --dist loadfile -rs
uv run python -m mlx_atomistic.benchmarks.validation_gauntlet --json
uv run python -m mlx_atomistic.benchmarks.stability --sizes 16 --steps 2 --bonded-steps 2 --dt-values 0.001 --json
```

Run larger Metal benchmark matrices one at a time outside the fast test loop so
concurrent jobs never contend for the same GPU. Formal DFT performance
governance tests remain opt-in through `--run-perf -m perf`.

## OpenMM/OpenCL Reference

OpenMM stays strictly outside the product runtime path, while providing a local
reference ceiling for GPU/OpenCL comparisons through `scripts/`:

```bash
uv run python scripts/benchmark_openmm_opencl.py --json
uv run python scripts/benchmark_openmm_opencl.py --particles 4096 --steps 1000 --platform OpenCL --csv openmm-opencl.csv
```

The script emits OpenMM version, available platforms, selected platform
properties, steps/s, ns/day, and final energy and finite-state diagnostics.

## ML Verification and Demos

The Torch-free ML interatomic potential and conformational sampling lanes keep
weights under gitignored `results/models/`. Local verification scripts and test
files cover:

- **AceFF-2.0 (`TensorNet2`):** `tests/test_aceff2_verification.py` (parity,
  precision check, and conversion checks with `--run-data --run-gpu` and
  `MLX_ENABLE_TF32=0`) and `scripts/benchmark_aceff2.py` (batch latency and
  memory across isolated molecules). See
  [Run AceFF 2.0 locally](#run-aceff-20-locally).
- **Differentiable active regions (`MLIPForceTerm`):** `tests/test_mlip.py`
  (unit and MD integration checks on CPU) and `tests/test_mlip_dhfr.py`
  (periodic 5DFR graph and analytic derivative check with `--run-data --run-gpu`).
  See [Try a differentiable active region](#try-a-differentiable-active-region).
- **BioEmu-2 Chignolin:** `tests/test_bioemu2_smoke.py` (contract tests in the
  default lane, plus real-weight Gate A smoke check with `--run-data --run-gpu`
  and `MLX_ENABLE_TF32=0`) and `scripts/demo_bioemu2_chignolin.py`
  (single-sample `GYDPETGTWG` PDB generation and `--smoke-only`). Upstream
  notices live in `src/mlx_atomistic/BIOEMU2_NOTICES.txt`.
  Repeat BioEmu-2 results from version 0.1.0 if they were computed on Metal
  without `MLX_ENABLE_TF32=0`. One pair update was then wrong. The demo script
  sets the variable to 0 only if it is unset, so a run with another value is
  affected too.
- **Explicit-water ML/MM (`AceFFSoluteForceTerm`):** `tests/test_mlmm_strip.py`,
  `tests/test_mlmm_adapter.py` and `tests/test_mlmm_gate8_nve.py` run on CPU
  without weights. `tests/test_mlmm_openmm_reference.py` and
  `tests/test_mlmm_hybrid_gates.py` compare with OpenMM and the real weights, and
  `scripts/run_mlmm_gate8_nve.py` runs the energy conservation test on Metal.
- **AceFF-2-RESP-1 (`TensorNet2`, `AceFFRespSoluteForceTerm`):**
  `tests/test_tensornet2_resp.py` checks the model and `tests/test_mlmm_resp.py`
  checks the coupling to the water. Both use synthetic weights by default and the
  real weights with `--run-data`. `scripts/run_resp1_gates.py` runs short dynamics
  and compares the three charge arms on Metal, and `tests/test_resp1_gates.py`
  checks its analysis. The
  [gate commands](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) list the
  flags for each gate.

- **PET-MAD XS, S and M (`PETForceTerm`):** `tests/test_mlip_graph.py`,
  `tests/test_pet.py`, `tests/test_pet_weights.py` and `tests/test_pet_interfaces.py`
  run on the CPU with random weights. `tests/test_pet_gates.py` holds the CPU gates of
  XS, `tests/test_pet_metal_gates.py` its Metal gates, and
  `tests/test_pet_size_gates.py` all gates of S and M. See the
  [commands](./pet-mad.md#run-the-gates) for v1.6. The [version 2 checks](./pet-mad.md#validation-of-version-2)
  use `tests/test_pet_mad2.py` with small, separate controls.
- **DPA-4.5-Plus (`DPA4ForceTerm`):** `tests/test_dpa4.py` and `tests/test_dpa4_weights.py`
  run on the CPU with a random network that the official code also evaluated.
  `tests/test_dpa4_gates.py` holds the checks with the real weights and on Metal. They cover
  energy, forces and virial of single structures. [Molecular dynamics is not validated](./dpa45.md).
- **MACE (`MACEForceTerm`):** `tests/test_mace.py` runs on the CPU and compares every
  operator with a separate NumPy version. `tests/test_mace_metal.py` compares FP32 on Metal
  with FP64. The [MACE page](./mace.md#results) holds the results, limits and commands.

### Reusing BioEmu-2 pair biases

`run_edm_sampler` and `sample_bioemu2_ensemble` retain unmasked FP32
attention biases for one call. Samples in the same batch and successive
ensemble chunks share these projections. Each step still computes the
noise and time conditioning, queries, keys, values and masked attention.
Keep the inputs and weights fixed during the call. Later calls build fresh
projections, even when given the same precomputed trunk and static context.

`pair_bias_cache_bytes` defaults to 64 MiB. Set it to zero for an uncached
control. A single denoising pass or a budget too small for all projections
also skips retention. This limit is separate from the MLX allocator cache
limit. The sampling reservation includes the retained projections, temporary
workspace, noise and outputs.

`project-derived` With the preview checkpoint, ten tokens and 96 padded
atoms, the projections for one Chignolin input occupy 3,248,128 bytes.
The [pair-bias tests](../tests/test_bioemu2_pair_bias.py) compare cached and
uncached trajectories at the same injected noise and count projections on
CPU and, with `MLX_ENABLE_TF32=0` and `--run-gpu`, on Metal.

### Model validation criteria

Choose a whole molecule in explicit water or a covalently embedded active
region. `AceFF-2.0` and `AceFF-2-RESP-1` supply the
active region's internal energy while classical MM keeps the surrounding
solvent, protein scaffold, and coupling interactions. The active region's
classical internal terms must be removed first so interactions are never double
counted.

For a covalently embedded region, `mlx_atomistic.mlmm.CovalentMLMMForceTerm` also
accepts PET, MACE and the molecular terms of `mlx_atomistic.qc`. It converts the
units of these built-in terms to those of the system. Build the term for an
isolated cluster, with the active atoms in the order of `active_indices` and then
the link atoms. The units of a custom term are unknown, so pass `length_scale` and
`energy_scale` if it does not use those of the system.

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

The December 2026 comparison set included AIMNet2-2025 as a latency
baseline and OrbMol-v2 as a candidate for charged and open-shell
molecules. Model selection requires evidence for the intended observable.
See the [mVenus method selection criteria](./mvenus-validation.md#4-select-the-ensemble-solver-before-a-blind-test).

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

The [JAC run](./benchmarks/md-performance-decisions-m5max.md#fixed-cell-nvt-on-2026-08-24)
used OpenMM on OpenCL. The [mVenus run](./benchmarks/md-performance-decisions-m5max.md#mvenus-on-native-metal)
used OpenMM on native Metal. Both measured classical MD. Neither isolates
the cost of adding a machine-learned potential.

During an approved calibration window, measure MLX CPU and MLX Metal
head to head on matched non-periodic frames before
evaluating hybrid MM-plus-model steps. Keep cutoff, neighbor rebuilds, timestep,
and diagnostics fixed. Record cold first call, graph build, warm-up, median and
tail latency, active plus cache plus peak memory, host transfers,
synchronization, device, power mode, thermal pressure, and precision. Label any
optional OpenMM CPU, OpenCL, or Metal baseline explicitly with its release
version and precision mode.

## PET-MAD Gates

PET-MAD v1.6.0 is a machine-learned potential for the elements 1 to 102. Ten gates
with limits frozen in advance check the port. **XS passes gates P0 to P8, and P9 only
reports for it. S and M pass every gate that applies.** Gate P2 does not apply to them,
because upstream publishes no reference values for these sizes.
`current-verified` at `cdd021c` with MLX 0.33.0 on an Apple M5 Max. The
[PET-MAD page](./pet-mad.md#results) holds the tables, limits and commands.

- **Reference.** An independent FP64 NumPy implementation reproduces the published
  upstream values of XS within 1.4 × 10⁻¹³ eV/Å. MLX in FP64 agrees with it.
- **Metal.** The largest force error in FP32 is 1.2 × 10⁻⁴ eV/Å for XS, 1.0 × 10⁻⁴ for S
  and 1.5 × 10⁻⁴ for M. The limits are 2 × 10⁻³ for XS and S and 3 × 10⁻³ for M.
- **Energy conservation.** The drift bound of 64 silicon atoms is at most
  2.5 × 10⁻⁴ kJ/mol/ps for each atom. The limit is 0.005. The ratio between two time
  steps is 3.98 to 4.02, as expected for a second-order integrator.
- **DFT.** The force errors on samples of the MAD-1.6 test set are 71.38, 41.57 and
  30.85 meV/Å. The published values for the whole set are 71.64, 41.65 and 29.73, and
  each lies inside the 95% interval of its sample.

The gates support no claim about liquid water, dispersion, constant pressure, collisions
or agreement with experiment.

## Explicit-Water ML/MM Gates

AceFF-2.0 supplies the internal energy of one alanine dipeptide. Classical MM
supplies 749 waters and every solute-water interaction. Eight gates with limits
locked in advance check this hybrid. **Gates 1 to 7 pass and gate 8 does not.**

All rows are `project-derived` on an Apple M5 Max with MLX 0.31.2 and OpenMM
8.5.1, from code that was not yet committed on top of `3c6b672`. The
[explicit-water validation report](./mlmm-explicit-water.md) holds the complete tables, limits
and commands.

| Gate | Backend | Main result | Limit | Verdict |
| --- | --- | --- | --- | --- |
| 1. Accounting | CPU | Every row count, exclusion and rejected input is exact | Exact | Pass |
| 2 and 3. Full and stripped classical systems against OpenMM | CPU | Force error at most 0.016 kJ/mol/nm, nonbonded energy within 6.8 × 10⁻⁶ relative | 12 and 5 × 10⁻⁵ | Pass |
| 4. Removed energy against an OpenMM vacuum molecule | CPU | Within 5.4 × 10⁻⁴ kJ/mol | 0.05 | Pass |
| 5. Hybrid forces against finite differences of an FP64 energy | CPU | At most 0.064 kJ/mol/nm | 12 | Pass |
| 6. Molecule across periodic faces | CPU | AceFF energy within 6.5 × 10⁻⁶ eV | 10⁻⁵ | Pass |
| 7. Metal against CPU, three neighbor lists | Metal | Force error at most 0.017 kJ/mol/nm | 12 | Pass |
| 8. Four 20 ps NVE runs | Metal | Three of four checks pass | All four | **Fail** |

Gate 8 ran on AC power with Low Power Mode off, `MLX_ENABLE_TF32=0` and
`mlx_interaction32`. Its report is `results/mlmm-gate8/report.json`.

| Gate 8 check | Measured | Limit | Result |
| --- | ---: | ---: | --- |
| All values finite, largest solute distance in Å | 9.32 | below 12 | Pass |
| Drift slope of the isolated solute, kJ/mol/ps | +0.0041 ± 0.0005 | 0.02 | Pass |
| Drift slope of the hybrid, kJ/mol/ps | +0.0141 ± 0.0093 | 0.05 | Pass |
| Energy fluctuation at 0.5 fs divided by 0.25 fs | 1.049 | 3.0 to 4.5 | **Fail** |

The last check cannot decide at this precision. Energy steps at the 12 Å cutoff,
which has no switch, contribute about 0.28 kJ/mol. FP32 rounding of the total
energy contributes 0.25 kJ/mol. Neither depends on the time step, and together
they hide the smaller time-step error. The run neither confirms nor refutes
second-order integration for the hybrid.

These gates cover mechanical embedding with fixed solute charges, one neutral
molecule and a fixed cell. They support no claim about sampling, conformer
populations, free energies, constant pressure or performance.

### AceFF-2-RESP-1 Gates

AceFF-2-RESP-1 gives the same solute charges that follow its geometry. Its gates R0 to
R7 cover the checkpoint, model, charges, forces, Ewald coupling, Metal backend, short
dynamics and the comparison of the charge arms. **All eight pass.**
`current-verified` at `07b4c64` with MLX 0.33.0 on an Apple M5 Max. The
[explicit-water validation report](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) holds every
limit, the commands and the evidence labels.

- **Model.** It reproduces the published Wiggle150 errors, 2.67 and 3.41 kcal/mol.
- **Coupling.** The Coulomb correction `dE` agrees with an FP64 Ewald reference from
  OpenMM within 8.6 × 10⁻⁵ kJ/mol on the CPU and 3.1 × 10⁻⁵ kJ/mol on Metal. The limit is
  10⁻⁴. These ten-frame values are `project-derived`.
- **Forces.** The work of the learned force follows the learned energy along 1 ps of
  dynamics with second-order error, at a ratio of 3.92. Without the charge response the
  ratio is 1.02 and the gate rejects it.
- **Drift.** Two 5 ps NVE runs drift by at most 0.030 kJ/mol/ps without cutoff steps. The
  limit is 0.1.

Gate R6 tests the learned force and not the integrator. It does not turn the gate 8
verdict into a pass. The gates support no claim about accuracy against experiment,
sampling, charged solutes or constant pressure.

## Runtime Corrections Found by the ML/MM Gates

The gates exposed five errors in the existing runtime. Each one is fixed and has a
regression test that needs no model weights. The evidence is `project-derived` with
the same uncommitted code. The [explicit-water validation report](./mlmm-explicit-water.md)
gives the causes and measurements.

| Error | Effect before the fix | Test |
| --- | --- | --- |
| **PME real-space energy on CPU.** One long FP32 sum lost small terms. | The energy of the 2,269-atom test system was off by 3.9 kJ/mol. Forces were correct. | `tests/test_pme_real_space_sum.py` |
| **Planar torsions.** The angle came from a clamped cosine. It now comes from a two-argument arctangent. | Torsion forces near 0° and 180° were wrong by up to 8.5 kJ/mol/nm. CMAP forces vanished there. | `tests/test_planar_dihedrals.py` |
| **`mlx_cell_tiles` on Metal.** A grid cell with one atom could overwrite the first tile of the next cell. | Pairs inside the cutoff were lost and forces were wrong by up to 4,500 kJ/mol/nm. Records made with this list after `4625326` need a new run. | `tests/test_neighbor_tile_single_atom_cells.py` |
| **Constraints in `simulate_nve`.** The RATTLE velocity correction was missing. | Constrained molecules lost kinetic energy. The test system lost 1,204 kJ/mol in 0.1 ps. NVT and NPT already had the correction. | `tests/test_rigid_water_dynamics.py` |
| **SETTLE position step.** It subtracted large FP32 coordinates. It now solves for the impulses with three Newton steps. | 749 waters without forces gained 8.7 kJ/mol/ps at 0.5 fs without a thermostat. | `tests/test_rigid_water_dynamics.py` |

The SHAKE solver for X-H groups still has the rounding error that SETTLE had. Its
correction and the new `mlx_cell_tiles` benchmark runs are
[separate follow-up work](./mlmm-explicit-water.md#follow-up-work).

## Benchmark Reports

Per-run benchmark write-ups live under [`docs/benchmarks/`](./benchmarks/),
indexed by [`docs/benchmarks/README.md`](./benchmarks/README.md). Each report
records hardware, engine version, configuration, the reproducer command, and
evidence status (`source`, `project-derived`, `historical-frozen`, or
`current-verified`). Raw JSON output is written under gitignored `results/`.
