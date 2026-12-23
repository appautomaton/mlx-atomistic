# Validation and Performance

This guide covers the force-validation gauntlet, stability checks, benchmark
harnesses, and latest committed Apple M5 Max performance summaries.

## Latest Committed M5 Max Benchmarks

These rows summarize the latest committed normal-power Apple M5 Max baselines
(`current-verified` at their recorded commits, with raw JSON outputs stored
under gitignored `results/`):

- **MD PME NVT (`a219226`, 2026-08-24, three 750-step 4 fs repeats):**
  `0.5694 ms/step` median on 5DFR (23,558 atoms), `1.8169 ms/step` median on
  charged JAC 4-cell (94,232 atoms), and `1.9479 ms/step` median on CHARMM
  NBFIX/CMAP GPCRmd 729 (92,001 atoms). On the matched JAC 94k protocol against
  single-precision OpenMM/OpenCL (`1.2221 ms/step`), MLX measured
  `1.8150 ms/step`, a `1.485x` wall ratio. Earlier snapshots (such as the
  2026-07-15 bounded GPCRmd closure and 2026-08-11 `5.2701x` JAC ratio) are
  retained as `historical-frozen` records. See the
  [MD performance decision ledger](./benchmarks/md-performance-decisions-m5max.md).
- **Periodic DFT (`1c92075`, 2026-08-17, 8-atom diamond Si, PBE/GTH-q4, 25 Ha,
  56x56x56 FFT, 6x6x6 k-mesh):** complete 14-cycle SCF wall dropped from
  `152.291 s` (historical baseline) to `44.914 s` (paired diagnostic). See the
  [DFT performance decision ledger](./benchmarks/dft-performance-decisions-m5max.md)
  and [DFT material-validation ledger](./benchmarks/dft-material-validation.md).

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
  [`docs/roadmap.md#run-aceff-20-locally`](./roadmap.md#run-aceff-20-locally).
- **Differentiable active regions (`MLIPForceTerm`):** `tests/test_mlip.py`
  (unit and MD integration checks on CPU) and `tests/test_mlip_dhfr.py`
  (periodic 5DFR graph and analytic derivative check with `--run-data --run-gpu`).
  See [`docs/roadmap.md#try-a-differentiable-active-region`](./roadmap.md#try-a-differentiable-active-region).
- **BioEmu-2 Chignolin:** `tests/test_bioemu2_smoke.py` (contract tests in the
  default lane, plus real-weight Gate A smoke check with `--run-data --run-gpu`
  and `MLX_ENABLE_TF32=0`) and `scripts/demo_bioemu2_chignolin.py`
  (single-sample `GYDPETGTWG` PDB generation and `--smoke-only`). Upstream
  notices live in `src/mlx_atomistic/BIOEMU2_NOTICES.txt`.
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
  [commands](./pet-mad.md#run-the-gates).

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
[explicit-water plan](./mlmm-explicit-water.md) holds the complete tables, limits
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
[explicit-water plan](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) holds every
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
the same uncommitted code. The [explicit-water plan](./mlmm-explicit-water.md)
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
