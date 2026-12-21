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
uv run --locked --no-default-groups --extra prep --group test python -m pytest -m "not slow"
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

## Benchmark Reports

Per-run benchmark write-ups live under [`docs/benchmarks/`](./benchmarks/),
indexed by [`docs/benchmarks/README.md`](./benchmarks/README.md). Each report
records hardware, engine version, configuration, the reproducer command, and
evidence status (`source`, `project-derived`, `historical-frozen`, or
`current-verified`). Raw JSON output is written under gitignored `results/`.
