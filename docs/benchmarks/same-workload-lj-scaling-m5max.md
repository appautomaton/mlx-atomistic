# Same-Workload LJ Scaling: MLX vs OpenMM vs LAMMPS (M5 Max)

`historical-frozen` · These synthetic Lennard-Jones measurements use the
June 18, 2026 MLX build and June 17 OpenMM and LAMMPS results from the
same M5 Max. They cover the dense and `mlx_cell_pairs` paths. The
[device-built PME schedule](../metal-interaction-engine.md#when-a-run-uses-this-engine)
is a separate workload.

## What is measured

A pure Lennard-Jones fluid (ε = σ = 1, cutoff 2.5σ) integrated under NVE/Langevin
at reduced density 0.8, swept across a particle-count ladder and run on each
engine's GPU path on the same machine. The comparison metric is **`steps_per_s`**
(integration steps per wall-second). Reduced-unit `ns/day` is intentionally not
compared across engines because the reduced timestep has no common physical
meaning.

## Method

| Engine | Path | Command surface | Geometry / units |
| --- | --- | --- | --- |
| `mlx_atomistic` | MLX/Metal GPU | `mlx_atomistic.benchmarks.md_performance` | `fcc_lattice`, reduced units, auto backend |
| OpenMM | OpenCL | `scripts/benchmark_openmm_opencl.py` | synthetic LJ, physical (nm/ps) units |
| LAMMPS | GPU/OpenCL (`lj/cut/gpu`) | `scripts/benchmark_lammps_opencl.py` | same `fcc_lattice`, reduced (`units lj`) |

- **Matched counts per size.** All engines run the same `(particles, steps)`
  at each ladder point; the aggregator (`same_workload_compare.build_scaling_summary`)
  only emits a ratio when particle and step counts match and both engines ran `ok`.
- **MLX and LAMMPS share geometry.** The LAMMPS script reuses the product's own
  `fcc_lattice` (same N, box, initial positions) at reduced density 0.8, so the
  MLX↔LAMMPS comparison is genuinely the same physics (same potential, cutoff,
  units). OpenMM runs the same particle/step counts in physical units and is a
  throughput reference, not a bit-identical workload.
- **MLX dispatch.** The June runs used dense all-pairs below the 1,536-atom
  threshold and `mlx_cell_pairs` above it.
- **Per-size step counts.** Cheap small systems run many steps; expensive large
  systems run fewer, so each point reaches steady state without an unbounded run.
  Steps are matched across engines within each size.

### Two measurement corrections made for this comparison

1. **OpenMM async timing.** OpenCL enqueues integration kernels asynchronously, so
   `integrator.step(n)` can return before the GPU has done the work. The timed
   region now forces the queue to drain (`context.getState(getEnergy=True)`) so
   `wall_s` reflects real compute, not just kernel enqueue. Without this, short
   OpenMM runs reported absurd rates (e.g. ~280k steps/s at 60 steps).
2. **LAMMPS GPU verification.** The LAMMPS log is parsed to confirm the
   `lj/cut/gpu` pair build is actually active; if it cannot be confirmed the row
   is reported as a CPU-only `diagnostic` rather than claimed as OpenCL.

## Comparison limits

- This is a **throughput** comparison (steps/s), not a validation of identical
  trajectories. Neighbor strategy, thermostat, and integrator details differ
  across engines.
- In these runs, LAMMPS and the MLX pair-list path built neighbor lists
  on the host and evaluated pair forces on the GPU.
- MLX uses reduced-unit LJ; OpenMM uses physical units. Only `steps_per_s` is
  compared, and only where N and step counts match.

## Results

Measured on an Apple M5 Max (128 GB), reduced density 0.8, `dt = 0.002`, per-size
step counts (3000 / 2000 / 800 / 300). MLX and LAMMPS share the same `fcc_lattice`
geometry and reduced LJ units; OpenMM runs the same particle/step counts in
physical units. All four sizes are `comparable` and all MLX runs conserved energy
(see note below). Above 1,536 atoms, MLX used `mlx_cell_pairs` with
`block_size=16`, `neighbor_skin=1.2` and one host sync per compiled block.

| atoms | MLX steps/s | MLX backend | OpenMM steps/s | OpenMM/MLX | LAMMPS steps/s | LAMMPS/MLX |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1000  | 1906.8 | `mlx_dense` | 24024.7 | 12.6× | 4358.1 | 2.3× |
| 4000  | 2152.6 | `mlx_cell_pairs` + batched | 4819.9 | 2.2× | 2165.1 | 1.0× |
| 16000 | 663.7  | `mlx_cell_pairs` + batched | 4171.0 | 6.3× | 664.6 | 1.0× |
| 50000 | 200.9  | `mlx_cell_pairs` + batched | 3193.6 | 15.9× | 234.0 | 1.2× |

`ratio = reference_steps_per_s / mlx_steps_per_s` (> 1 means the reference engine
runs more steps/s — the MLX gap).

Three compounding MLX changes produced these numbers, all at identical physics:

1. **Neighbor backend `mlx_cell_blocks` → `mlx_cell_pairs`** (compact real pairs
   instead of ~11× padded candidates): 99.5 / 31.8 / 8.5 → 649 / 180 / 57 steps/s
   at 4k / 16k / 50k (**~6×**). Locked by
   `tests/test_neighbors.py::test_default_backend_switch_preserves_lj_physics`.
2. **Compiled batched-block integrator** (sync once per block, not per step):
   649 / 180 / 57 → 1354 / 346 / 102 steps/s (**2.2× / 1.9× / 1.8×**). The batched
   path uses the same seeded threaded PRNG and the same per-step arithmetic, so it
   reproduces the per-step trajectory to floating-point precision (≈1e-4 energy
   over the run; differences are summation-order ULPs from a larger skin, the same
   class of difference as changing the rebuild interval) — locked by
   `tests/test_nvt.py::test_batched_langevin_matches_per_step`.
3. **Dropped the per-rebuild pair sort** (`NeighborListManager.sort_pairs` now
   defaults to `False`): 1354 / 346 / 102 → 2153 / 664 / 201 steps/s at 4k / 16k /
   50k (**1.6× / 1.9× / 2.0×**). A wall-clock decomposition of a 50k rebuild showed
   the final `np.lexsort` of ~4.8M pairs was **~77% of the rebuild** (~700 ms) and
   bought nothing: MLX scatter-add is insensitive to pair order, so the
   Lennard-Jones energy and forces are unchanged (identical pair sets; residuals
   are summation-order ULPs), and unsorted lists are still deterministic. Locked by
   `tests/test_neighbors.py::test_unsorted_pairs_are_physics_neutral_and_default_in_md_loop`.
   (`cProfile` had mis-attributed the rebuild cost to the Python candidate loop;
   wall-clock timers found the sort. A vectorized candidate generator was
   prototyped and discarded — it gave only ~2% once the sort was gone.)

Cumulatively MLX is **21.6× / 20.9× / 23.6×** faster at 4k / 16k / 50k than the
original `mlx_cell_blocks` baseline.

### Interpretation

At 4,000 and 16,000 atoms the measured MLX and LAMMPS rates were within
1% of each other. At 1,000 atoms LAMMPS ran 2.3 times as many steps per
second as MLX. Comparing rates alone cannot isolate the cost of dispatch,
neighbor construction or force evaluation.

### Energy conservation

This ladder was first run before a correctness fix and exposed a critical bug:
MLX MD did **not conserve energy** on a standard LJ fluid — total energy climbed
every step and diverged to `NaN` within a few thousand steps, which also corrupted
the throughput numbers (a diverging system changes the per-step work and crashed
the neighbor backend at 16k/50k). Root cause: `Cell.wrap` round-tripped through
fractional coordinates, so in float32 it nudged boundary atoms by ~1e-2 each step
(not an exact lattice translation), doing spurious work. The fix makes `wrap` a
direct `x - L·floor(x/L)` translation (matching `minimum_image`); NVE now conserves
energy over long runs and a regression test guards it
(`tests/test_nve.py::test_simulate_nve_conserves_energy_over_long_run`,
`tests/test_core.py::test_wrap_is_exact_lattice_translation`). The numbers above are
post-fix: every MLX run completed with finite, bounded energy drift.

## Reproduce

The full comparison needs both OpenMM and LAMMPS in the
[external reference environment](../runtime-boundaries.md#reference-engines).
Pass `--skip-lammps` if only OpenMM is installed.

```bash
python3 scripts/run_ref.py scripts/run_same_workload_lj_scaling.py \
  --sizes 1000,4000,16000,50000 --steps 3000,2000,800,300 \
  --block-size 16 --neighbor-skin 1.2
```

(`--block-size 1` reproduces the per-step baseline; `--block-size 16
--neighbor-skin 1.2` is the batched fast path reported above. Both are the same
physics — the batched path matches the per-step trajectory to floating-point
precision. The managed neighbor list now defaults to unsorted pairs
(`NeighborListManager.sort_pairs=False`); pass `sort_pairs=True` to restore
canonical `(i, j)` ordering at the cost of a per-rebuild `lexsort`.)

Raw per-engine JSON and the aggregated `summary.json` are written under the
gitignored `results/same-workload-lj-scaling/`. The MLX command stays in the
`mlx_atomistic.benchmarks` module; OpenMM and LAMMPS commands stay under
`scripts/`, per the reference-engine boundary.
