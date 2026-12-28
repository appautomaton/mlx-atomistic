# OpenMM OpenCL for Amber20 Cellulose & STMV on Apple M5 Max

`historical-frozen` · On 2026-05-15, OpenMM `8.5.1.dev-f7fa0c2` ran
Cellulose and STMV on the Apple M5 Max using single-precision OpenCL.
The other devices use published results from different OpenMM builds.
These figures describe OpenMM only.

## Result

| Test | Atoms | M5 Max OpenCL (ns/day) | A100 (ns/day)² | H100 1× (ns/day)² | H100 4× (ns/day)² | B200 (ns/day)² | M5 Max / A100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cellulose PME | 408,609 | **55.89** | 131.85 | 216.98 | 342.21 | 276.41 | **42%** |
| STMV PME | 1,067,095 | **18.14** | 46.05 | 70.16 | 147.09 | 116.91 | **39%** |

² [openmm.org/benchmarks](https://openmm.org/benchmarks), OpenMM 8.4.

Both systems ran to completion. These timings alone cannot establish a
memory limit or identify a bottleneck in the PME calculation.

## Provenance

- Platform: OpenCL
- OpenCL platform name: Apple
- Device: Apple M5 Max (DeviceIndex 0)
- Date: 2026-05-15
- Raw output: `results/openmm-opencl-amber20-m5max.json` (gitignored)

## External inputs

These tests require the AMBER 20 Benchmark Suite (not shipped with OpenMM):

| Field | Value |
|---|---|
| Source | `https://ambermd.org/Amber20_Benchmark_Suite.tar.gz` |
| Tarball size | ~75 MB |
| Extracted size | ~411 MB |
| Local path | `results/inputs/Amber20_Benchmark_Suite/` (gitignored) |
| Fetched | 2026-05-15 |

## Config

| Parameter | Cellulose | STMV |
|---|---|---|
| Force field | AMBER (suite default) | AMBER (suite default) |
| Integrator | Langevin (NVT) | Langevin (NVT) |
| Timestep | 4 fs | 4 fs |
| Constraints | HBonds | HBonds |
| Hydrogen mass | 1.5 amu | 1.5 amu |
| PME cutoff | 0.9 nm | 0.9 nm |
| Precision | single | single |
| Target wall time | 30 s | 30 s |

See the [reference harness](./m5max-reference-engines.md#reproducer) for the
OpenCL command plan and the separate June measurements.
