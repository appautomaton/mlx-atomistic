# OpenMM OpenCL for DHFR on Apple M5 Max

`historical-frozen` · On 2026-05-15, OpenMM `8.5.1.dev-f7fa0c2` ran
DHFR on the Apple M5 Max using single-precision OpenCL.
The other devices use published results from different OpenMM builds.
These figures describe OpenMM only.

## Result

| Test | M5 Max OpenCL (ns/day) | A100 (ns/day)² | H100 (ns/day)² | B200 (ns/day)² | M5 Max / A100 |
|---|---:|---:|---:|---:|---:|
| DHFR Implicit (GBSA) | **1762.1** | 1942.2 | 2498.6 | 2268.4 | **91%** |
| DHFR Explicit-RF | **1018.4** | 1460.6 | 1873.2 | 1802.3 | **70%** |
| DHFR Explicit-PME | **752.5** | 1286.6 | 1704.5 | 1658.7 | **58%** |

² [openmm.org/benchmarks](https://openmm.org/benchmarks), OpenMM 8.4.

The explicit PME row uses `5dfr_solv-cube_equil.pdb`. The
[AMBER20 JAC preparation](./scalable-charged-pme-runtime-m5max.md)
uses the same protein with different inputs. Keep the two timings separate.

## Provenance

- Platform: OpenCL
- OpenCL platform name: Apple
- Device: Apple M5 Max (DeviceIndex 0)
- Date: 2026-05-15
- Raw output: `results/openmm-opencl-dhfr-m5max.json` (gitignored)

## Config

| Parameter | Value |
|---|---|
| Force field | AMBER99SB |
| Integrator | Langevin (NVT) |
| Timestep | 4 fs |
| Constraints | HBonds |
| Hydrogen mass | 1.5 amu |
| Cutoff | 0.9 nm (PME) / 1.0 nm (RF) / 2.0 nm (implicit) |
| Precision | single |
| Target wall time | 30 s per test |

See the [reference harness](./m5max-reference-engines.md#reproducer) for the
OpenCL command plan and the separate June measurements.
