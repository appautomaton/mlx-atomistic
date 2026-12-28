# OpenMM OpenCL for ApoA1 on Apple M5 Max

`historical-frozen` · On 2026-05-15, OpenMM `8.5.1.dev-f7fa0c2` ran
ApoA1 on the Apple M5 Max using single-precision OpenCL.
The other devices use published results from different OpenMM builds.
These figures describe OpenMM only.

## Result

| Test | M5 Max OpenCL (ns/day) | M1 Max OpenCL (ns/day)¹ | A100 (ns/day)² | H100 (ns/day)² | B200 (ns/day)² |
|---|---:|---:|---:|---:|---:|
| ApoA1 RF | **331.8** | 41.7 | 615.9 | 921.8 | 1000.8 |
| ApoA1 PME | **231.1** | 31.7 | 479.7 | 742.1 | 875.9 |
| ApoA1 LJPME | **172.9** | 25.4 | 356.7 | 553.8 | 655.1 |

¹ philipturner, [openmm/openmm#3847](https://github.com/openmm/openmm/issues/3847) (2022, OpenMM dev branch).
² [openmm.org/benchmarks](https://openmm.org/benchmarks), OpenMM 8.4.

The measurements cover OpenCL only. They give no estimate of native Metal
throughput or energy efficiency.

## Provenance

- Platform: OpenCL
- OpenCL platform name: Apple
- Device: Apple M5 Max (DeviceIndex 0)
- Date: 2026-05-15
- Raw output: `results/openmm-opencl-apoa1-m5max.json` (gitignored)

## Config

| Parameter | Value |
|---|---|
| Force field | AMBER14 |
| Integrator | Langevin (NVT) |
| Timestep | 4 fs |
| Constraints | HBonds |
| Hydrogen mass | 1.5 amu |
| PME cutoff | 0.9 nm (RF uses 1.0 nm) |
| Precision | single |
| Target wall time | 30 s per test |

See the [reference harness](./m5max-reference-engines.md#reproducer) for the
OpenCL command plan and the separate June measurements.
