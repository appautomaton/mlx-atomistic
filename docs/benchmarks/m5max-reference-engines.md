# M5 Max Reference Engines

`historical-frozen` · These OpenMM and LAMMPS runs from 2026-06-01
measure each engine on its own inputs. See the
[matched JAC comparison](./md-performance-decisions-m5max.md#fixed-cell-nvt-on-2026-08-24)
for an MLX and OpenMM run with the same protocol.

## Run Summary

| Field | Value |
| --- | --- |
| Raw manifest | `results/m5max-reference/manifest.json` |
| Created | 2026-06-01T01:40:45Z |
| Hardware | Apple M5 Max, Darwin arm64 |
| OpenMM | 8.5.1.dev-f7fa0c2, OpenCL platform available |
| LAMMPS | 20250722, `PKG_GPU=ON`, `GPU_API=opencl`, `GPU_PREC=single` |
| Harness | `scripts/benchmark_m5max_reference.py` |
| Manifest validation | `ok` |
| Suite status | `blocked`, because LAMMPS `rhodo` cannot run with this single-precision OpenCL GPU build |

## OpenMM Reference Results

The harness reran the upstream OpenMM benchmark script with OpenCL, single
precision, and 30-second timing targets. Raw wrappers and upstream JSON live
under `results/m5max-reference/openmm/`.

| Case | Upstream tests | Status | Worst-row ns/day | Raw wrapper |
| --- | --- | ---: | ---: | --- |
| DHFR | `gbsa`, `rf`, `pme` | `ok` | 751.19 | `results/m5max-reference/openmm/dhfr.json` |
| ApoA1 | `apoa1rf`, `apoa1pme`, `apoa1ljpme` | `ok` | 171.31 | `results/m5max-reference/openmm/apoa1.json` |
| Amber20 | `amber20-cellulose`, `amber20-stmv` | `ok` | 18.01 | `results/m5max-reference/openmm/amber20.json` |

The May measurements used separate runs.

- [OpenMM OpenCL DHFR](./openmm-opencl-dhfr.md)
- [OpenMM OpenCL ApoA1](./openmm-opencl-apoa1.md)
- [OpenMM OpenCL Amber20 Cellulose and STMV](./openmm-opencl-amber20.md)

## LAMMPS Reference Results

LAMMPS coverage uses the five official top-level inputs from an internal
reference checkout. The harness copies each input into
`results/m5max-reference/lammps/<case>/work/` before running, so the reference
checkout stays read-only.

| Case | Status | Acceleration class | Loop time, s | Raw wrapper |
| --- | ---: | --- | ---: | --- |
| `lj` | `ok` | `full_gpu_opencl` | 0.298473 | `results/m5max-reference/lammps/lj.json` |
| `eam` | `ok` | `full_gpu_opencl` | 0.725426 | `results/m5max-reference/lammps/eam.json` |
| `chain` | `diagnostic` | `partial_gpu_opencl` | 0.544019 | `results/m5max-reference/lammps/chain.json` |
| `chute` | `diagnostic` | `cpu_only_diagnostic` | 0.108473 | `results/m5max-reference/lammps/chute.json` |
| `rhodo` | `blocked` | `partial_gpu_opencl` | N/A | `results/m5max-reference/lammps/rhodo.json` |

`chain` and `chute` are not failures of the harness. They are diagnostic because
the official inputs do not map fully to `/gpu` styles in the local
LAMMPS OpenCL build. `rhodo` is a real blocker:

```text
ERROR: PPPM was compiled for double precision floating point but GPU device supports single precision only.
```

See [LAMMPS OpenCL on M5 Max](./lammps-opencl-m5max.md) for the per-case style
mapping.

## Reproducer

Use the [external reference environment](../runtime-boundaries.md#reference-engines).
The OpenMM harness requests single-precision OpenCL explicitly. A Metal
installation will not change the platform selected by this script.
The LAMMPS checks require a separate installation with the GPU package.

```bash
python3 scripts/run_ref.py scripts/benchmark_m5max_reference.py openmm --dry-run --json
python3 scripts/run_ref.py scripts/benchmark_m5max_reference.py lammps --classify-only --json
python3 scripts/run_ref.py scripts/benchmark_m5max_reference.py validate --manifest results/m5max-reference/manifest.json --json
```

Amber20 inputs are external and gitignored. For this run, the official
`Amber20_Benchmark_Suite.tar.gz` was downloaded and extracted under
`results/inputs/Amber20_Benchmark_Suite/`.
