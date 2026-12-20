# Local ML/MM and differentiable atomistics

The next engineering goal is to run a learned interatomic potential on an
active region, classical molecular mechanics (MM) on the surrounding system,
and their coupling in one MLX calculation on a Mac. A user should be able to
inspect each energy term, differentiate a short trajectory and reproduce a
small periodic DFT reference calculation on the same machine.

This is the engineering plan. The [runtime boundaries](./runtime-boundaries.md)
and [validation ledger](./validation-and-performance.md) describe what users
can rely on today. The [GTH transferability failure](./dft-gth-transferability.md)
remains part of that record.

## 1. Couple a learned energy to a real solvated system

Start with an additive energy correction on a named atom selection. The
reference MM energy still covers the whole system. The learned contribution
must be trained as a correction to that baseline. Adding an independently
trained absolute energy would count interactions twice.

| Milestone | Evidence needed before moving on |
| --- | --- |
| Periodic neighbor graph | Reconstruct directed edge vectors from integer image shifts. Check skin crossings, atom reordering, active-region indices and zero gradients on excluded atoms against independent geometry. |
| Native energy and forces | Compare energy, forces and a parameter gradient with a reference model on identical structures. Check finite differences, total force, translations, rotations and permutations. Exercise an actual MD step with an MM term. |
| Hybrid energy accounting | Specify which MM interactions are removed. Differentiate link-atom placement back to both boundary atoms. Validate mechanical embedding first, then PME electrostatic embedding with charge, exclusions and reciprocal corrections accounted for once. |
| Pressure and long trajectories | Verify the full virial against cell derivatives, including embedding and constraints. Reject NPT for any term without that support. Compare single-rate integration with BAOAB-RESPA using energy drift and sampled distributions before choosing a force-update ratio. |

Use an optional inbound ASE calculator outside the core runtime when running
external parity checks. The existing ASE adapter exposes MLX calculations to
ASE. It does not load an ASE model into the native simulation graph. Keep
PyTorch and JAX out of the core installation, verification suite and benchmark
runners.

Select the first port by measured force accuracy, supported chemistry,
weight licensing and complete-step latency. As of December 2026, the plan runs
in this order:

- **Prerequisite (resolved in source):** Topology element-symbol inference in
  the AMBER, CHARMM and GROMACS importers now prioritizes explicit atomic
  numbers and falls back to mass-aware disambiguation (fixing collisions such
  as protein `CA` labeled `Ca`, lipid `CL` labeled `Cl`, and ion names `CHL`
  and `SOD`). Re-prepare any cached `results/` artifacts created before this
  fix before running MLIP weights against them.
- **First MLIP milestone (1-2 weeks): `AceFF-2.0`.** Build a native MLX port of
  `AceFF-2.0` (`TensorNet2`, Apache 2.0, 2 layers, width 128, 5 Å cutoff,
  `q_dim=16`, weighted Coulomb plus atom reference energies, registered in
  `OpenMM-ML 1.9`) as a non-periodic local ligand conformer scorer and geometry
  relaxer reusing `minimize_energy(..., cell=None, method="l-bfgs")` and
  `AceFFForceTerm` (without weakening periodic `MLIPForceTerm` or advertising
  NPT). Set `MLX_ENABLE_TF32=0` before importing MLX when running strict IEEE
  FP32 parity or benchmarks on Apple M5 NAX GPUs. Keep gas-phase direct Coulomb distinct from the upstream
  `OpenMM-ML 1.9` toluene test's `coulomb_cutoff=12.0 Å, epsilon_solvent=78.3`
  reaction-field setting. Match the upstream `Acellera/tensornet@v2.0.0`
  (`model.py:558-575`) readout order (`std -> prior -> reduce -> +mean` once
  per molecule) and keep exact `openmm.unit` conversion
  (`96.48533212331002 kJ/mol/eV` in `test/data/aceff_energies.py`) distinct
  from the live `OpenMM-ML` adapter default (`96.4916`). Verify full-atom
  forces, relative conformer energies, finite differences including `dq/dR`,
  rotation and permutation checks, one parameter-gradient check, and serialized
  ABBA M5 Max `batch=1` and `batch=32` MLX CPU-vs-Metal latency and peak
  memory on toluene (15 atoms), fresh non-periodic `alanine-dipeptide-implicit`
  (22 atoms, distinct from `OpenMM-ML`'s periodic
  `alanine-dipeptide-explicit.pdb`), upstream `ejm_31` (32 atoms), acetate
  (`Q=-1`) and methylammonium (`Q=+1`).
- **Next target after `AceFF-2.0` numbers land: `OrbMol-v2`.** Scope Orbital
  Materials' May 2026 `OrbMol-v2` (Apache 2.0, OMol25 and OPoly26, 256-dim
  latent, 1024-dim MLP, 5 message-passing layers, `ChargeSpinConditioner`,
  `LatentChargeHead` and `CoulombModule`, not yet registered in `OpenMM-ML 1.9`)
  to 20-150 active atoms before profiling above 500 atoms.
- **Secondary and deferred models:** Keep `AIMNet2-2025` (MIT, safetensors, in
  `OpenMM-ML 1.9`) as an optional apples-to-apples latency benchmark. Defer
  `PET-MAD v1.0.2` (BSD-3-Clause, conservative forces) for periodic materials
  and avoid the `v1.1.0` dev non-conservative default. Defer `AceFF-2-OMOL`
  (`CC BY-ND 4.0`, where Section 2(a)(4) separates technical conversion from
  derivative redistribution), `UMA-1.2.1` (`FAIR Chemistry License v1`, higher
  runtime complexity), `MACE-POLAR-1` (`ASL`) and `FeNNix-Bio1` (`ASL`) on
  license or runtime complexity grounds.

Always benchmark small-molecule MLX runs against CPU rather than assuming
native Metal alone is a differentiator. Recent upstream releases (December 2026)
shape both benchmarking and porting:

- `SMTG-Bham/TurboMACE` `v0.1.1` (December 12, 2026, `arXiv:2612.18790`)
  already ships an Apple Metal FP32 backend.
- `materialyzeai/matgl` `v4.2.0` (November 30, 2026) reports directional M5 Pro
  timings on 64-atom TensorNet where JAX CPU (6.6 ms) beats Metal (12.6 ms). Do
  not extrapolate those numbers directly, but treat them as evidence that
  small-molecule workloads need head-to-head CPU baselines.
- `Acellera/tensornet` `v2.0.0` (December 18, 2026) documents old-layout weight
  remapping.
- Upstream `openmm/openmm` merged a native `platforms/metal` (`#5488`,
  October 14, 2026) and DF64 mixed precision (`#5519`, October 22, 2026) on
  `master` (not yet in release `8.6.1`), distinct from the older
  `philipturner/openmm-metal` plugin (last pushed August 2024).

A weight loader alone does not establish model fidelity. Verify model metadata,
unit conventions, tensor layouts and source-to-MLX numerics for every port.

### Deferred `Graph v2` and embedding notes

Defer full `Graph v2`, link atoms, embedding and `EMLE` until `AceFF-2.0`
returns concrete M5 Max numbers. `EMLE` also carries a periodic re-imaging gap
on whole-protein DHFR and `3A x 3A` cubic scaling. When `Graph v2` opens, its
contract covers:

- separate MM, ML and embedding neighbor managers
- multi-image crystal graphs alongside a non-periodic mode
- batch tensor semantics
- `E_total = E_ref + E_interaction(R)` decomposition to avoid FP32
  `0.094-0.754 kJ/mol` ULP loss at `1e4-1e5 eV`
- explicit charge semantics, including `-(dq/dR)^T (dE/dq)` when charges
  depend on positions
- bucketed NaN-safe padding that distinguishes capacity growth from
  degree-limit rejection
- fixed-fractional-coordinate cell and strain differentiation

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

Each active pair produces two directed edges, hence the one-half factor
for this symmetric pair energy. The edge indices refer to local nodes in
the requested order. The integer destination shift is in lattice units.
Use `edge_mask` before summing messages, since the Verlet list can contain
pairs outside the model cutoff. The edge mask and images update with
positions. The active pair mapping is reused for the lifetime of the
immutable pair array.

For MD, supply a matching periodic `NeighborListManager` with a physical
cutoff at least as large as the model cutoff. Use fixed-cell NVE or NVT
and disable pressure diagnostics. Only the nearest image of each pair is
present. This term supplies no virial, link atoms or solvent embedding.
Neighbor construction can synchronize with the host. An end-to-end
zero-copy or speed claim requires separate profiling.

### 5DFR graph check

`current-verified` at `e4bacfb` on CPU and M5 Max Metal. A 5 Å model cutoff
and 1 Å skin gave 1,034,062 candidate pairs on the 23,558-atom prepared
system. Selecting the 2,489 non-water atoms in reverse order produced
104,030 directed edges inside the cutoff. After a rigid translation,
wrapping and small independent displacements, 103,972 edges remained
inside, including 21,470 periodic crossings. Both edge sets matched a
separate periodic SciPy tree search exactly.

For this test, weight the cubic envelope above by the product of the
endpoint atomic numbers divided by 100 and sum in blocks of 128.
Against the independent float64 analytic derivative, the largest force
component error across the two frames was `4.04e-7` on CPU and `3.45e-7`
on Metal in runtime force units. Inactive forces were exactly zero.
This checks the graph and differentiation with a known energy. It gives
no accuracy or performance result for learned weights.

```bash
uv run --locked --extra prep python -m pytest tests/test_mlip.py tests/test_mlip_dhfr.py \
  --run-data --run-gpu
```

### How to measure the benefit

`current-verified` at `a219226`. The classical fixed-cell JAC 4-cell
workload with 94,232 atoms took 1.8169 ms per step on M5 Max in normal
power mode. The [measurement](./benchmarks/md-performance-decisions-m5max.md)
does not predict a hybrid step time.

Measure MLX CPU and MLX Metal head-to-head on matched non-periodic frames
before evaluating hybrid MM-plus-model steps. Keep the cutoff, neighbor
rebuilds, time step and diagnostics fixed. Record cold first call, graph build,
warm-up, median and tail latency, peak physical memory (`mx.get_peak_memory`
and `ru_maxrss`), host transfers, synchronization, device, power mode, thermal
pressure and model precision. Verify graph residency before claiming zero-copy
execution. Label any optional external OpenMM CPU, OpenCL or Metal baseline
separately, and note whether a Metal baseline comes from upstream
`openmm/openmm` `master` (`#5488`) or a released build.

## 2. Make derivatives and numerical precision observable

Keep a pure MLX energy path as the derivative reference. Check forces with
coordinate perturbations, virials with homogeneous strain and parameter
gradients with a short fixed-seed trajectory. Track the validity of the
neighbor list over the entire perturbation. Keep discrete choices such as
image indices outside the gradient. Add custom vector-Jacobian products for
individual kernels only after matching that reference.

| Operation | Precision experiment | Decision criterion |
| --- | --- | --- |
| Model message passing | Compare FP16 and BF16 with FP32 on supported hardware | Force tails and derivative errors at a measured latency and memory cost |
| Geometry and integration | Compare FP32 with dual-single position and velocity updates | Long-run drift, constraint errors and restart reproducibility |
| Compact DFT and reductions | Compare device sums with selective CPU FP64 over shared memory | Residuals, force balance, stress and wall time including synchronization |

Do not infer storage traffic, accelerator use, power or throughput from
unified memory capacity. The [MgO frozen-operator study](./dft-gth-transferability.md#precision-at-higher-cutoffs)
shows why an accurate final scalar sum alone can leave inaccurate orbital
actions. Test higher-precision kernels where the measured error originates.
Defer `DF64` and `Ozaki-II` (`Metal-Ozaki-FP64`) work until `AceFF-2.0` returns
concrete M5 Max numbers.

## 3. Establish a small-cell DFT reference

Keep existing periodic DFT code and gates intact, and pause expansion until
`AceFF-2.0` returns concrete M5 Max numbers. When DFT work resumes, the
bounded return point is the **same scalar norm-conserving ONCVPSP (UPF) file**
in MLX and Quantum ESPRESSO. Begin with primitive diamond Si, a nonzero atomic
displacement and a cell strain. Lock input hashes, PBE conventions, k points,
occupations, cutoff and grid convergence, pressure sign, reference build and
tolerances before collecting results. Compare relative energies, forces and the
full stress tensor.

The Si ONCV execution fixture exercises a real file without nonlinear core
correction (NLCC). Before admitting PseudoDojo inputs that require NLCC,
implement core density in the exchange-correlation energy and potential,
its force and strain derivatives, then verify against a matched source.
PseudoDojo PBE Standard v0.5 keeps `Mg` as q10 at 42 Ha and requires NLCC for
`Si` and `O`, so switching pseudopotentials alone does not eliminate
high-cutoff or NLCC work. Do not label an arbitrary ONCV file as a PseudoDojo
release. See the [DFT roadmap](./dft-roadmap.md) for the separate GTH exit
criteria.

Prioritize Kerker preconditioning for charge mixing, superposition of
atomic densities for initialization and an analytic PBE potential checked
against the current autodiff derivative. Compare iterations and full SCF
wall time at identical residual gates. Cold and Methfessel-Paxton smearing
need separate occupation, energy and stress checks. r²SCAN and D3/D4
dispersion follow with independent force and stress references. Only
validated configurations should supply active-learning labels.

## 4. Extend the classical and data paths where they enable these runs

- Validate triclinic PME and a full 3 × 3 virial before measuring solvent
  savings on equivalent cells. Retain the current orthorhombic NPT boundary.
- Require deterministic accumulation and direct replay checks before
  expanding `mlx_interaction32`. Extend the [5DFR sampling study](./production-md.md#extended-5dfr-sampling)
  with a stochastic cell-rescaling barostat and multi-seed, multi-nanosecond equilibrium tests over small
  isolated arithmetic speedups. Include block uncertainties and effective
  sample sizes for density, volume and pressure. Multi-nanosecond equilibrium
  sampling is deferred until `AceFF-2.0` returns concrete M5 Max numbers.
- Evaluate an optional OpenFF Interchange import with term-by-term parity
  on a pinned system. Audit the preparation dependencies against those
  actual imports. Keep each native parser's existing acceptance boundary.
- Connect the streaming DCD reporter to prepared runs. Evaluate H5MD or
  Zarr for chunked trajectories with cell, units, step and restart metadata.
  Add optional spglib or pymatgen adapters where symmetry or material
  datasets require them.
