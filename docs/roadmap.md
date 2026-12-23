# Local ML/MM and differentiable atomistics

The next engineering goal is to run a learned interatomic potential on an
active region, classical molecular mechanics (MM) on the surrounding system,
and their coupling in one MLX calculation on a Mac. A user should be able to
inspect each energy term, differentiate a short trajectory and reproduce a
small periodic DFT reference calculation on the same machine.

This is the engineering plan. The [runtime boundaries](./runtime-boundaries.md)
and [validation ledger](./validation-and-performance.md) describe what users
can rely on today.

## 1. Couple a learned energy to a real solvated system

Start with one whole neutral molecule in explicit water. AceFF-2.0 supplies
the molecule's internal energy. Classical MM keeps the water and every
solute-water interaction. The solute's own MM terms must come out first, since
adding an independently trained absolute energy on top of them would count
interactions twice. A model trained as a correction to the MM baseline is the
only kind that can leave those terms in place.

The work runs in this order.

1. **AceFF-2.0 in explicit water.** Mechanical embedding with fixed classical
   solute charges in a fixed periodic box. The
   [explicit-water ML/MM plan](./mlmm-explicit-water.md) sets the energy
   accounting, adapter contract and acceptance gates. The stripping transform
   and the adapter exist and gates 1 to 7 pass. Gate 8, four 20 ps NVE runs,
   [did not pass](./mlmm-explicit-water.md#results-for-gate-8). Both drift
   limits hold, at 0.004 kJ/mol/ps for the isolated solute and 0.014 for the
   hybrid. The check of integration order gave 1.05 against a range of 3.0 to
   4.5. Steps at the 12 Å cutoff and the FP32 energy readout hide the
   time-step error, so the check cannot decide at this precision.
2. **AceFF-2-RESP-1 (landed).** Solute charges that follow the geometry, compared
   with fixed charges from the same weights. The coupling to the water is a
   complete Ewald sum with a direct and a reciprocal part. `current-verified` at
   `07b4c64`, all of its
   [gates R0 to R7](./mlmm-explicit-water.md#results-for-gates-r0-to-r7) pass.
   The rule was to open this step after every gate in step 1 passes. The project
   owner reviewed the gate 8 result on 2026-12-22 and opened it by
   [an explicit waiver](./mlmm-explicit-water.md#aceff-2-resp-1) of the
   integration-order check. The gate 8 verdict stays `passed = false`.
3. **PET-MAD with `Graph v2` (landed).** Periodic materials and a second model
   family. `current-verified` at `cdd021c`, the sizes XS, S and M pass all
   [gates that apply to them](./pet-mad.md#results). The term runs on its own or on
   a fixed set of active atoms. It has no coupling to classical MM yet.

BioEmu-2 beyond Chignolin proceeds in parallel because it shares none of this
code.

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

Choose additional ports by measured force accuracy, supported chemistry,
FP32 stability and complete-step latency. Users download weights themselves
and none ship with this package, so an upstream weight license is recorded as
a fact and does not rank or defer a port.

- **Topology element inference (resolved):** AMBER, CHARMM, and GROMACS
  importers prioritize explicit atomic numbers with mass-aware fallback.
  Re-prepare cached `results/` artifacts created before that fix before
  running MLIP weights against them.
- **First native model.** [AceFF-2.0](#run-aceff-20-locally) scores and relaxes
  isolated molecules in MLX. The two-layer TensorNet2 model uses a 5 Å local
  cutoff, width 128, 16 charge channels per prediction and weighted Coulomb
  interactions. Its absolute molecular energy cannot serve as an additive
  correction to an existing MM energy. The
  [explicit-water plan](./mlmm-explicit-water.md#remove-the-solutes-classical-energy)
  lists the MM terms it replaces.
- **Second native model, [`AceFF-2-RESP-1`](./mlmm-explicit-water.md#aceff-2-resp-1) (landed).**
  It predicts one charge for each atom, fitted to the restrained electrostatic
  potential (RESP). It shares the TensorNet2 tensor operations with AceFF-2.0,
  but five parts of its equations differ. One of them is a built-in
  Ziegler-Biersack-Littmark (ZBL) short-range repulsion. The port added about
  960 lines under `src/`, made of 175 for the model, 302 for the pinned loader and
  481 for the coupling to the water. The earlier estimate of 80 to 150 lines
  counted only narrower messages and one charge channel.
- **Deferred, `AceFF-2-OMOL`.** Not needed for the neutral solute in pure
  water. Add it when a system needs `Na` or `K`. ZBL repulsion alone is no
  reason to wait for it, because AceFF-2-RESP-1 already has that term. `source`
  The upstream model uses a separate `RepulsionZBL` module with weighted
  Coulomb interactions. The loader still rejects that module. Check its units
  against the pinned source before reusing the RESP-1 term, which keeps an
  unconverted energy unit on purpose. The earlier estimate of 20 to 40 lines
  left out the loader checks, so make a new one from the checkpoint.
- **Third native model, [`PET-MAD` v1.6.0](./pet-mad.md) (landed).** A Cartesian
  Transformer without spherical harmonics, in the sizes XS, S and M. It covers the
  elements 1 to 102 and handles molecules, slabs and crystals through `Graph v2`.
  Forces and stress are energy derivatives. The direct force and stress heads of the
  checkpoint are dropped. The page lists the limits. Three of them matter for
  planning. The models have no dispersion correction, the term rejects NPT, and very
  short distances are unreliable.
- **Baselines and unscheduled models:** Keep `AIMNet2-2025` (in
  `OpenMM-ML 1.9`) as an optional like-for-like latency benchmark and
  `OrbMol-v2` (OMol25 and OPoly26, charge and spin conditioning) as a compact
  fallback for 20-150 active atoms. `UMA-1.2.1`, `MACE-POLAR-1` and
  `FeNNix-Bio1` stay unscheduled because their runtimes are larger ports.
- **Conformational sampling demo (landed):**
  [`scripts/demo_bioemu2_chignolin.py`](../scripts/demo_bioemu2_chignolin.py)
  runs BioEmu-2 directly in strict FP32 MLX (`MLX_ENABLE_TF32=0`) via
  `_bioemu2_features.py`, `_bioemu2_model.py`, and `_bioemu2_weights.py`,
  with bundled upstream notices in
  [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](../src/mlx_atomistic/BIOEMU2_NOTICES.txt).
  Scope covers fixed Chignolin (`GYDPETGTWG`), a single sample, and a
  single-row query-only MSA from a local pinned `microsoft/bioemu2`
  checkpoint under `results/models/bioemu2-preview`.
- **BioEmu-2 equilibrium mode (unverified):** The feature builder accepts
  `mode="equilibrium"` and tests check only that it sets `method_feature` to 4.
  No end-to-end equilibrium sample is recorded. The demo exposes structure mode
  only. Before exposing equilibrium mode, confirm `step_scale`, `gamma_0` and
  `noise_scale` against the pinned upstream source, then compare sampler
  outputs numerically with upstream on shared injected noise.

Always benchmark small-molecule MLX runs against CPU rather than assuming
native Metal alone is a differentiator. Recent upstream releases (December 2026)
shape both benchmarking and porting:

- `SMTG-Bham/TurboMACE` `v0.1.1` (December 12, 2026, `arXiv:2612.15932`)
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

### Run AceFF 2.0 locally

`source` [Acellera/AceFF-2.0](https://huggingface.co/Acellera/AceFF-2.0/tree/67ad6a3b06ee9b44cfbac3bc32117dd6276e9122)
provides the checkpoint under Apache 2.0. The trained elements are H, B, C,
N, O, F, Si, P, S, Cl, Br and I. Molecular charges range from −2 to +2 in
integer steps. The force term supports isolated molecules. It has no periodic
embedding, cell virial or NPT support.

From a checkout with the Hugging Face CLI, download and convert once. The
converter checks the source size and SHA-256 before reading any tensors.
Use a new output directory. An existing shared package can be linked at
`results/models/aceff_2_0` with `mlx-fp32/` inside it.

```bash
model=results/models/aceff_2_0
hf download Acellera/AceFF-2.0 aceff_v2.0.ckpt \
  --revision 67ad6a3b06ee9b44cfbac3bc32117dd6276e9122 \
  --local-dir "$model/original"
uv run --locked python scripts/convert_aceff2_weights.py \
  --ckpt "$model/original/aceff_v2.0.ckpt" --output "$model/mlx-fp32"
```

Run the two gas-phase examples at a force tolerance of 0.001 eV/Å. Each JSON file contains atomic numbers,
relaxed coordinates in Å, interaction energies in eV, the largest absolute
force component and the reason each optimization stopped. Only structures
that meet the force tolerance receive a final rank. Labels identify starting
torsions. Relaxations can end in the same basin.

```bash
uv run --locked python scripts/demo_aceff_conformers.py --system alanine \
  --force-tolerance 0.001 --output results/demos/alanine.json
uv run --locked python scripts/demo_aceff_conformers.py --system ejm_31 \
  --force-tolerance 0.001 --output results/demos/ejm_31.json
```

`source` The runtime reads 86 tensors from MLX safetensors. It keeps
coordinate-independent reference energies separate from the FP32 interaction
energy. The demos use `AceFFForceTerm` and `minimize_energy` with L-BFGS,
gas-phase all-pairs Coulomb and reference energies removed. On Metal a
one-time numerical check selects an FP32 matrix product when the default
kernel rounds inputs to TF32. The scripts default to `MLX_ENABLE_TF32=0`
before importing MLX to use the direct FP32 kernel.

`historical-frozen` The [OpenMM-ML 1.9 toluene test](https://github.com/openmm/openmm-ml/blob/1.9/test/TestTorchMDNetPotential.py)
supplies one energy and the first atom's three force components. Its
12 Å reaction field uses a solvent dielectric of 78.3 and omits atom references.
The published conversion is 96.48533212331002 kJ/mol per eV. The adapter's
96.4916 factor and the gas-phase energy are separate comparisons.

```bash
MLX_ENABLE_TF32=0 uv run --locked python -m pytest tests/test_aceff2_verification.py \
  --run-data --run-gpu
for molecule in toluene alanine ejm_31 acetate methylammonium; do
  uv run --locked python scripts/benchmark_aceff2.py --fixture "$molecule" \
    --batch-sizes 1 32 --warmup 3 --repeats 9
done
```

`current-verified` at `e0c8759` on an M5 Max with MLX 0.31.2. Converting the
12,047,031-byte source twice produced the same 3,989,651-byte safetensors
file (SHA-256 `09b0fc5b2d30a79a4c7dcc1699531793e56c5a86f48146848313ddd54fd2a66c`).
The frozen toluene energy was −362.461298 kJ/mol. MLX returned −362.461243
on CPU, −362.461456 on default Metal with the precision check, and −362.461395
on Metal with TF32 disabled. The largest relative error in the first atom's
three force components fell from 1.04% on unguarded Metal to 0.000142% with
the check. These are comparisons on the same coordinates.

Across the five systems below, in both Coulomb modes, the largest absolute
difference from the NumPy FP64 implementation was 3.73 × 10⁻⁶ eV for energy,
8.65 × 10⁻⁵ eV/Å for a force component and 4.09 × 10⁻⁶ e for a charge
channel. The force check uses central differences with a 10⁻⁶ Å displacement.
These are implementation checks. They do not establish accuracy against
experiment or a quantum reference.

All nine starts met the 0.01 eV/Å force-component tolerance in 66–259
iterations. Five were unfinished at 120 iterations. At the stated tolerance,
the lowest energies came from `ppii` for alanine dipeptide and `twist_180`
for `ejm_31`. These rankings are sensitive to the stopping criterion.

`current-verified` at `0d0d98a`. At 0.001 eV/Å, L-BFGS reported success
before any of the nine starts met the force target. The demo now uses
[FIRE](https://doi.org/10.1103/PhysRevLett.97.170201) in that case, within
the same 500-step budget. All nine reached the tighter target with 27–75
additional iterations. The four `ejm_31` energies then spanned just
0.000123 eV and the order changed. Treat these structures as near ties.
The shared `minimize_energy` API retains its original stopping behavior.

The table gives both slot medians in **ms per batch** for energy and forces
together, including synchronization. Each batch size ran CPU, Metal, Metal,
CPU in one process per molecule, with three warm-ups and nine timed calls per
slot. The last column is the larger MLX peak across the two batch-32 Metal
slots, in decimal MB. The Mac was on AC power in Low Power Mode. Thermal
pressure was unavailable. The two Metal slots differed substantially for
some batches, even without concurrent benchmark work.

| Molecule | Atoms | CPU ×1 | Metal ×1 | CPU ×32 | Metal ×32 | Peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Acetate (−1) | 7 | 6.61 / 6.58 | 5.59 / 5.58 | 42.31 / 42.14 | 8.76 / 8.80 | 326 |
| Methylammonium (+1) | 8 | 6.89 / 6.79 | 5.81 / 5.88 | 50.21 / 50.64 | 9.18 / 9.31 | 392 |
| Toluene | 15 | 8.35 / 8.42 | 6.37 / 5.28 | 125.15 / 126.90 | 15.83 / 26.14 | 990 |
| Alanine dipeptide | 22 | 11.52 / 11.75 | 5.87 / 5.69 | 240.01 / 235.79 | 23.50 / 51.60 | 1,619 |
| `ejm_31` | 32 | 17.16 / 17.24 | 6.33 / 6.33 | 440.90 / 440.25 | 80.26 / 99.37 | 2,214 |

These measurements cover isolated molecules. Gate R6 recorded
[7.4 to 8.4 ms per hybrid MD step](./mlmm-explicit-water.md#short-dynamics-in-gate-r6)
with the AceFF-2-RESP-1 weights in Low Power Mode. That is a validation run and not
a benchmark. There is still no benchmark at normal power.

### `Graph v2` and embedding notes

AceFF-2.0 and AceFF-2-RESP-1 build their own graph for one isolated molecule.
The Coulomb coupling of RESP-1 charges to a periodic environment has landed.
`Graph v2` landed with PET in `mlx_atomistic.mlip_graph`. It provides:

- multi-image crystal graphs alongside a non-periodic mode
- the split `E_total = E_ref + E_interaction(R)`, which avoids an FP32
  loss of `0.094-0.754 kJ/mol` at `1e4-1e5 eV`
- padding in fixed steps that separates capacity growth from the rejection of
  structures above the degree limit
- cell and strain derivatives at fixed fractional coordinates

These parts remain open:

- a coupling of PET to classical MM, with separate MM, ML and embedding neighbor
  managers
- link atoms and polarization by the environment
- several structures in one batch
- a graph build on the GPU, because the present build runs on the host
- charges that depend on positions in a periodic model, including
  `-(dq/dR)^T (dE/dq)`, as `AceFFRespSoluteForceTerm` already does for one solute

`EMLE` also carries a periodic re-imaging gap on whole-protein DHFR and
`3A x 3A` cubic scaling.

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
uv run --locked --no-default-groups --extra prep --group test python -m pytest \
  tests/test_mlip.py tests/test_mlip_dhfr.py --run-data --run-gpu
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
Keep `DF64` and `Ozaki-II` experiments deferred until a measured error warrants them.

## 3. Establish a small-cell DFT reference

Keep existing periodic DFT code and gates intact. When DFT work resumes, the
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
  sampling remains a separate validation milestone.
- Evaluate an optional OpenFF Interchange import with term-by-term parity
  on a pinned system. Audit the preparation dependencies against those
  actual imports. Keep each native parser's existing acceptance boundary.
- Connect the streaming DCD reporter to prepared runs. Evaluate H5MD or
  Zarr for chunked trajectories with cell, units, step and restart metadata.
  Add optional spglib or pymatgen adapters where symmetry or material
  datasets require them.
