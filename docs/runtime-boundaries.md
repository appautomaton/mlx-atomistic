# Runtime Boundaries

`mlx_atomistic` is the primary trajectory generator and product runtime for this
repo. The project can use external engines for reference runs and validation,
but project-owned trajectories should come from the MLX implementation unless a
future spec explicitly changes that boundary.

## Core Runtime

- `src/mlx_atomistic/` contains the MLX/Metal simulation library: force terms,
  neighbor-list/runtime paths, integrators, reports, and benchmarks.
- Core package dependencies stay lean: MLX, NumPy, and SciPy are the runtime
  surface in `project.dependencies`.
- `src/mlx_atomistic/prep/` prepares and validates inputs for MLX-ready artifacts.
  `src/mlx_atomistic/prep/builder/` provides a pure-Python zero-OpenMM builder
  (structure cleaning, pH protonation, OpenMM-format XML force-field matching,
  CHARMM RTF/STR/PRM-to-XML conversion, periodic TIP3P solvation and ionization,
  and small-molecule import) backed by bundled AMBER `ff14SB` and TIP3P XML data
  under `src/mlx_atomistic/prep/ff_data/` (attributions in
  [`src/mlx_atomistic/prep/ff_data/FF_DATA_NOTICES.txt`](../src/mlx_atomistic/prep/ff_data/FF_DATA_NOTICES.txt)).
  OpenMM and LAMMPS never sit on the runtime or preparation path.

## Calculation state and outputs

Pass arrays or validated result objects directly between stages in one
process. Keep ownership local to the calculation. Worktrees share installed
dependencies, but a shared Python environment gives separate processes no
access to each other's arrays.

| Operation | What the next stage may assume |
| --- | --- |
| Reuse immutable data | Check every input that defines the reused quantity. At fixed QM geometry and basis, external point charges change the one-electron potential and nuclear energy. The electron repulsion factors remain reusable. |
| Warm start | A density or orbital guess starts a new solve. Recheck convergence and state identity. |
| Continue a paused calculation | Restore a compatible accepted state, including the iteration cursor and required solver history. Reject stale or incomplete state. |
| Export or recover | Write only requested outputs, recovery checkpoints or scientific evidence. Exporting a snapshot must leave the running calculation unchanged. |

Use the smallest handoff that preserves the required state.

| Next action | Entry point | Check before proceeding |
| --- | --- | --- |
| Inspect and advance MD | [`sim.inspect()` and `sim.run(steps)`](production-md.md#interactive-in-memory-simulation-runtime) | Keep the same live session. Check the current step and time. |
| Analyze samples in a child process | [`sim.attach_sink(ring)`](md-shared-memory.md) | Pass the reader its anonymous pipes at launch. Finish all array use before acknowledging the sample. Only the simulation owner advances the integrator. |
| Resume periodic PBE | `run_periodic_scf(..., continue_from=result.continuation)` | Require a paused result and the same process and calculation inputs. If the solve converged, stop. A fresh density or orbital guess starts a new solve. |
| Change a molecular embedding field | `vacuum.with_point_charges(system, basis, field)` | Keep the quantum geometry, electron count and bases fixed. Solve the electronic state for each field. |

When adding a consumer, check that observing or exporting leaves the next
scientific result unchanged. Compare continuations with uninterrupted runs
and reused calculations with independent builds. Check copies, retained
bytes and calls to expensive kernels as well as numerical agreement.

Account for simultaneously live arrays, scratch space and retained samples.
Count shared storage once. Keep observation frequency independent of disk
publication. A memory limit must never trigger an implicit spill to files,
including files on a RAM disk. In-memory state ends with its process unless
the caller explicitly arranges durable recovery or shared storage.

## Scope of the native tools

- Supply classical parameters for novel ligands through templates, custom
  XML, converted force fields or a supported adapter. General parameter
  fitting and empirical pKa prediction are outside the core. Use explicit
  protonation overrides for scientific hypotheses.
- Reconstruct missing side-chain atoms from templates. Use an external
  structure model for missing loops and an existing topology for a
  prebuilt membrane. The builder does not pack asymmetric bilayers.
- Use the core trajectory analysis functions and `trajectory_adapters.py`
  for interchange. Full graphical visualization stays outside the runtime.

## Platform Boundary

`mlx_atomistic.runtime.get_platform_boundary_report()` describes the local
mini-platform boundary without importing reference engines. The report names the
product runtime, active MLX runtime information, reference-engine policy, and
local concept groups for runtime/backend, system/artifact, protocol, readiness,
validation, DFT/QM scope, and ML runtime scope.

## ML Runtime and Weight-Loading Boundary

ML interatomic potentials and conformational sampling run directly in MLX with
no PyTorch or JAX in `project.dependencies`, the core runtime, or the test
suite.

- `mlx_atomistic.mlip_weights` loads checksummed `model.safetensors` and
  `config.json` packages at runtime without importing `torch`, `pickle`, or
  `zipfile`. Its offline converter reads the pinned `Acellera/AceFF-2.0` and
  `Acellera/AceFF-2-RESP-1` checkpoints through size checks, SHA-256
  verification, hardened ZIP checks, and an opcode-restricted unpickler.
- `mlx_atomistic.pet_weights` does the same for the pinned `lab-cosmo/upet`
  checkpoints of [PET-MAD XS, S and M](./pet-mad.md). It shares the ZIP and pickle
  checks with the AceFF converter. Each checkpoint has one registry entry, and no option
  skips a check. The upstream PyTorch code is never imported or run, also not in tests.
- `mlx_atomistic._bioemu2_weights` reads pinned `microsoft/bioemu2`
  `config.yaml` and `checkpoint.ckpt` archives directly into MLX arrays using
  the same Torch-free, restricted-unpickling model and writes no converted
  weight files to disk.
- No model weights are bundled in the package. Local checkpoints and generated
  safetensors stay under gitignored `results/models/`.
- Upstream MIT and BSD attributions for the BioEmu-2 MLX adaptation live in
  [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](../src/mlx_atomistic/BIOEMU2_NOTICES.txt).

## Reference Engines

- OpenMM is a reference and preview engine. Provision it once in a persistent
  external reference environment outside the repository (for example prebuilt
  native `osx-arm64` builds exposing `Reference`, `CPU`, `Metal`, and `OpenCL`
  platforms) and invoke it through `scripts/run_ref.py` via
  `MLX_ATOMISTIC_REF_PYTHON` or gitignored `.env`. We do not build OpenMM
  locally or install it into the project `.venv`.
- PySCF is an optional CPU quantum-chemistry reference engine provisioned in the
  same persistent external environment when needed, using prebuilt native
  binaries without local compilation.
- LAMMPS is a reference engine for GPU/OpenCL semantics and neighbor-list
  behavior. It is not installed or compiled by `uv sync` or `pyproject.toml`.
- GROMACS is a reference for biomolecular MD staging, PME/nonbonded performance
  shape, preprocessing boundaries, and trajectory-analysis conventions.
- CP2K and Quantum ESPRESSO are references for DFT/QM suite boundaries and force
  environment discipline, not product runtime engines for this package.
- External reference engines stay completely outside `project.dependencies` and
  `dependency-groups` in `pyproject.toml`.

## Vendor Checkouts

`vendors/` contains local reference source trees only. These trees are not
Python package inputs, are not imported by `mlx_atomistic`, and are not built by
`uv sync`. Use them for architecture study, algorithm references, and validation
planning. Validation contracts and `--run-data` tests do not read from
`vendors/` and stay unaffected when those source trees are upgraded or removed.

## Pinned Reference Inputs

Benchmark fixtures, pseudopotentials, and validation inputs live outside
`vendors/` under gitignored `results/reference-inputs/<project>/<tag>/<file>`.
Packaged metadata in
`src/mlx_atomistic/benchmarks/data/reference_inputs_manifest.json` pins each
asset's byte size, SHA-256 digest, and upstream commit.
`mlx_atomistic.benchmarks._reference_inputs` resolves those files read-only
without network calls and supports overriding the store root through
`MLX_ATOMISTIC_REFERENCE_INPUTS_DIR`. It never falls back to `vendors/`.
Historical v1 and v2 DHFR NPT stage reports created before contract decoupling
keep their original contract fingerprints and remain verifiable with
`--contract <historical-contract.json>`.

Materialize or verify the pinned files with the stdlib CLI:

```bash
uv run --no-project python scripts/materialize_reference_inputs.py --from-vendors
uv run --no-project python scripts/materialize_reference_inputs.py --fetch
uv run --no-project python scripts/materialize_reference_inputs.py --verify-only
```

## Notebook And Artifact Labels

Notebook data and generated reports should make the engine explicit:

- `mlx_atomistic`: product runtime output.
- `openmm-reference`: OpenMM preview or validation output.
- `lammps-reference`: LAMMPS reference or validation output.
- `gromacs-reference`: GROMACS reference or validation output.
- `cp2k-reference` / `qe-reference`: electronic-structure reference outputs.

Generated trajectories and heavyweight science artifacts should stay local and
ignored unless a later spec explicitly approves committing a small fixture.

## Platform Evidence

Runtime proof paths now carry compact platform metadata:

- prepared MLX trajectories and checkpoints record `platform_boundary` and
  `platform_readiness`;
- OpenMM parity reports record `platform_evidence` and label OpenMM as
  reference-only validation;
- charged-PME reports build the OpenMM workload independently from AMBER
  inputs, require a strict manifest match before energy/force metrics, and keep
  the reusable MLX PME plan on the product side;
- the GPCRmd 729 closure records source hashes, independent OpenMM parity,
  bounded MLX fixed-cell NVT and restart evidence, and a fresh blocker matrix
  without turning OpenMM or `vendors/` into runtime dependencies;
- MD performance payloads record `platform_evidence` for finite-output proof
  cases;
- DFT/QM scope is reported by `get_dft_qm_scope_report()` and
  `dft_qm_scope_readiness_report()`.

The generic short-range neighbor axis, the charged JAC fixed-cell PME axis, and
the selected neutral GPCRmd membrane fixture now have distinct at-scale MLX
evidence. The charged JAC result is documented in
[`scalable-charged-pme-runtime-m5max.md`](./benchmarks/scalable-charged-pme-runtime-m5max.md),
and the source-backed GPCRmd parity, bounded NVT, output, and restart result is
documented in
[`gpcrmd-729-pme-runtime-m5max.md`](./benchmarks/gpcrmd-729-pme-runtime-m5max.md).
Both keep OpenMM outside the product runtime. Neither establishes production
NPT, cell-changing dynamics, analytic PME virial, triclinic PME,
production-length stability, or broad production-MD certification.
