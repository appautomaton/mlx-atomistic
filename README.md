<p align="center">
  <a href="https://appautomaton.com/mlx-atomistic/">
    <img src="https://appautomaton.com/mlx-atomistic/og.png" alt="mlx-atomistic: Apple Silicon-native molecular dynamics, DFT, ML interatomic potentials, and conformational sampling on MLX and Metal" width="760">
  </a>
</p>

<h1 align="center">mlx-atomistic</h1>

<p align="center">
  Apple Silicon-native alpha <b>molecular dynamics</b>, <b>DFT</b>,
  <b>ML interatomic potentials</b>, and <b>conformational sampling</b> runtime,
  built directly on <a href="https://github.com/ml-explore/mlx">MLX</a> and Metal.<br>
  It runs on the GPU in your Mac, with no CUDA, server, or cloud.
</p>

<p align="center">
  <a href="https://appautomaton.com/mlx-atomistic/"><img alt="Documentation" src="https://img.shields.io/badge/docs-appautomaton.com-0c8c7e?style=flat-square&logo=readthedocs&logoColor=white"></a>
  <a href="https://pypi.org/project/mlx-atomistic/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mlx-atomistic?style=flat-square&logo=pypi&logoColor=white"></a>
  <a href="https://github.com/appautomaton/mlx-atomistic/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/appautomaton/mlx-atomistic/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-1d1d1f?style=flat-square">
  <a href="https://appautomaton.com"><img alt="Part of App Automaton" src="https://img.shields.io/badge/part%20of-App%20Automaton-0c8c7e?style=flat-square"></a>
</p>

<p align="center">
  <b><a href="https://appautomaton.com/mlx-atomistic/">Documentation</a></b> ·
  <a href="https://appautomaton.com/mlx-atomistic/overview/">Overview</a> ·
  <a href="https://appautomaton.com/mlx-atomistic/mm/molecular-mechanics/">Molecular mechanics</a> ·
  <a href="https://appautomaton.com/mlx-atomistic/dft/dft-production-core/">DFT</a> ·
  <a href="https://appautomaton.com/mlx-atomistic/api/">API reference</a> ·
  <a href="https://appautomaton.com/mlx-atomistic/benchmarks/">Benchmarks</a>
</p>

---

## What is mlx-atomistic?

**mlx-atomistic is an experimental Apple Silicon-native runtime for molecular dynamics (MD),
density functional theory (DFT), Torch-free ML interatomic potentials, and conformational
sampling**, built directly on Apple's [MLX](https://github.com/ml-explore/mlx)
array framework and Metal kernels. See the [user guides](docs/overview.md)
for supported workflows and the [validation results](docs/validation-and-performance.md)
for accuracy and performance on tested systems.

`mlx_atomistic` owns trajectory generation and electronic-structure calculations in this
repository. OpenMM, LAMMPS, Quantum ESPRESSO, CP2K, GROMACS, and the source trees under `vendors/`
stay strictly on reference and validation lanes. None of them sits on the MLX runtime path.

## Features

- **Apple Silicon native:** MLX arrays and custom Metal kernels execute on your local Mac GPU.
- **Small-molecule conformers** use [AceFF-2.0 on MLX](docs/validation-and-performance.md#run-aceff-20-locally)
  to score and relax isolated molecules with a pretrained TensorNet2 model.
  Offline conversion in `mlip_weights` verifies the separate 12 MB checkpoint
  without PyTorch. Evaluation loads the resulting 4 MB safetensors file and
  differentiates the energy in MLX.
- **Molecules, surfaces and crystals** use [PET-MAD XS, S and M](docs/pet-mad.md), a
  pretrained potential for the elements 1 to 102. It gives energies, forces and stress in
  MLX without PyTorch, for ASE and for fixed-cell MD. The weights are a separate download.
- **Differentiable active regions** use [`MLIPForceTerm`](docs/validation-and-performance.md#try-a-differentiable-active-region)
  to add a caller-supplied MLX energy to fixed-cell MD. The periodic graph carries
  integer image shifts, directed edges and a physical cutoff mask. The term
  differentiates the energy with respect to coordinates. No weights are bundled.
- **Conformational sampling demo:** [`scripts/demo_bioemu2_chignolin.py`](scripts/demo_bioemu2_chignolin.py)
  runs a Torch-free BioEmu-2 Chignolin (`GYDPETGTWG`) single-sample demo and
  Gate A smoke checks in strict FP32 MLX. A restricted loader in
  `_bioemu2_weights` reads the pinned local `microsoft/bioemu2` checkpoint with
  no PyTorch dependency and no weights bundled in this package.
- **Periodic plane-wave DFT:** `PeriodicDFTSystem` and `run_periodic_scf` run PBE-PW92
  Kohn-Sham SCF with GTH and scalar norm-conserving UPF pseudopotentials, Monkhorst-Pack
  meshes, block-Davidson/Rayleigh-Ritz eigensolves, collinear spin, Fermi-Dirac smearing,
  analytic forces and stress, variable-cell relaxation, frozen-density bands and DOS with
  band unfolding, and finite-displacement phonons. The separate `DFTSystem`/`run_scf`
  surface stays available for small Gamma-point teaching and dense-reference checks.
- **Molecular mechanics and Metal PME:** Lennard-Jones, Coulomb, harmonic bonds and angles,
  periodic and Ryckaert-Bellemans torsions, CHARMM Urey-Bradley, NBFIX, and CMAP, virtual
  sites, differentiable triclinic `Cell` minimum-image geometry, 32-atom Metal nonbonded
  kernels (`mlx_interaction32`), order-5 PME, NVE, Langevin NVT, and orthorhombic Monte
  Carlo NPT (`MonteCarloBarostat`, `simulate_npt`).
- **Ecosystem bridges and BOMD:** `mlx_atomistic.ase` provides an optional ASE
  `MLXCalculator` (for classical force terms and periodic DFT) plus Phonopy supercell force
  evaluation. `mlx_atomistic.bomd` exposes `PeriodicDFTForceTerm` with step-to-step density
  extrapolation so native MD integrators run Born-Oppenheimer MD directly.
- **Prepared-system imports and streaming trajectories:** Native subsets for AMBER
  `prmtop`/`inpcrd`, CHARMM PSF/parameter, and GROMACS `.top`/`.gro` files carry explicit
  physical-unit metadata, alongside native NPZ trajectories and streaming `.dcd` output.
- **Self-documenting:** Google-style docstrings generate the
  [API reference](https://appautomaton.com/mlx-atomistic/api/) and
  [`llms.txt`](https://appautomaton.com/mlx-atomistic/llms.txt).

## Committed M5 Max Benchmarks

Latest committed normal-power Apple M5 Max baselines (`current-verified` at their recorded
commits, raw artifacts under gitignored `results/`):

- **MD (750-step 4 fs fixed-cell PME NVT, `a219226`):** `0.5694 ms/step` median on 5DFR
  (23,558 atoms), `1.8169 ms/step` median on charged JAC 4-cell (94,232 atoms), and
  `1.9479 ms/step` median on CHARMM NBFIX/CMAP GPCRmd 729 (92,001 atoms). In the
  manifest-matched JAC comparison against single-precision OpenMM/OpenCL (`1.2221 ms/step`),
  MLX measured `1.8150 ms/step` for a `1.485x` wall ratio. See the
  [MD performance decision ledger](docs/benchmarks/md-performance-decisions-m5max.md).
- **Periodic DFT (8-atom diamond Si, PBE/GTH-q4, 25 Ha, 56x56x56 FFT, 6x6x6 k-mesh):**
  complete 14-cycle SCF dropped from `152.291 s` (historical baseline) to `44.914 s`
  (paired diagnostic). Validated material rows include Si, C, MgO, metallic fcc Al
  (`a0 = 4.039885 A`, `0.024%` error), collinear magnetic bcc Fe (`2.33818 uB/atom` full
  mesh), Si Gamma phonons, and 2H-Si variable-cell relaxation (`22.707 s`). See the
  [DFT material-validation ledger](docs/benchmarks/dft-material-validation.md) and
  [DFT performance ledger](docs/benchmarks/dft-performance-decisions-m5max.md).

## Quick start

Install the alpha package from PyPI into a Python 3.13 environment:

```bash
uv run --no-project --python 3.13 --with mlx-atomistic \
  python -c "import mlx_atomistic as ma; print(ma.__version__)"
```

For everyday development, install the core package and lightweight `test` group once
in the primary checkout's `.venv` using Python 3.13.

```bash
uv sync --locked
uv run python -m pytest -m "not slow" -n 4 --dist loadfile
```

Only when running Jupyter notebooks, add the optional notebook and visualization extras into
the same checkout environment instead of creating a second `.venv`:

```bash
uv sync --locked --extra notebook --extra prep --extra viz
uv run python -m ipykernel install --user --name mlx-atomistic --display-name "mlx-atomistic"
uv run jupyter lab
```

For OpenMM, PySCF, or other external reference comparisons, point a gitignored
`.env` file (or `MLX_ATOMISTIC_REF_PYTHON`, see `.env.example` and
[`docs/testing.md`](docs/testing.md)) at a persistent external reference
environment and invoke it through `python3 scripts/run_ref.py` instead of
disposable `uv run --with` environments or local simulator builds.

For isolated feature branches or parallel agent work, create a linked worktree under
`.agents/worktrees/<name>` instead of cloning sibling checkouts:

```bash
uv run --no-project scripts/worktree.py create my-feature
uv run --no-project scripts/worktree.py list
uv run --no-project scripts/worktree.py remove my-feature
```

`create` fetches `origin/main` and starts `feat/<name>` (or `--branch`) at that commit,
even from a linked checkout. It leaves local `main` and existing checkouts untouched.
If the fetch fails, creation stops before writing a branch or worktree. Repositories
without an `origin` remote default to the calling checkout's committed `HEAD`.

- Pass `--base HEAD` to build on the current branch or `--base <SHA>` to pin a local commit.
  An explicit `--base origin/main` also refreshes that ref.
- Pass `--offline` to use the cached `origin/main`. If the ref is missing, fetch first
  or choose an explicit local base.

All linked worktrees share the primary checkout's `.venv`. Creating a worktree never
installs dependencies or changes that environment. From a linked checkout, run
project tools with the worktree runner.

```bash
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider
uv run --no-project scripts/worktree.py run ruff check --no-cache src tests scripts
uv run --no-project scripts/worktree.py memory
```

The runner selects tools in the primary `.venv/bin`, puts the current checkout's
`src/` first on `PYTHONPATH`, and disables bytecode writes and automatic dependency
sync for child commands. It stops if `.python-version` or `uv.lock` differs from the
primary checkout. Coordinate dependency updates there before running more jobs.
Managed worktrees contain a small, ignored `.venv` guard file. It makes plain
`uv run` and `uv sync` stop before creating an environment or changing the
primary checkout's editable install. Keep the guard in place. Install or update
packages once in the primary checkout.

Compute jobs share a [per-user memory budget](docs/runtime-boundaries.md#shared-compute-budget)
across checkouts. The `memory` command reports bytes, including the headroom
for new work in `growth_bytes`. For a checkout predating admission, invoke
the **primary** runner from the linked checkout and declare the expected
peak of the launched process. Here the forecast is 512 MiB.

```bash
primary="$(git rev-parse --path-format=absolute --git-common-dir)/.."
uv run --no-project "$primary/scripts/worktree.py" run --memory-mib 512 python -m pytest tests/test_core.py
```

The script links shared `.env`, `vendors/`, `results/models`, and
`results/reference-inputs` when present. Treat these as read-only. Each worktree
has its own `results/` directory. The `remove` command blocks on dirty files or
unarchived outputs and keeps the Git branch intact.

For short one-off runs where local bytecode or pytest caches are unwanted, pass
`PYTHONDONTWRITEBYTECODE=1` and `pytest -p no:cacheprovider` rather than disabling the global
`uv` cache. `.agents/` is already gitignored, and you can exclude `.agents/worktrees/**` from
IDE watchers and OS search indexers. See [`AGENTS.md`](AGENTS.md#worktrees-and-parallel-work)
for worker handoff and ownership rules.

## Benchmarks

```bash
uv run python -m mlx_atomistic.benchmarks.md_suite list
uv run python -m mlx_atomistic.benchmarks.lj_md --sizes 128,512,2048 --steps 20 --json
uv run python -m mlx_atomistic.benchmarks.mm_force_terms --evaluations 20 --json
uv run python -m mlx_atomistic.benchmarks.validation_gauntlet --json
uv run python -m mlx_atomistic.benchmarks.stability --json
uv run python -m mlx_atomistic.benchmarks.dft_scf --sizes 8,16,24,32 --iterations 5 --mixer both --json
```

Committed benchmark summaries live under [`docs/benchmarks/`](docs/benchmarks/README.md).
Generated raw JSON, CSV, and trajectory outputs stay under gitignored `results/`.

## Documentation

The full documentation (narrative guides plus an auto-generated API reference)
lives at **[appautomaton.com/mlx-atomistic](https://appautomaton.com/mlx-atomistic/)**:

- [Overview](https://appautomaton.com/mlx-atomistic/overview/): runtime architecture and documentation map.
- [Molecular mechanics](https://appautomaton.com/mlx-atomistic/mm/molecular-mechanics/): topology, force-field terms, PME, virtual sites, GBSA/OBC, soft-core lambda, and replica exchange.
- [Density functional theory](https://appautomaton.com/mlx-atomistic/dft/dft-production-core/): periodic plane-wave SCF, GTH/UPF pseudopotentials, spin, smearing, stress, bands, and phonons.
- [API reference](https://appautomaton.com/mlx-atomistic/api/): generated directly from package docstrings.
- [Benchmarks](https://appautomaton.com/mlx-atomistic/benchmarks/): validation gauntlet, MD and DFT decision ledgers, and material validation.
- [Validation and performance](docs/validation-and-performance.md)
- [mVenus validation protocol](docs/mvenus-validation.md)

Edit guides and benchmark reports in [`docs/`](docs/) and describe public
Python interfaces in their [docstrings](src/mlx_atomistic/).
[Documentation checks](docs/testing.md#documentation-sources) run directly on
these sources. The [App Automaton website repository](https://github.com/appautomaton/appautomaton.github.io/tree/main/sites/mlx-atomistic)
owns the frontend and publishes the site on its own schedule. Maintainers
can [request an earlier documentation refresh](docs/release.md#refresh-the-documentation)
from this checkout. A package release and a website update can use different
revisions.

## Runtime boundary

`mlx_atomistic` is the product runtime. Low-level MD kernels accept Lennard-Jones
reduced-unit inputs unless a caller converts at the API boundary. Prepared-system
artifacts carry explicit physical-unit metadata. Sparse trajectory frames stay separate
from dense per-step diagnostics. See
[`docs/runtime-boundaries.md`](docs/runtime-boundaries.md) for dependency roles and
reference-engine provenance, and [`docs/units.md`](docs/units.md) for the unit policy.

## Part of App Automaton

mlx-atomistic is part of **[App Automaton](https://appautomaton.com)**, a set of
open skills, harnesses, and on-device tools for engineering with AI coding agents,
focused on local-first, Apple-Silicon-native execution.

## Community and acknowledgements

We are grateful to the AI community at ⚫️⚪️🟡 [LINUX DO](https://linux.do/)
for its support, thoughtful discussions, and enthusiasm for open, practical AI
engineering.

## License

[MIT](LICENSE). Bundled upstream notices for the BioEmu-2 adaptation live in
[`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](src/mlx_atomistic/BIOEMU2_NOTICES.txt).
