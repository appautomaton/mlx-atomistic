<p align="center">
  <a href="https://appautomaton.com/mlx-atomistic/">
    <img src="https://appautomaton.com/mlx-atomistic/og.png" alt="mlx-atomistic: Apple Silicon-native molecular dynamics, DFT, quantum chemistry, ML potentials, and conformational sampling on MLX and Metal" width="760">
  </a>
</p>

<h1 align="center">mlx-atomistic</h1>

<p align="center">
  Apple Silicon-native alpha runtime for <b>molecular dynamics</b>, <b>periodic DFT</b>,
  <b>molecular quantum chemistry</b>, <b>ML interatomic potentials</b>, and <b>conformational sampling</b>,
  built directly on <a href="https://github.com/ml-explore/mlx">MLX</a> and Metal.<br>
  It runs locally on the GPU in your Mac, with no CUDA, server, or cloud.
</p>

<p align="center">
  <a href="https://appautomaton.com/mlx-atomistic/"><img alt="Documentation" src="https://flat.badgen.net/badge/docs/appautomaton.com/0c8c7e"></a>
  <a href="https://pypi.org/project/mlx-atomistic/"><img alt="PyPI" src="https://flat.badgen.net/pypi/v/mlx-atomistic?color=0c8c7e"></a>
  <a href="https://github.com/appautomaton/mlx-atomistic/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/appautomaton/mlx-atomistic/actions/workflows/ci.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.13" src="https://flat.badgen.net/badge/python/3.13/3776AB"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://flat.badgen.net/badge/license/MIT/1d1d1f"></a>
  <a href="https://appautomaton.com"><img alt="Part of App Automaton" src="https://flat.badgen.net/badge/part%20of/App%20Automaton/0c8c7e"></a>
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

## Overview

`mlx-atomistic` runs atomistic and electronic-structure simulations directly on Apple Silicon Macs. The core package depends only on [MLX](https://github.com/ml-explore/mlx), NumPy, and SciPy, with custom Metal kernels for direct-space nonbonded forces, Particle Mesh Ewald electrostatics, plane-wave transforms, and high-precision matrix products. You can move from structure preparation to molecular dynamics, periodic solids, or molecular quantum chemistry in one Python 3.13 process without PyTorch or JAX.

Start with the [overview guide](docs/overview.md) for supported workflows and the [validation report](docs/validation-and-performance.md) for accuracy and device limits on tested systems.

## What you can run

- **Molecular dynamics and enhanced sampling:** Classical force fields (Lennard-Jones, Coulomb, harmonic bonds and angles, periodic and Ryckaert-Bellemans torsions, CHARMM Urey-Bradley, NBFIX, and CMAP, virtual sites, and distance or SETTLE water constraints) paired with 32-atom Metal nonbonded kernels and order-5 PME. You can step trajectories in NVE, Langevin or Nose-Hoover NVT, and Monte Carlo or C-rescale NPT through `Simulation`, and analyze free energies with umbrella sampling, well-tempered metadynamics, MBAR, thermodynamic integration, and replica exchange.
- **Periodic plane-wave DFT:** Kohn-Sham PBE calculations (`PeriodicDFTSystem` and `run_periodic_scf`) with GTH and scalar norm-conserving UPF pseudopotentials (including nonlinear core corrections), Monkhorst-Pack meshes, block-Davidson eigensolves, collinear spin, Fermi-Dirac smearing, analytic forces and stress, variable-cell relaxation, frozen-density bands and DOS with band unfolding, Berry-phase polarization, and finite-displacement phonons. `mlx_atomistic.bomd` drives Born-Oppenheimer MD from `PeriodicDFTForceTerm`, and `mlx_atomistic.ase` connects classical or DFT force terms to ASE and Phonopy.
- **Molecular quantum chemistry:** Closed- and open-shell Hartree-Fock and Kohn-Sham DFT (RHF, UHF, ROHF, RKS, and UKS) with bundled `def2` orbital and density-fitting basis sets, RI-MP2/UMP2 and closed-shell RI-CCSD(T), CIS and TDDFT excited states, analytical nuclear gradients, counterpoise and polarizable or point-charge embedding, spin-orbit coupling, and harmonic or hindered-rotor thermochemistry.
- **Torch-free ML potentials and peptide sampling:** Pretrained [AceFF-2.0 (`TensorNet2`)](docs/validation-and-performance.md#run-aceff-20-locally) scores and relaxes small-molecule conformers, [PET-MAD (XS, S, and M)](docs/pet-mad.md) evaluates energies, forces, and stress across elements 1 to 102, [MACE](docs/mace.md) is a general equivariant potential with its own Metal kernels, [DPA-4.5-Plus](docs/dpa45.md) evaluates energies and forces of single structures, and [`MLIPForceTerm`](docs/validation-and-performance.md#try-a-differentiable-active-region) or covalent ML/MM terms couple differentiable MLX potentials into MD. [`scripts/demo_bioemu2_chignolin.py`](scripts/demo_bioemu2_chignolin.py) samples BioEmu-2 Chignolin (`GYDPETGTWG`) conformations in strict FP32 MLX. Pretrained weights are downloaded separately and loaded without PyTorch.
- **System preparation and streaming I/O:** Native importers read supported subsets of AMBER `prmtop`/`inpcrd`, CHARMM PSF/parameter, and GROMACS `.top`/`.gro` files with explicit [physical-unit metadata](docs/units.md) (while low-level kernels accept reduced units when called directly). Sessions keep handoffs in bounded memory, support live [shared-memory readers](docs/md-shared-memory.md), and stream `.dcd` or `.npz` trajectories.

## Measured on Apple M5 Max

We measured these baselines on an Apple M5 Max at normal power. The linked reports give the inputs and measurement conditions.

- **Macromolecular MD.** On August 24, 2026, at `a219226`, we timed three 750-step runs per system using fixed-cell NVT, PME electrostatics and a 4 fs timestep. Median times were `0.5694 ms/step` for 5DFR (23,558 atoms), `1.8169 ms/step` for the charged four-cell JAC system (94,232 atoms) and `1.9479 ms/step` for GPCRmd 729 with CHARMM NBFIX and CMAP (92,001 atoms). See the [MD performance ledger](docs/benchmarks/md-performance-decisions-m5max.md) for the full protocol and OpenMM comparison.
- **Periodic DFT (8-atom diamond silicon, PBE/GTH-q4, 25 Ha cutoff, `56x56x56` FFT grid, `6x6x6` k-mesh):** A 14-cycle SCF solve completed in `44.914 s` (down from `152.291 s` in the initial solver). Validated material cases cover Si, C, MgO, metallic fcc Al (`a0 = 4.039885 A`, `0.024%` lattice error), collinear magnetic bcc Fe (`2.33818 uB/atom` on the full mesh), Si Gamma phonons, and 2H-Si variable-cell relaxation (`22.707 s`). Details are in the [DFT material-validation ledger](docs/benchmarks/dft-material-validation.md) and [DFT performance ledger](docs/benchmarks/dft-performance-decisions-m5max.md).

## Quick start

Try the alpha release from PyPI in an isolated Python 3.13 run with [uv](https://docs.astral.sh/uv/):

```bash
uv run --no-project --python 3.13 --with mlx-atomistic \
  python -c "import mlx_atomistic as ma; print(ma.__version__)"
```

To work from a local checkout, sync the core package and lightweight `test` dependency group once in the repository root:

```bash
uv sync --locked
uv run python -m pytest -m "not slow" -n 4 --dist loadfile
```

Add optional extras into that same `.venv` only when you need PDB/structure preparation (`prep`), trajectory analysis and visualization bridges (`viz`), or JupyterLab (`notebook`):

```bash
uv sync --locked --extra notebook --extra prep --extra viz
uv run python -m ipykernel install --user --name mlx-atomistic --display-name "mlx-atomistic"
uv run jupyter lab
```

### Development and parallel checkouts

When working on isolated branches or running multiple coding agents in parallel, create a managed worktree under `.agents/worktrees/<name>` rather than cloning a second repository:

```bash
uv run --no-project scripts/worktree.py create my-feature
uv run --no-project scripts/worktree.py list
uv run --no-project scripts/worktree.py remove my-feature
```

`create` fetches `origin/main` and branches `feat/<name>` (or `--branch`) from that commit without touching local `main` or other checkouts. Pass `--base HEAD` to start from the calling branch, `--base <SHA>` to pin a commit, or `--offline` to use the cached `origin/main` ref.

Linked worktrees share the primary checkout's `.venv` and include a small ignored `.venv` guard file so accidental `uv sync` calls stop instead of creating duplicate environments. Run tests and linters from a worktree through the runner, which puts that worktree's `src/` first on `PYTHONPATH`:

```bash
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider
uv run --no-project scripts/worktree.py run ruff check --no-cache src tests scripts
uv run --no-project scripts/worktree.py memory
```

Local tests and benchmarks cooperate through a [shared per-user memory budget](docs/runtime-boundaries.md#shared-compute-budget). `memory` reports current usage and remaining headroom (`growth_bytes`). When running an older checkout that predates automatic admission, call the primary checkout's runner and declare a peak memory forecast:

```bash
primary="$(git rev-parse --path-format=absolute --git-common-dir)/.."
uv run --no-project "$primary/scripts/worktree.py" run --memory-mib 512 python -m pytest tests/test_core.py
```

When optional local reference datasets or a `.env` file (for `python3 scripts/run_ref.py`, see `.env.example` and [`docs/testing.md`](docs/testing.md)) exist in the primary checkout, the script links them as read-only inputs while keeping each worktree's `results/` output folder separate. `remove` stops if files are dirty or outputs are unarchived, and leaves the Git branch intact. For short runs where bytecode or pytest caches are unwanted, set `PYTHONDONTWRITEBYTECODE=1` and pass `-p no:cacheprovider`. You can also exclude `.agents/worktrees/**` from IDE watchers and OS search indexers.

## Benchmarks

Run the built-in smoke and diagnostic suites from the repository root:

```bash
uv run python -m mlx_atomistic.benchmarks.md_suite list
uv run python -m mlx_atomistic.benchmarks.lj_md --sizes 128,512,2048 --steps 20 --json
uv run python -m mlx_atomistic.benchmarks.mm_force_terms --evaluations 20 --json
uv run python -m mlx_atomistic.benchmarks.validation_gauntlet --json
uv run python -m mlx_atomistic.benchmarks.stability --json
uv run python -m mlx_atomistic.benchmarks.dft_scf --sizes 8,16,24,32 --iterations 5 --mixer both --json
```

Committed summaries live under [`docs/benchmarks/`](docs/benchmarks/README.md), while raw run outputs stay in local `results/` directories.

## Documentation

Full guides and the docstring-generated API reference are published at **[appautomaton.com/mlx-atomistic](https://appautomaton.com/mlx-atomistic/)**:

- [Overview](https://appautomaton.com/mlx-atomistic/overview/): architecture, workflows, and guide map.
- [Molecular mechanics](https://appautomaton.com/mlx-atomistic/mm/molecular-mechanics/): topologies, force fields, PME, virtual sites, GBSA/OBC, alchemical terms, and replica exchange.
- [Density functional theory](https://appautomaton.com/mlx-atomistic/dft/dft-production-core/): periodic plane-wave SCF, GTH and UPF pseudopotentials, spin, smearing, stress, bands, and phonons.
- [API reference](https://appautomaton.com/mlx-atomistic/api/) and [`llms.txt`](https://appautomaton.com/mlx-atomistic/llms.txt): generated from package docstrings.
- [Benchmarks](https://appautomaton.com/mlx-atomistic/benchmarks/): validation gauntlet, M5 Max performance ledgers, and DFT material validation.
- Source guides in [`docs/`](docs/), including [production MD](docs/production-md.md), [units](docs/units.md), [runtime boundaries](docs/runtime-boundaries.md), [validation and performance](docs/validation-and-performance.md), and the [mVenus validation protocol](docs/mvenus-validation.md).

CI checks the Markdown sources in [`docs/`](docs/) and public Google-style docstrings in [`src/mlx_atomistic/`](src/mlx_atomistic/) directly (see [`docs/testing.md`](docs/testing.md#documentation-sources)). The [App Automaton website repository](https://github.com/appautomaton/appautomaton.github.io/tree/main/sites/mlx-atomistic) renders and publishes the live site on its own schedule, and maintainers can trigger an [on-demand refresh](docs/release.md#refresh-the-documentation).

## Part of App Automaton

`mlx-atomistic` is part of **[App Automaton](https://appautomaton.com)**, a collection of open skills, harnesses, and local-first tools built for engineering with AI coding agents on Apple Silicon.

## Community and acknowledgements

We are grateful to the community at ⚫️⚪️🟡 [LINUX DO](https://linux.do/) for thoughtful discussions, feedback, and enthusiasm for open, practical AI engineering.

## License

[MIT](LICENSE). Upstream notices for the BioEmu-2 adaptation are bundled in [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](src/mlx_atomistic/BIOEMU2_NOTICES.txt).
