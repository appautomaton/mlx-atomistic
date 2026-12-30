# Overview

`mlx_atomistic` is an experimental Apple Silicon-native atomistic simulation
runtime built on MLX and Metal. It targets Python 3.13 through `uv` and executes
both molecular dynamics and density-functional-theory kernels locally on Apple
Silicon GPUs.

Choose a workflow in the [documentation map](#documentation-map).
The [API reference](https://appautomaton.com/mlx-atomistic/api/) gives signatures
and examples from the source. See [validation and performance](./validation-and-performance.md)
for measured accuracy, device settings and limits on specific systems.

## Runtime Boundary

`mlx_atomistic` is the primary trajectory and electronic-structure runtime in
this repository. OpenMM, LAMMPS, Quantum ESPRESSO, CP2K, and source trees under
`vendors/` are reference and validation surfaces only. They never replace the
MLX runtime path.

## Two Scales, One Runtime

- **Density Functional Theory** provides a periodic plane-wave Kohn-Sham
  implementation (`PeriodicDFTSystem` and `run_periodic_scf`) with PBE-PW92,
  GTH and scalar norm-conserving UPF pseudopotentials, Monkhorst-Pack
  integration, block-Davidson/Rayleigh-Ritz solves, collinear spin, Fermi-Dirac
  smearing, analytic forces and stress, variable-cell relaxation, frozen-density
  band paths, density of states, band unfolding, and finite-displacement
  phonons. A separate legacy Gamma-point teaching and dense-reference surface
  (`DFTSystem` and `run_scf`) remains available for tiny checks. Verified
  material claims stay tied to the published rows in the
  [DFT material-validation ledger](./benchmarks/dft-material-validation.md).
- **Molecular Mechanics** provides Lennard-Jones and Coulomb nonbonded terms,
  bonded force fields, CHARMM Urey-Bradley, NBFIX, and CMAP, virtual sites,
  differentiable triclinic `Cell` minimum-image geometry, 32-atom Metal
  nonbonded kernels (`mlx_interaction32`), order-5 Particle Mesh Ewald,
  constrained NVE, Langevin NVT, and orthorhombic Monte Carlo NPT
  (`MonteCarloBarostat` and `simulate_npt`).
- **Ecosystem Bridges and BOMD** expose optional ASE and Phonopy integration
  (`mlx_atomistic.ase`), native Born-Oppenheimer MD through
  `PeriodicDFTForceTerm` (`mlx_atomistic.bomd`), and streaming `.dcd` output
  alongside native `.npz` trajectories.

## Electronic structure on the CPU

| Question | Method | What to check |
| --- | --- | --- |
| How does a periodic perturbation change a crystal's density and forces? | [Static linear response](dft-periodic-response.md) | A resolved gap and a small projected residual on the full k mesh |
| Which electronic configurations contribute as a bond stretches? | [Full and selected active-space CI](active-space-ci.md) | The chosen orbitals, spin, full-space residual and reduced density matrices |
| Can an approximate contraction reduce the cost of a closed-shell solve? | [Hypercontracted RI-CCSD ladder](qc-ladder-thc.md) | The exact final residual, any fallback and the total cost including setup |

## Benchmarks on Apple M5 Max

- [Molecular dynamics](./benchmarks/md-performance-decisions-m5max.md#fixed-cell-nvt-on-2026-08-24) covers fixed-cell throughput on two solvated protein systems and a membrane system. The OpenMM comparison uses the 94,232-atom JAC system.
- [Periodic DFT](./benchmarks/dft-performance-decisions-m5max.md) records the cost of a complete self-consistent field solve for diamond silicon. The [material validation results](./benchmarks/dft-material-validation.md) cover accuracy.

## Install the Alpha

```bash
uv run --no-project --python 3.13 --with mlx-atomistic \
  python -c "import mlx_atomistic as ma; print(ma.__version__)"
```

Checkout extras stay optional: `prep` for topology import, `viz` for
visualization and optional ASE/MDAnalysis/MDTraj bridges, and `notebook` for
Jupyter.

```bash
uv venv --python 3.13
uv sync --extra notebook --extra prep --extra viz
uv run python -m ipykernel install --user \
  --name mlx-atomistic --display-name "mlx-atomistic"
uv run jupyter lab
```

## Documentation Map

- [Runtime boundaries](./runtime-boundaries.md)
- [Testing](./testing.md)
- [Molecular Mechanics](./molecular-mechanics.md)
- [Real MM core](./real-mm-core.md)
- [Production MD](./production-md.md)
- [MD acceleration](./md-acceleration.md)
- [Metal interaction engine](./metal-interaction-engine.md)
- [DFT foundations](./dft-foundations.md)
- [DFT SCF core](./dft-scf-core.md)
- [DFT production core](./dft-production-core.md)
- [DFT material validation](./benchmarks/dft-material-validation.md)
- [Validation and performance](./validation-and-performance.md)
- [Benchmarks](./benchmarks/README.md)
- [Release checklist](./release.md)
