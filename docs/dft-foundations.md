# DFT Foundations

This page covers the foundational plane-wave DFT concepts in `mlx_atomistic`
and explains the split between the legacy `DFTSystem`/`run_scf` teaching
surface and the periodic `PeriodicDFTSystem`/`run_periodic_scf` materials
runtime.

## Two DFT Surfaces

- **Periodic plane-wave runtime (`PeriodicDFTSystem` and `run_periodic_scf`):**
  The active materials path. It supports full-rank orthorhombic and triclinic
  cells, `ProductionPBEExchangeCorrelation` (PBE-PW92) and collinear
  `ProductionSpinPBEExchangeCorrelation`, reciprocal-space GTH and scalar
  norm-conserving UPF pseudopotentials, Monkhorst-Pack and Gamma-centered
  k-point meshes, block-Davidson/Rayleigh-Ritz eigensolves, Fermi-Dirac
  smearing (`PeriodicFermiDiracSmearing`), analytic forces and stress,
  fixed-cell and variable-cell relaxation, frozen-density bands and DOS with
  band unfolding, and finite-displacement phonons. It also integrates with ASE
  and Phonopy through `mlx_atomistic.ase` and drives Born-Oppenheimer MD
  through `mlx_atomistic.bomd.PeriodicDFTForceTerm`.
- **Legacy dense-reference surface (`DFTSystem` and `run_scf`):** A small
  spin-unpolarized Gamma-point plane-wave prototype kept for teaching,
  dense-diagonalization reference checks, and compact solver diagnostics.

## What the Legacy Surface Models

The legacy prototype tracks one total electron density `ρ(r)`. For closed-shell
systems, each spatial orbital is doubly occupied:

```text
ρ(r) = 2Σᵢ |ψᵢ(r)|²
```

Odd or fractional electron counts are allowed for toy examples. Separate
`ρ↑(r)` and `ρ↓(r)` spin-density helpers exist on the legacy path as
diagnostics, while full self-consistent collinear spin runs on the periodic
`PeriodicDFTSystem` surface through `PeriodicCollinearSpinConfig`.

## Units

DFT internals use Hartree atomic units:

```text
ℏ = 1
m_e = 1
e = 1
4πε₀ = 1
```

Coordinates and cell vectors are in bohr, energies are in Hartree, forces are
in Hartree/bohr, stresses are in Hartree/bohr^3, and the electron density
integrates to the total valence electron count over the cell.

## Shared and Legacy Numerical Pieces

- `RealSpaceGrid` represents a uniform fractional grid in an orthorhombic or
  full-rank triclinic `Cell`.
- `ReciprocalGrid` stores FFT-compatible `G` vectors, `|G|^2`, and integer
  indices.
- `normalize_orbitals(...)` enforces `∫ |ψᵢ(r)|² dr = 1`.
- `density_from_orbitals(...)` builds `ρ(r)` from occupied orbitals.
- `LocalGaussianPseudopotential` provides a toy local external potential for
  the legacy surface.
- `hartree_potential(...)` solves the periodic Poisson equation in reciprocal
  space with the `G = 0` term set to zero.
- `DiracExchange`, `LDACorrelationPZ81`, `LDACorrelationPW92`,
  `LDAExchangeCorrelation`, `PBEExchangeCorrelation`,
  `ProductionPBEExchangeCorrelation`, and `ProductionSpinPBEExchangeCorrelation`
  provide the exchange-correlation hierarchy.
- `run_scf(...)` and `run_periodic_scf(...)` iterate density, effective
  potential, and orbitals with linear or Pulay DIIS density mixing.
- `read_upf(...)` and `read_gth(...)` parse pseudopotential files for both
  legacy diagnostics and periodic plane-wave calculations.

Programmatic toy systems are available as `toy_one_electron_dft_example()` and
`toy_closed_shell_dft_example()` from `mlx_atomistic.examples`.

## Evidence Boundary

The legacy `DFTSystem`/`run_scf` surface is a small teaching and
dense-reference tool. Verified scientific claims belong to the periodic
`PeriodicDFTSystem`/`run_periodic_scf` runtime and are recorded per material
and workload in the
[DFT material-validation ledger](./benchmarks/dft-material-validation.md) and
the [DFT production core guide](./dft-production-core.md).
