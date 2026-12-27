# DFT Pseudopotentials

The DFT layer includes an ion-model surface while keeping the engine small and
inspectable. The legacy teaching runtime and the periodic plane-wave runtime
share parsed UPF and GTH data but retain separate execution boundaries.

## What Is Implemented

- `PseudopotentialData` stores parsed local potential data, valence charge, and
  nonlocal metadata.
- `Ion` and `IonCollection` place parsed pseudopotentials at periodic ion
  centers.
- `LocalPseudopotentialField` builds `V_local(r)` on a real-space DFT grid.
- `NonlocalPseudopotentialOperator` applies ion-aware separable projectors when
  parsed projector metadata is available.
- `DFTSystem` accepts `IonCollection` and defaults the electron count to the
  sum of valence charges for neutral systems.
- `run_scf(...)` records pseudopotential diagnostics:
  `pseudopotential_format`, `ion_count`, `valence_electron_count`,
  `nonlocal_available`, and `nonlocal_applied`.

## UPF

`read_upf(path)` reads UPF v2-style XML files from Quantum ESPRESSO-style
sources. The current path uses:

- `PP_HEADER` for element and valence charge.
- `PP_MESH/PP_R` and `PP_RAB` for radial samples and quadrature weights.
- `PP_LOCAL` for the local potential.
- `PP_BETA.*` tags for nonlocal projector metadata.
- The complete symmetric `PP_DIJ` matrix, converted from Rydberg to Hartree.

The legacy teaching path interpolates the local potential onto its real-space
grid. Its proof-level nonlocal operator still consumes only the diagonal
couplings and is not a production UPF implementation.

The periodic layer implements a scalar norm-conserving UPF path. It follows
Quantum ESPRESSO's compensated radial transform: subtract `erf(r) / r` before
quadrature, restore the analytic reciprocal-space Coulomb tail, and use the
finite `G=0` alpha term. Literal source oracles and a numerical GTH-equivalence
test cover the transform and fixed-cell local force. The compact nonlocal
operator preserves the complete symmetric `PP_DIJ`, evaluates radial
projectors with normalized real harmonics through `l=3`, and reuses the same
bounded k-point batch backend as periodic GTH. Periodic SCF, frozen-density
bands, analytic fixed-cell forces, and checkpoint identity dispatch through
that format-neutral runtime boundary.

The periodic boundary is fail-closed. Non-NLCC scalar norm-conserving UPF
inputs without ultrasoft augmentation, PAW or spin-orbit terms run through
the full periodic surface, including checkpoints. Scalar norm-conserving UPF inputs with valid `PP_NLCC` nonlinear core
correction are supported on two restricted routes. Spin-unpolarized
fixed-occupation `ProductionPBEExchangeCorrelation` SCF (including same-process
pause continuation via `pause_after_iteration` and `continue_from`),
frozen-density bands, analytic fixed-cell forces and analytic or
finite-difference stress run on CPU or Metal (with host float64 core
preprocessing, radial splines, Ewald terms and force contractions, plus
double-float compensated stress grid reductions on Metal). Collinear `fixed_magnetization` fixed-occupation
`ProductionSpinPBEExchangeCorrelation` runs `run_periodic_scf` (including
same-process pause continuation via `pause_after_iteration` and
`continue_from`), `run_periodic_spin_band_energies`, `periodic_scf_forces`,
and analytic or frozen finite-difference stress on CPU or Metal (with host
float64 core preprocessing, radial transforms and splines, Ewald terms and
force contractions, plus double-float compensated stress grid reductions on
Metal), keeping unconstrained spin, reconverged spin stress, durable
checkpoints, optimization, phonons and session adapters closed. Geometry and
cell optimization, point-group-reduced meshes, and durable checkpoints remain
closed for all NLCC inputs. Parsing an unsupported
file preserves its identity while execution still rejects unsupported physics
or routes before large allocations.

`source` Periodic UPF caches radial transforms on uniform momentum nodes
and evaluates cubic splines for local, nonlocal and nonlinear core
contributions. [Analytic stress](./dft-stress-variable-cell.md) accepts scalar
norm-conserving UPF with unpolarized MLX PBE and fixed-magnetization collinear
spin PBE with fixed integer occupations and no point-group mesh reduction. Synthetic tests cover a triclinic tensor and an isotropic
finite difference. The variable-cell controller uses this stress API.
No UPF material relaxation is certified.

The real-file Si ONCVPSP test runs one Γ-only SCF iteration at 4 Ha.
It checks execution and projector use. Validating material accuracy requires
converged relative energies, forces and stresses from a reference calculation
using the same pseudopotential file.

## GTH

`read_gth(path, element=..., name=...)` reads both single GTH files and CP2K
database entries. The local GTH potential is evaluated analytically:

```text
V_local(r) = -Z_ion erf(r / √2 r_loc) / r
             + exp[-0.5(r/r_loc)²] Σᵢ cᵢ(r/r_loc)²ⁱ
```

The derivative of this local form is used for fixed-density ion-force checks.
GTH nonlocal channel metadata is parsed and applied by the same separable
operator path when projector metadata is present. GTH inputs that explicitly
declare zero nonlocal channels (`nnonloc = 0` in standalone files or CP2K
databases, recorded immutably as `gth_local_only=True`) execute through the
same periodic operator interface with exact zero nonlocal action, energy, and
forces, skipping projector setup and cache allocations, and mix cleanly with
projecting GTH species while keeping unmarked empty GTH inputs and GTH plus UPF
mixtures rejected.

The periodic plane-wave GTH path implements normalized real spherical
harmonics including the five d-channel projectors in Quantum ESPRESSO
ordering. The f channel admits only its first radial projector. Analytic harmonic identities, Hermiticity, and cell
translation invariance are deterministic gates. This implementation support
does not by itself certify d-block material transferability. The bcc Iron
PBE/GTH-q16 cutoff and k-point study passes its magnetic-moment check.
The matching q8 study fails it. The [transferability matrix](./dft-gth-transferability.md)
reports results separately for each material and observable.
The current Fe q16 full-versus-reduced SCF oracle passes
after exact rotated-density reconstruction. Coverage is complete, but the
production GTH envelope remains unverified because locked MgO residuals and
older evidence-identity blockers are retained.

## Forces

For ion-backed systems, reported forces include:

```text
F_total = F_local electron-ion + F_center-center + F_nonlocal correction
```

The legacy nonlocal term is a fixed-orbital finite-difference correction. The
periodic GTH and scalar norm-conserving UPF paths instead use analytic
projector-phase derivatives at a converged fixed-cell SCF state. These
consistency gates do not by themselves establish broad material accuracy.

## Current Limits

- The legacy UPF nonlocal operator remains proof-level and diagonal-only. The
  periodic implementation consumes full same-channel `PP_DIJ` and has
  synthetic operator, force and stress checks.
- Ultrasoft, PAW and spin-orbit UPF inputs remain unsupported. Scalar
  norm-conserving UPF nonlinear core correction is supported on fixed-occupation
  spin-unpolarized `ProductionPBEExchangeCorrelation` CPU and Metal SCF,
  frozen-density band, analytic fixed-cell force and stress routes, and on
  `fixed_magnetization` fixed-occupation `ProductionSpinPBEExchangeCorrelation`
  CPU and Metal SCF, spin band-energy, analytic fixed-cell force, and analytic
  or frozen finite-difference stress routes (with standard `Hpsi` precision and
  unreduced k-point meshes). Geometry and cell optimization, unconstrained spin,
  reconverged spin stress, smearing, point-group-reduced meshes, phonons,
  session adapters and durable checkpoints remain closed.
- This pseudopotential milestone does not certify geometry or stress. The
  current periodic runtime separately provides verified fixed-cell Silicon
  relaxation and one bounded analytic-stress/variable-cell 2H-Silicon path;
  broader pseudopotential transferability remains open.
- Vendor checkouts remain reference material only; the package does not import
  Quantum ESPRESSO or CP2K code.

## Benchmark

Run:

```bash
uv run python -m mlx_atomistic.benchmarks.dft_pseudopotential --json
```

The benchmark compares compact Gaussian, UPF-local, and GTH-local SCF cases and
reports timing plus pseudopotential diagnostics when explicit pseudopotential
files are supplied. Without extra inputs, the installed package runs only the
self-contained Gaussian case:

```bash
uv run python -m mlx_atomistic.benchmarks.dft_pseudopotential --json
uv run python -m mlx_atomistic.benchmarks.dft_pseudopotential --upf path/to/pseudo.upf --gth path/to/pseudo.gth --gth-element H --json
```
