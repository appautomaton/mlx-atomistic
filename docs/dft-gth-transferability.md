# Periodic GTH Transferability

This document is the scientific and engineering contract for Phase 7 of the
[DFT roadmap](./dft-roadmap.md). It defines the production boundary of the
periodic Goedecker-Teter-Hutter (GTH) path. Universal pseudopotential accuracy
is not inferred from parser support, projector identities, or one material.

## Runtime Boundary

The product runtime remains element-agnostic. `PeriodicDFTSystem` supplies one
`PseudopotentialData` value per ion, and the local potential, nonlocal
projectors, forces, stress, and self-consistent field controller dispatch from
that data. Phase 7 must not add element names, material names, or fitted
corrections to the runtime path.

The admitted GTH envelope supports real nonlocal channels through angular
momentum `l = 2`. Parsed UPF input and GTH channels above this boundary remain
proof-level and are not promoted by this phase.

## Transferability Matrix

The matrix is computed from locked observables, thresholds, and evidence
identities. It must cover all of the following without selecting only passing
metrics from a source report:

- representative s-, p-, and d-block elements;
- covalent, metallic, ionic, and magnetic solid environments;
- homogeneous and mixed-species cells;
- local and nonlocal energy and force execution;
- insulating fixed occupations, metallic smearing, and collinear spin.

Every material record binds the exact pseudopotential resource, reference
bundle or protocol, calculation contract, and runtime identity used by its
evidence. A missing or malformed SHA-256 identity fails closed. A
historical-frozen or project-derived result stays labeled as such and cannot be
reported as current verification.

Point-group k-point reduction has a separate method gate. Aggregating orbit
weights is sufficient for invariant quadrature, but a self-consistent field
calculation must also reconstruct every rotated orbital density. The runtime
now retains exact orbit operations and applies device-resident FFT-grid
permutations to scalar and collinear-spin densities. A matched full-versus-
reduced material oracle remains required for scientific admission. Time-
reversal ownership composes with the same plan because paired states have the
same real-space density.

## Scientific Gates

Equation-of-state cases retain the shared locked thresholds in `dft_eos.py`.
Magnetic Iron retains its published-moment, magnetic-energy-ordering, cutoff,
and k-point gates. Force coverage requires both:

- deterministic local and nonlocal component derivatives across the admitted
  `l = 0`, `l = 1`, and `l = 2` projector envelope;
- at least one mixed-species self-consistent total-force comparison.

The existing Mg-q2/O-q6 MgO case passes its locked lattice, bulk-modulus, and
equation-of-state shape gates, but its bulk derivative remains outside the
strict 15 percent gate and three finite-difference force components remain
outside `1e-4 Ha/bohr`. Those values remain failures. Phase 7 may evaluate the
already prepared Mg-q10 alternative, but only after one bounded feasibility
point passes numerical, memory, and complete-wall controls. Thresholds are not
changed after observing a result.

## Report Semantics

The matrix has three independent outcomes:

- `coverage_complete`: every declared block, environment, occupation mode,
  species mode, and force component has evidence;
- `strict_science_passed`: every required locked scientific metric passes;
- `production_envelope_verified`: coverage and strict science both pass with
  source-bound current or accepted project-derived evidence.

Known residuals are emitted as explicit blockers. Coverage never converts a
scientific failure into a pass, and a single successful material never
generalizes the entire GTH family.

## Efficient Execution Policy

Deterministic parser, identity, projector, and matrix tests run before any
material calculation. Material work follows a fail-early ladder: one central
feasibility point, then only the adjacent cutoff or k-point samples required to
make a decision, and finally a full curve only for an admitted candidate.
Existing source-bound evidence is reused when its fingerprints still match.
No material run is repeated merely to reformat a report.

## Current Matrix Result

Run the deterministic report with:

```bash
uv run python -m mlx_atomistic.benchmarks.dft_gth_transferability --json
```

The committed contract currently reports:

- `coverage_complete = true` across the declared block, environment, species,
  occupation, and force axes;
- `strict_science_passed = false` because the locked Mg-q2/O-q6 bulk-derivative
  and total-force metrics remain outside their thresholds;
- `identity_complete = false` because several older project-derived EOS
  summaries do not retain exact calculation and runtime fingerprints;
- `production_envelope_verified = false`.

The historical-frozen Mg-q10/O-q6 feasibility point used the two-atom primitive cell, a
36-cubed FFT grid, eight occupied bands, and point-group density reconstruction.
It took `39.892 s`, used `63,770,520` peak temporary bytes, and stopped after 80
SCF iterations with a `3.5695e-6` direct orbital residual above the locked
`2e-6` limit. A continuation seeded from that final density and using direct
Rayleigh-quotient refinement improved the residual to `3.0126e-6` without an
extra Hamiltonian application, but it also reached 80 iterations and remained
outside the gate. That study stopped before the full-mesh comparison and
seven-point q10 EOS.

### MgO q10 central point after the Davidson correction

`current-verified` at `6eb460a` on Apple M5 Max, 2026-12-19. Tight Davidson
iterations use Hermitian symmetry to compute weak couplings from retained
Hamiltonian actions. Before direct validation, the solver reorthonormalizes
orbitals reused from the previous SCF iteration.

Two cold reduced-mesh runs each converged in 15 iterations with a maximum
direct orbital residual of `1.986623e-6`. The matched full mesh converged in
18 iterations at `1.997418e-6`. Both met the unchanged `2e-6` limit. Their
energy difference was `3.826013e-7 Ha/atom`, below the `5e-5 Ha/atom` limit.
This diagnostic covers one volume at 40 Ha. The subsequent seven-volume
comparison below rejected this profile. The locked transferability matrix
retains its original evidence.

The raw reports and their SHA-256 digests are under
`results/dft-mgo-transferability/6eb460a-central/` in the local checkout.
The workload fingerprint is
`74453bf759a19229384de6bbd101c17921531c6d93d0e361e5366904a50d6cf1` and
the runtime fingerprint is
`a33608cbc42810c9e097cc86945853c91d0818455ecd6c0a3c957658aa9b485c`.
To repeat the two profiles serially with the same prepared workload, use
an empty output directory for each report and its density file.

```bash
for profile in q10-primitive-c40-k4 q10-primitive-c40-k4-full; do
  uv run --locked python -m mlx_atomistic.benchmarks.dft_mgo eos-point \
    --manifest results/dft-mgo-transferability/workload-v2/manifest.json \
    --profile "$profile" --volume-index 3 \
    --out "results/mgo-check/$profile/report.json" --json
done
```

Check `numerical_passed` in both reports before comparing energies.

### MgO q10 seven-volume result

`current-verified` on Apple M5 Max, 2026-12-19. The registered primitive
Mg-q10/O-q6 profile **failed the equation-of-state comparison**. All seven
cold reduced-mesh calculations passed the numerical checks in 15–17 SCF
iterations. The full central mesh took 18 iterations. Peak physical memory
across the eight isolated processes was 1.872 GB. The reduced and full
meshes agreed to `3.826e-7 Ha/atom` at the center and `6.096e-7 Ha/atom`
in a separate check at the anomalous volume index 4. Both differences
were below the locked `5e-5 Ha/atom` limit.

The fit had an RMS residual of `56.50 meV/atom`. Its Δ against the
all-electron PBE reference was `70.25 meV/atom` against a `3 meV/atom`
limit. The bulk modulus and its pressure derivative ran into opposite fit
bounds and failed their relative-error limits. Do not use these fitted
values as material properties.

`project-derived` sensitivity check. Each column below uses its own
central energy as zero. The last two columns cover just three volumes
and a matched full-mesh center each.

| Volume index | 40 Ha, 36³ FFT (meV/atom) | 40 Ha, 48³ FFT (meV/atom) | 50 Ha, 48³ FFT (meV/atom) |
| --- | ---: | ---: | ---: |
| 3 | 0.00 | 0.00 | 0.00 |
| 4 | −139.20 | −139.25 | +20.56 |
| 5 | −30.51 | −30.61 | +168.54 |

Refining the FFT grid alone preserved the dip. The relative energies
changed sharply with the plane-wave cutoff. The extended cutoff study below tests this
sensitivity across the full curve.

`current-verified` force diagnostic at `46690fe`. With Mg displaced by
`0.05 bohr` along x at volume index 3, three cold full-mesh calculations
gave an analytic Mg-x force of `−0.00152444 Ha/bohr` and a centered
finite difference of `−0.00149037 Ha/bohr` at ±0.01 bohr. The absolute
error of `3.407e-5 Ha/bohr` passed the `1e-4` component limit. The
analytic forces summed to `+0.003479 Ha/bohr` along x. The two-ion check below separates numerical
derivative accuracy from translation invariance.

`source` identities. Both calculations used the workload fingerprint
above and runtime
`c94d21a2976999eb7b63ba73b6fbb811ae3236c4f6f38148d3ef0696a0acb998`.
The local reports are in `results/validation-d29dba3/` under `mgo/`,
`mgo-vol4-oracle/`, `grid48-c40/`, `grid48-c50/` and `q10-force/`.
To repeat the registered checks, run the commands separately from the
repository root. The EOS command at `7a8df14` writes `report.json` and
exits with status 1 for the rejected curve.

```bash
manifest=results/dft-mgo-transferability/workload-v2/manifest.json
out=results/mgo-q10-check
MLX_ATOMISTIC_DEVICE=gpu uv run --locked python -m mlx_atomistic.benchmarks.dft_mgo \
  validate-q10-eos --manifest "$manifest" --out "$out/eos" --json

MLX_ATOMISTIC_DEVICE=gpu uv run --locked python scripts/run_bounded_process.py \
  --max-bytes 40000000000 --timeout-seconds 1800 --trace-out "$out/force/memory.json" \
  -- .venv/bin/python -m mlx_atomistic.benchmarks.dft_mgo_q10_forces \
  --manifest "$manifest" --out "$out/force/report.json"
```

### Why the displaced cell has a net force

`current-verified` on the two-atom Mg-q10/O-q6 cell on 2026-12-19. Five cold
full-mesh SCFs used the same Mg offset of +0.05 bohr and independent ±0.01
bohr x displacements of each ion. The signed x components below are in
Ha/bohr. The bottom row sums the two ions. A passing component derivative
can coexist with a grid-dependent total energy.

| Ion | Local GTH | Nonlocal GTH | Ion Ewald | Analytic | Energy difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mg | +0.11907445 | −0.02376351 | −0.09683538 | −0.00152444 | −0.00149037 |
| O | −0.09684972 | +0.00501761 | +0.09683538 | +0.00500327 | +0.00504727 |
| Sum | +0.02222472 | −0.01874589 | 0 | +0.00347883 | +0.00355690 |

The absolute component errors were `3.407e-5` and `4.400e-5`, both below
`1e-4`. Subtracting a mean force would hide the translation dependence.
The full force gate remains open.

`project-derived` independent check. A NumPy float64 calculation translated
the **same Fourier series** of the converged density along x, rebuilt its
Cartesian gradient and differenced the PBE-PW92 energy at ±1e-5 bohr.
The continuous integral is translation invariant. Sampling the nonlinear
functional on the native grid gives a derivative that accounts for the
analytic net force to within `5.1e-6 Ha/bohr`. The gradient part of exchange
alone contributed `+0.00393330 Ha/bohr`. This isolates a grid integration
error without changing the kinetic cutoff, ion potentials or SCF solution.

| FFT grid | −dEₓ꜀/dx at saved geometry (Ha/bohr) | Largest magnitude over four sampled shifts (Ha/bohr) |
| --- | ---: | ---: |
| 36³ | +0.00348390 | 0.00348390 |
| 48³ | +0.00086850 | 0.00086850 |
| 60³ | +0.00026689 | 0.00059726 |
| 72³ | +0.00005289 | 0.00018542 |
| 96³ | −0.00001624 | 0.00007638 |

The additional shifts were 0, 0.0125, 0.025 and 0.05 bohr. The 72³ result
illustrates the risk of checking only one phase. This fixed-density probe
does not certify a self-consistent 96³ profile.

### Why the equation of state oscillates

`project-derived` cold reduced-mesh study. The primitive cell, 4³
Gamma-centered sampling, PBE-PW92, eight occupied bands and numerical
tolerances stayed fixed. All fits use the unmodified seven energies.
The last column compares the residuals of energy and fractional plane-wave
count error after removing a separate quadratic trend in volume from each.
Counts were enumerated over the eight FCC k-point orbits, checked against
the actual coefficient payload and weighted by multiplicity.

| Cutoff | Grid | Birch–Murnaghan RMS (meV/atom) | Δ (meV/atom) | B₀′ relative error | Correlation |
| --- | --- | ---: | ---: | ---: | ---: |
| 40 Ha | 36³ | 56.497 | 70.255 | 100% | −0.999296 |
| 40 Ha | 48³ | 56.494 | 70.245 | 100% | −0.999297 |
| 50 Ha | 48³ | 41.272 | 38.490 | 144.44% | −0.999024 |

Increasing the grid alone moved Δ by only 0.010 meV/atom. Increasing the
cutoff changed the energy at volume 4 relative to the center from −139.25
to +20.56 meV/atom. The fitted B₀′ hit the lower or upper bound in all
three cases. Each curve fails the 3 meV/atom and 15% gates.

A causal control held the integer G indices fixed by scaling the cutoff as
`40 × (a₃/a)²` Ha at each lattice constant. Each of the seven cold 36³ SCFs
passed and stored 798,208 bytes of coefficients. With the same quadratic
detrending, the energy RMS fell from 55.899 to 0.158 meV/atom. This isolates
the jumps in basis membership as the dominant source of oscillations. The
cutoff ranges from 41.685 to 38.476 Ha. Its strain dependence changes the
pressure derivative, so this control cannot qualify an EOS.

#### Precision at higher cutoffs

`current-verified` on Metal. The remaining curves stopped at the first SCF
failure. Each reached 80 iterations with density and energy within tolerance.
The direct orbital residual exceeded the unchanged `2e-6` limit.
No fit includes any of these points.

| Cutoff | Grid | First failed volume index | Direct residual |
| --- | --- | ---: | ---: |
| 60 Ha | 48³ | 5, after 3 and 4 passed | 5.248e-6 |
| 80 Ha | 48³ | 3 | 3.823e-6 |
| 100 Ha | 60³ | 3 | 5.578e-6 |

`project-derived` frozen-operator check at Γ. For each device, rebuild
the potential from the saved density and take the runtime kinetic energies,
projectors and couplings as given. Form the Hermitian matrix explicitly
in complex128 and diagonalize for the eight occupied bands. Its largest
residual was below `6e-13`. Round the eigenpairs once and evaluate them
against the same matrix, then apply the MLX operator. Each column below
is a maximum norm over the eight bands in atomic units. Term errors
compare actions on identical rounded orbitals.

| Point and device | Rounded residual | MLX residual | Local + kinetic error | Nonlocal error |
| --- | ---: | ---: | ---: | ---: |
| 60 Ha v5 CPU | 2.67e-7 | 6.82e-6 | 7.02e-7 | 6.68e-6 |
| 60 Ha v5 Metal | 2.75e-7 | 3.19e-6 | 3.04e-6 | 8.34e-7 |
| 80 Ha v3 Metal | 3.03e-7 | 3.48e-6 | 3.42e-6 | 8.82e-7 |

One application can exceed the gate even on rounded dense eigenvectors.
The largest term differs by backend. This measures a precision limit for
these applications and does not identify a universal float32 floor, the
worst SCF lane or a converged cutoff. No registered profile, force, fit
energy or tolerance was adjusted. MgO q10 remains rejected.

#### Deconfounding grid and cutoff at 120 and 160 Ha

`project-derived` CPU `complex128` control at git base `824e991`. Earlier
probes moved from `120 Ha / 72³` to `160 Ha / 80³` in one step. Adding
the matched `120 Ha / 80³` control separates the FFT-grid change from
the plane-wave cutoff change using identical cold uniform-density starts,
eight explicit k-point orbits and locked tolerances. All nine runs passed
fail-closed verification in `scripts/compare_mgo_120g80_control.py`
(`verification_passed = true`, `converged = true`, `all_finite = true`,
`non_aliasing_ok = true`, `density_conv_ok = true`, `plateau_passed = true`,
raw electron error `<= 6.40e-14`, orthonormality error `<= 7.48e-14` and
orbital residual `<= 2.00e-6`). Archive checksums matched
`results/archive-a6f1022/SHA256SUMS`, and control `source-hashes.txt`
matched `workload-v2/manifest.json` and
`scripts/diagnose_mgo_operator_isolation.py`.

Each relative energy below uses its own `v3` energy as zero. Peak
bounded memory is the largest `bounded_process_peak_physical_bytes`
across `v3`, `v4` and `v5`, and wall time sums the three sequential runs.
The ACWF all-electron PBE reference curvature is `+1.730729 meV/atom` at
`v4 − v3` and `+6.698226 meV/atom` at `v5 − v3` (2 atoms per primitive
cell, computed from `mgo_eos_references.json`).

| Cutoff / grid | E(v3) (Ha) | v4 − v3 (meV/atom) | v5 − v3 (meV/atom) | SCF iters (v3/v4/v5) | Peak bounded (GB) | Total wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 Ha / 72³ | −79.015607168994 | −4.544132 | −11.900183 | 20 / 32 / 78 | 1.195 | 211.31 |
| 120 Ha / 80³ | −79.015595918358 | −4.532264 | −11.875538 | 21 / 23 / 47 | 1.482 | 314.20 |
| 160 Ha / 80³ | −79.298274044195 | +2.688675 | +3.237668 | 40 / 20 / 21 | 1.506 | 244.37 |

Isolated shifts decompose with zero additivity residual (`0.0 meV/atom`
on `E(v3)`, `v4 − v3` and `v5 − v3`):

| Transition | E(v3) shift (meV/atom) | v4 − v3 shift (meV/atom) | v5 − v3 shift (meV/atom) | Share of v4−v3 / v5−v3 |
| --- | ---: | ---: | ---: | ---: |
| Grid-only (120/72³ to 120/80³) | +0.153073 | +0.011868 | +0.024645 | 0.16% / 0.16% |
| Cutoff-only (120/80³ to 160/80³) | −3846.031833 | +7.220939 | +15.113206 | 99.84% / 99.84% |
| Confounded total (120/72³ to 160/80³) | −3845.878760 | +7.232807 | +15.137852 | 100.00% / 100.00% |

The `2 meV/atom` figure used in planning is strictly a resource
heuristic and not a locked scientific gate. Single-point `E(v3)` offsets
are never compared against the locked `3 meV/atom` fitted
Birch-Murnaghan Δ gate. No 200 Ha run and no seven-point EOS campaign
were launched.

Two companion `project-derived` frozen-operator checks at `60 Ha v5`
narrow the Metal precision picture at `a6f1022`:

- In `results/mgo-tf32-ab-a6f1022/`, disabling versus enabling TF32 at Γ
  (lane 0) produced bit-for-bit identical residuals and term errors
  (max MLX residual `3.19e-6`, local plus kinetic error `3.04e-6`,
  nonlocal error `8.34e-7`), ruling out TF32 at that probe point.
- In `results/mgo-metal-all8-a6f1022/`, the all-8-lane one-term
  replacement probe recorded a worst full Metal residual of `3.46e-6`
  at lane 7. Replacing only nonlocal with `complex128` (`gpuLK+exNL`)
  left 0 of 8 lanes below `2e-6` (`3.02e-6` to `3.12e-6`). Replacing
  only local plus kinetic with `complex128` (`exLK+gpuNL`) brought 8 of
  8 lanes below `2e-6` (`5.59e-7` to `1.92e-6`), with a thin margin at
  lane 3 (`1.92e-6`).

Phase 7 remains blocked in `dft_gth_transferability`
(`production_envelope_verified = false`). The failing locked metrics
remain `rocksalt-mgo-q2-q6` bulk derivative relative error (`0.1689` vs
`0.15`) and total force (`0.0002246` vs `0.0001 Ha/bohr`), both q10
candidates remain not admitted, and all five matrix cases still lack
complete v2 calculation and runtime fingerprints. Any future q10
admission also still requires a matched full-versus-reduced oracle and
resolution of PBE grid translation error (`~96³` or finer for sub-`1e-4
Ha/bohr` net force).

To reproduce the comparison report on CPU:

```bash
MLX_ATOMISTIC_DEVICE=cpu uv run --no-sync python scripts/compare_mgo_120g80_control.py \
  --archive-dir results/archive-a6f1022/mgo-iso-cutoff-probe-a6f1022 \
  --control-dir results/mgo-120g80-control-824e991 \
  --json
```

### Cold-start Metal precision check at 60 Ha

`current-verified` On 25 December 2026, the public `run_periodic_scf` path
with `hpsi_precision="compensated"` converged from a uniform density at
q10 volume index 5 (60 Ha, 48³ grid, eight explicit k-points). The runtime
fingerprint was `4a9b110092225496691e7eb1b510a21e2ca8beb3372be86ea0b74f196a451ce2`.
All 408 observed Hamiltonian applications used Metal. The method uses
compensated direct Fourier sums for the local potential, 32-term blocks
for nonlocal projector overlaps and a tighter inner Davidson tolerance
of `1.45e-6`. The outer orbital limit stays at `2e-6`. The standalone
process caps the trial at 22 iterations and leaves runtime defaults intact.

The cold solve took 16 SCF iterations. The maximum reported orbital
residual was `1.4472e-6` or less. Reapplying the final input Hamiltonian
to the returned orbitals with NumPy complex128 gave a maximum of
`1.6096e-6` or less across all 64 eigenpairs. This check tests arithmetic
on the same rounded operator inputs. It does not establish cutoff
convergence, forces, transferability or production speed. The original
rejection remains in the matrix. Keep this as a regression case unless
a production workload needs the high-cutoff path.

Run in a separate process on Metal. The script prints one JSON report
and saves no density, orbitals or checkpoints.

```bash
MLX_ATOMISTIC_DEVICE=gpu uv run --locked python scripts/diagnose_mgo_metal_precision.py \
  --manifest results/dft-mgo-transferability/workload-v2/manifest.json
```

### Repeating the diagnostics

`source` inputs use the q10 workload fingerprint above and DFT runtime
`ede35a8b51b319b0089668f72e31359ce20f4cd67e58579dddd9b87474773bf3`.
The local run directory is `results/science-c361d1e/`. It contains the
five-point stencil in `q40g36/`, the repeated center in `center40/`,
`xc-translation.json`, the raw curves in `study/` and the basis control
in `control/`. The saved displaced density SHA-256 is
`368f8adda7ceae4955c2df90435c87e4155ee6789d616725942c54f64f70d965`.

Run these diagnostics serially. Use fresh output paths. The study command
stops at the first failed point and returns a nonzero exit code for that
curve. Run the shell analysis only on complete, constant-cutoff curves.

```bash
manifest=results/dft-mgo-transferability/workload-v2/manifest.json
out=results/mgo-q10-diagnostics
mkdir -p "$out/force"
run_bounded_mgo() {
  trace="$1"
  shift
  MLX_ATOMISTIC_DEVICE=gpu uv run --locked python scripts/run_bounded_process.py \
    --max-bytes 40000000000 --timeout-seconds 1800 --trace-out "$trace" \
    -- .venv/bin/python "$@"
}
run_bounded_mgo "$out/force/memory.json" -m mlx_atomistic.benchmarks.dft_mgo_q10_forces \
  --manifest "$manifest" --out "$out/force/report.json" --both-x --save-density
a=4.019683837890625
uv run --locked python scripts/diagnose_pbe_translation.py \
  --density "$out/force/density.npy" --cell-bohr 0 "$a" "$a" "$a" 0 "$a" "$a" "$a" 0 \
  --grids 36 48 60 72 96 --shifts-bohr 0 0.0125 0.025 0.05
for spec in 40:36 40:48 50:48 60:48 80:48 100:60; do
  run_bounded_mgo "$out/$spec.json" scripts/run_mgo_q10_cutoff_study.py \
    --manifest "$manifest" --out "$out" --cutoff "${spec%:*}" --grid "${spec#*:}"
done
run_bounded_mgo "$out/held.json" scripts/run_mgo_q10_cutoff_study.py \
  --manifest "$manifest" --out "$out" --cutoff 40 --grid 36 --hold-shells
uv run --locked python scripts/diagnose_mgo_basis_shells.py \
  "$out/diagnostic-primitive-c40-k4-grid36"
run_bounded_mgo "$out/operator.json" scripts/diagnose_mgo_frozen_operator.py \
  --manifest "$manifest" --point "$out/diagnostic-primitive-c60-k4-grid48/v5/report.json" \
  --device gpu --lane 0
```

### Other transferability checks

The primitive geometry and reciprocal-basis transform remain valid. A future
MgO candidate may use a v2 point-group mesh only after a matched full-versus-
reduced SCF oracle passes. The current Fe q16 oracle now passes: the reduced and
full free energies differ by `4.0505e-6 Ha/atom`, and their moments differ by
`0.002563` Bohr magnetons per atom, below the locked `5e-5 Ha/atom` and `0.02`
gates. The full-mesh moment is `2.33818`, close to the published `2.33` context.
The row remains project-derived because its older cutoff, k-point, and magnetic-
ordering evidence has not yet been regenerated with complete v2 calculation
and runtime identities.

A separate historical-frozen screen evaluated the CP2K 2026.1 UZH PBE
Mg-q2/O-q6 resources, which CP2K recommends as a matched UZH protocol for new
GPW inputs. The source-bound local workload fingerprint was
`7990b1e9302d23dfab55059dac0242f80418c31bae406bb4f7627cbc9aba492b`.
At the established 70 Ha and 6-by-6-by-6 conventional-cell representation,
point-group reconstruction reproduced the matched full central energy within
`6.90e-10 Ha/cell` and reduced wall from `105.081` to `8.840 s`. The seven-point
curve gave `a₀ = 4.252650 Å`, `B₀ = 146.708 GPa`, `B₀′ = 3.35102`, and Δ
`0.461 meV/atom`. Its bulk-derivative relative error was `18.09%`, above the
unchanged `15%` gate and worse than the standard q2 result. The UZH candidate
is therefore rejected, and its force ladder was not run.

The matching UZH Mg-q10/O-q6 primitive central feasibility point was also
rejected before a full-mesh oracle. It reached 80 SCF iterations in `39.286 s`
with a `5.4187e-6` direct orbital residual, above the unchanged `2e-6` gate.
Its density and energy criteria passed, so neither a full mesh nor an EOS curve
was run. This closes the prepared UZH q10 candidate without weakening the
eigensolver requirement.
