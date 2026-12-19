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
changed sharply with the plane-wave cutoff. A cutoff convergence study
is needed before selecting a new profile.

`current-verified` force diagnostic at `46690fe`. With Mg displaced by
`0.05 bohr` along x at volume index 3, three cold full-mesh calculations
gave an analytic Mg-x force of `−0.00152444 Ha/bohr` and a centered
finite difference of `−0.00149037 Ha/bohr` at ±0.01 bohr. The absolute
error of `3.407e-5 Ha/bohr` passed the `1e-4` component limit. The
analytic forces summed to `+0.003479 Ha/bohr` along x. This imbalance
needs investigation. The single-component check leaves full force
validation open.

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
