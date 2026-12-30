# Hypercontracted RI-CCSD ladder

`run_riccsd_thc` is an experimental alternative to `run_riccsd` for closed-shell
molecules on the CPU. It solves the same equations to the same residual
tolerance and replaces most evaluations of the slowest contraction with a
low-rank approximation. `run_riccsd` stays the default and does not use it.

**There is no general speed recommendation yet.** Four small cases were timed
in one development session. Two ran faster, one took the same time and one ran slower. They
do not show where the approximation starts to pay, and they do not describe
other molecules or whole basis families. Start with `run_riccsd`, and time both on
your own system before choosing this route. Stretched N₂ often
abandoned the approximation and repeated the work with `run_riccsd`.

## Example

```python
from mlx_atomistic.qc import MolecularSystem, build_ri_integrals, load_basis, run_rhf
from mlx_atomistic.qc.ccsd import RICCSDConfig
from mlx_atomistic.qc.ladder_thc import run_riccsd_thc

system = MolecularSystem.from_positions(
    ["O", "H", "H"],
    [[0.0, 0.0, 0.0], [0.0, 1.43, 1.107], [0.0, -1.43, 1.107]],
    unit="bohr",
)
basis = load_basis(system, "def2-tzvp")
integrals = build_ri_integrals(system, basis, aux_basis_mp2="def2-tzvp-ri")
rhf = run_rhf(integrals)

result = run_riccsd_thc(
    rhf, integrals, system=system, basis=basis, config=RICCSDConfig(frozen_core=True)
)
print(result.ccsd.total_energy, result.ccsd.converged)
print(result.ladder)
```

`result.ccsd` is an ordinary `RICCSDResult`. `result.ladder` records the rank, the
fit error, the measured ladder error, the number of approximate and exact
contractions, and whether the calculation fell back to `run_riccsd`.

## How it works

The ladder combines two three-center factors that are dressed by the singles
amplitudes:

```text
Bb[P,a,c] = B_vv[P,a,c] - sum_k t1[k,a] B_ov[P,k,c]
ladder[i,j,a,b] = sum_{P,c,d} Bb[P,a,c] Bb[P,b,d] t2[i,j,c,d]
```

The dressed factor is not symmetric in `a` and `c`. Tensor hypercontraction
writes the undressed factors as sums over grid points `m`:

```text
B[P,p,c] ~ sum_m z[P,m] x[p,m] x[c,m]        p = occupied or virtual
left[a,m] = x[a,m] - sum_k t1[k,a] x[k,m]
```

Dressing then changes only `left`. One fit serves the whole calculation and the
asymmetry is kept exactly. Pivoted Cholesky decomposition picks the points from a
coarse molecular grid, and a least-squares fit gives `z`. The fit adds points until
its relative error reaches `fit_tolerance`, 2% by default.

A 2% fit is not accurate enough by itself. The solver therefore stores the
difference between the exact and approximate ladders and adds it to later
approximate ones. It measures that difference again:

- for the starting amplitudes,
- when the residual falls to the size of the expected error,
- after ten approximate iterations without a check,
- before it declares convergence.

A converged result always has a residual measured with the exact ladder. The
attempt is discarded if the first error exceeds `max_relative_defect`, if a check
finds that the residual has not halved since the previous one, or if the
iterations run out. The function then returns the result of `run_riccsd` and
names the reason in `result.ladder.fallback`. That second calculation can also end
without converging, so check `result.ccsd.converged`.

Nothing else starts a fallback. Invalid inputs, non-finite values and refused
memory raise an error.

## Evidence

Timings are `dev-qualitative` with `calibration_eligible=false`. Float64 on
the CPU of one Apple M5 Max, 30 December 2026, frozen core, default settings and
the matching `-ri` auxiliary basis. Times are medians of two to five runs in
seconds and include the grid and the fit. Other work was not excluded from the
machine. They were taken on the working tree before the first commit, and no
receipt file was kept. Do not derive a threshold from them.

| Molecule and basis | Occupied, virtual | Rank | `run_riccsd` | `run_riccsd_thc` | Iterations | Exact ladders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Water, `def2-tzvp` | 4, 38 | 317 | 0.082 | 0.080 | 13, 20 | 14, 5 |
| Methanol, `def2-tzvp` | 7, 77 | 673 | 1.28 | 0.97 | 15, 18 | 16, 5 |
| Ethanol, `def2-svp` | 10, 59 | 573 | **0.72** | 0.88 | 16, 18 | 17, 6 |
| Ethanol, `def2-tzvp` | 10, 116 | 1,072 | 7.8 | 6.0 | 15, 22 | 16, 4 |

Pairs give `run_riccsd` first. Correlation energies agreed within 3e-10 Hartree.

- **In these runs the contraction gained more than the calculation.** One approximate
  ladder took about 12 ms instead of 64 ms for methanol and 87 ms instead of
  411 ms for ethanol with `def2-tzvp`. The ladder was about 80% of `run_riccsd`
  there. Extra iterations, the fit and the exact checks use up much of the gain.
- **Peak memory was higher.** It rose from 93 to 99 MiB for methanol with
  `def2-tzvp`, counting NumPy allocations.
- **N₂ often falls back.** With `sto-3g` the attempt stalled at bond lengths of 2.1,
  2.6, 3.0 and 3.7 Bohr. With `def2-svp` it converged at 2.1 and 2.6 Bohr and
  stalled at 3.0 and 3.7 Bohr. It stopped after 41 to 61 approximate ladders, and the
  function returned exactly the `run_riccsd` result.
- **Other inputs were tried once each.** Water with diffuse functions, H₂S, water
  with two embedded point charges, and water in the Cartesian `6-31g*` basis all
  converged with five exact ladders. Energies agreed within 1e-10 Hartree.

The [tests](../tests/test_qc_ladder_thc.py) compare the contraction with explicit
four-index integrals, using nonsymmetric dressed factors. They also check the
fit against an independent least-squares solution, every correction against
the full residual, all three fallbacks and the memory forecasts. Non-finite values
placed in any ladder or residual of a water calculation raise an error.

## The contraction alone

`build_thc_ladder_factors` and `contract_thc_ladder` expose the approximation
without any correction. The first takes three-center factors in the orbital basis
and orbital values at candidate points.

- Read `factors.fit_error` first. The fit can stop at
  `max_points_per_orbital` before it reaches the tolerance.
- `factors.ladder_error_bound(t1, t2)` is an upper bound on the error of the result.
  It was about 100 to 200 times the actual error for water with `def2-tzvp`.
- Compare with an exact contraction before using the result for an energy.

## Limits

- Closed-shell RI-CCSD only, in float64 on the CPU. There is no Metal route.
- The cost of the other CCSD terms is unchanged. Only the ladder uses the low-rank
  form, so the method does not have the lower overall scaling of
  [rank-reduced coupled cluster](https://doi.org/10.1063/5.0077770).
- No molecule larger than ethanol and no element heavier than sulfur was tested.
- `max_iterations` applies to the attempt and again to the restart. A failed
  attempt costs more than calling `run_riccsd` directly.
- `include_triples=True` works as in `run_riccsd`. The triples themselves are unchanged.

## Method references

- [Hohenstein, Parrish and Martínez (2012)](https://doi.org/10.1063/1.4732310)
  introduced tensor hypercontraction with density fitting.
- [Parrish and others (2014)](https://doi.org/10.1063/1.4876016) applied a
  least-squares form to coupled cluster singles and doubles.
- [Matthews (2020)](https://doi.org/10.1021/acs.jctc.9b01205) studied how to choose
  the grid and the fit.
- [Datar and Matthews (2024)](https://doi.org/10.1021/acs.jctc.3c00892) treated the
  ladder in equation-of-motion coupled cluster.

The correction by stored differences follows the general idea of defect
correction. Its schedule and limits here are choices of this implementation.
