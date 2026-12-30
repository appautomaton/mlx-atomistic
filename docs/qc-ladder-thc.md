# Hypercontracted RI-CCSD ladder

`run_riccsd_thc` is an experimental alternative to `run_riccsd` for closed-shell
molecules on the CPU. It solves the same equations to the same residual
tolerance and can replace repeated four-virtual contractions with a
low-rank approximation. `run_riccsd` stays the default and does not use it.

**Compare complete solves.** Fitting, correction steps and extra iterations
can outweigh the reduction in exact contractions. The fit also needs
memory for additional factors. In a stretched N₂ regression the approximation
stalls and the solver restarts on the original path. There is no automatic
size threshold.

## Example

```python
from mlx_atomistic.qc import (
    MolecularSystem, RHFConfig, RICCSDConfig, build_ri_integrals, load_basis,
    run_rhf, run_riccsd_thc,
)

system = MolecularSystem.from_positions(
    ["O", "H", "H"],
    [[0.0, 0.0, 0.0], [0.0, 1.43, 1.107], [0.0, -1.43, 1.107]],
    unit="bohr",
)
basis = load_basis(system, "def2-tzvp")
integrals = build_ri_integrals(
    system, basis, aux_basis_mp2="def2-tzvp-ri", eri_backend="cpu", eri_precision="fp64",
)
rhf = run_rhf(integrals, config=RHFConfig(backend="cpu"))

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

## Verification

Compare a small calculation with `run_riccsd` using identical orbital and
auxiliary bases, frozen cores, convergence settings and integrals. Require
both results to converge. Compare the correlation energy and the maximum
residual, then count the exact ladder contractions. Include any restart and
grid setup when assessing the cost of a complete solve.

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
  It can be conservative and cannot certify a converged CCSD state.
- Compare with an exact contraction before using the result for an energy.

## Limits

- Closed-shell RI-CCSD only, in float64 on the CPU. There is no Metal route.
- The cost of the other CCSD terms is unchanged. Only the ladder uses the low-rank
  form, so the method does not have the lower overall scaling of
  [rank-reduced coupled cluster](https://doi.org/10.1063/5.0077770).
- The small regression systems give no performance guarantee for larger molecules.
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
