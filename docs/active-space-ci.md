# Fixed-orbital configuration interaction

Use the CPU float64 solver to check when more than one determinant contributes
to a molecular ground state. Full CI here means all determinants in a declared
set of orthonormal orbitals at fixed alpha and beta counts. It keeps the
orbitals, inactive occupations and supplied integrals fixed.

## Stretch H₂

This example uses the same SCF fitting factors throughout each calculation.
Run it through the [shared launcher](runtime-boundaries.md#shared-compute-budget)
with `MLX_ATOMISTIC_DEVICE=cpu`.

```python
import numpy as np

from mlx_atomistic.qc import (
    MolecularSystem, RHFConfig, build_ri_active_space, build_ri_integrals,
    run_active_space_ci, run_rhf, run_selected_ci,
)

for distance in (1.4, 3.7, 6.0):
    system = MolecularSystem.from_positions(
        ["H", "H"], [[0, 0, 0], [0, 0, distance]], unit="bohr"
    )
    ri = build_ri_integrals(
        system, "sto-3g", aux_basis="def2-svp-jkfit", eri_backend="cpu", eri_precision="fp64"
    )
    rhf = run_rhf(ri, config=RHFConfig(backend="cpu"))
    h = build_ri_active_space(rhf, ri)
    state = run_active_space_ci(h)
    occupations = np.linalg.eigvalsh(state.rdm1)[::-1]
    print(distance, state.total_energy, state.spin_squared, occupations)
```

The two natural occupations sum to two. As this bond stretches they approach
one each. Compare occupations and spin as well as energy. Distinct geometries
generally have different orbitals, so a dot product of their raw determinant
coefficients is not a state overlap.

## Choose orbitals and integrals

`build_ri_active_space(rhf, ri, frozen_orbitals=(0,), active_orbitals=(1, 2, 3))`
is an example partition for a reference with two doubly occupied orbitals
and at least four MO columns. It gives two active electrons in three orbitals.
Use original zero-based RHF columns. Each occupied orbital must appear exactly
once, either active or frozen. Unlisted virtuals stay empty. Omitting the
active list includes every unfrozen MO in its original order. The default
freezes none.

The builder checks the reference identity, overlap, electron count, orbital
orthonormality, occupied density, rebuilt Fock matrix and total energy. It
requires converged nonpolarizable RHF and FP64 SCF factors. It uses
`ri.b_tensor`, even if the container has a separate MP2 fit. Retain the
original integral container. Reference checks cannot detect every alteration
to a virtual-only integral or certify RHF stability.

For frozen occupied columns i, the one-electron matrix gains the sum of
`2(pq|ii) − (pi|iq)`. The constant includes nuclear repulsion and the
closed-shell energy of the frozen orbitals. The RI construction works in
auxiliary blocks without a four-index AO tensor.

To supply an independent Hamiltonian, use real NumPy arrays in Hartree.

```python
from mlx_atomistic.qc import ActiveSpaceHamiltonian

model = ActiveSpaceHamiltonian(
    one_body=np.array([[0.0, 0.2], [0.2, 1.0]]),
    two_body=np.zeros((2, 2, 2, 2)),
    n_alpha=1,
    n_beta=0,
)
selected = run_selected_ci(model, max_determinants=1)
print(selected.total_energy, selected.pt2_correction, selected.corrected_energy)
```

Here the one-determinant variational energy is zero, the correction is
−0.04 Ha and the full result is about −0.03852 Ha. The corrected estimate
can lie below the exact energy. Supply a symmetric matrix and eightfold
symmetric chemists' integrals `two_body[p,q,r,s] = (pq|rs)`. Include frozen
contributions yourself and pass any `constant_energy` once. Orbital labels
on this constructor only name the supplied basis.

## Read a state

- `determinants[i]` gives the alpha and beta occupation masks for
  `coefficients[i]`. Bit p names column p in the active list, regardless of
  its original MO label. Creation operators are ordered by ascending
  active index, all alpha before beta. States are sorted by alpha mask,
  then by beta mask. The first coefficient of largest magnitude is positive.
- `determinant_indices` contains the corresponding zero-based ranks in
  the full sector. The selected solver computes these ranks only for
  retained masks.
- `rdm1` and `rdm2` are spin-summed densities of the active electrons
  in the variational state. The second-order estimate does not enter
  these densities, the spin or the residual.

For the one-electron example above, check the projected residual without
allocating a full vector. The supplied masks can be in any order as long
as the coefficients follow the same order.

```python
action = model.apply_selected(
    selected.coefficients, determinants=selected.determinants
)
projected = action - selected.total_energy * selected.coefficients
np.testing.assert_allclose(
    np.linalg.norm(projected), selected.residual_norm, rtol=0, atol=1e-10
)
energy = (
    model.constant_energy
    + np.sum(model.one_body * selected.rdm1)
    + 0.5 * np.sum(model.two_body * selected.rdm2)
)
np.testing.assert_allclose(energy, selected.total_energy, rtol=0, atol=1e-10)
print(selected.residual_norm, selected.full_residual_norm)  # 0.0, 0.2
```

Full CI uses sparse one-electron spin-string links and dense orbital-pair
contractions. Selected CI builds a sparse projected matrix from Slater–Condon
single and double excitations. Each solve reuses that matrix. The public
`apply_selected` builds links afresh for a single product. Both solvers use
direct diagonalization for up to 64 retained configurations and Davidson
iteration for larger spaces. Each checks a fresh residual against
`residual_tol` in the space it solved. An unconverged solve raises an error.

## Choose the initial determinants

By default, `run_selected_ci` occupies the first `n_alpha` and `n_beta`
**active columns** of each spin. If you reorder columns or want to include
different symmetry sectors, supply distinct (alpha, beta) mask pairs in
`initial_determinants`. A bit set to one means occupied. For example, with
two alpha electrons and one beta electron, `(0b101, 0b001)` occupies alpha
orbitals 0 and 2 and beta orbital 0. To solve on an exact list, set the cap
equal to the number of supplied pairs.

Each round adds at most the current number of determinants. Growth stops at
the cap or when no nonzero links leave the retained space. A cap covering the
entire sector instead requests full CI and is subject to its size limits.

**Change from 0.1.0.** The original selected solver started from the global
diagonal minimum and ranked all other determinants. The current solver
examines only direct neighbors of the retained set. It can choose a different
expansion even from the same seed. An isolated determinant can have zero
residual and a lower state in a disconnected sector. Check the physics of
your seed, vary it when appropriate, and use the small exact solver as a
control where possible.

## Interpret the external correction

For each external determinant a the solver first sums the signed contributions
`H[a,i] * c[i]` from all retained determinants i. Call this sum `r[a]`.
The complete residual norm combines the projected residual and all these
external components. This is exact up to roundoff because a one- and
two-body Hamiltonian has no other matrix elements. The densities contract
matching hole configurations after removing one or two electrons, so all
intermediate configurations contribute even for a truncated expansion.

The external set consists of determinants with at least one nonzero link.
`connected_external_count` and `min_external_gap` describe this set alone.
A diagonal gap `H[a,a] - E` at or below 1e−10 Ha takes priority in selection.
Any such denominator withholds the entire Epstein–Nesbet estimate, even
if signed contributions cancel. Otherwise the solver ranks by
`abs(r[a])**2 / (H[a,a] - E)`. Ties use the diagonal then the determinant
index. Near ties can change the selected list with small differences in
orbitals or floating-point ordering. To compare solvers at a fixed truncation,
reuse the same mask list.

The correction is minus the sum of these terms, or zero for an empty set.
This gives no bound on the energy error and no test for disconnected
intruders. Selection fixes spin projection but can mix total spins.

## A sector too large for full CI

This noninteracting control has 165,636,900 determinants. Only orbitals 7
and 8 mix, so the connected set closes at four configurations. The exact
one-body eigenvalues provide a separate check.

```python
h1 = np.diag(np.arange(16, dtype=float) - 7.5)
h1[7, 8] = h1[8, 7] = 0.2
h16 = ActiveSpaceHamiltonian(h1, np.zeros((16,) * 4), n_alpha=8, n_beta=8)
trial = run_selected_ci(h16, max_determinants=8)
assert len(trial.coefficients) == 4
np.testing.assert_allclose(
    trial.total_energy, 2 * np.linalg.eigvalsh(h1)[:8].sum(), rtol=0, atol=1e-10
)
```

A generic interacting model of the same size need not close at four
determinants. Always read both residuals.

## Molecular control and limits

The small full solver previously agreed with PySCF 2.15.1 on identical
fitted N₂ integrals within 1e−9 Ha at 2.1 and 3.7 bohr. At 3.7 bohr with
STO-3G, def2-SVP-JKFIT and 14 active electrons in 10 orbitals, a CPU check
gave the following results. The 0.1.0 list was held fixed for the second row.

| State | Energy (Ha) | Energy + PT2 (Ha) | ⟨S²⟩ | Full residual (Ha) |
| --- | ---: | ---: | ---: | ---: |
| Full CI, 14,400 determinants | −107.459344 | −107.459344 | 0.00000 | <1e−9 |
| Previous 128 masks, solved again | −107.456570 | −107.457946 | 0.24337 | 0.05223 |
| 128 from the first occupied columns | −107.457843 | −107.458939 | 0.01174 | 0.04920 |

The fixed-list energy agreed with the original projected solve within
1e−10 Ha. Both truncated states met the projected residual tolerance of
1e−9 Ha, while neither reproduced the exact singlet. A comparison at fixed
integrals does not check orbital optimization, basis error or density fitting.

Both solvers accept at most 16 active spatial orbitals. The integrals and
two-particle density require storage proportional to n⁴. Additional limits
depend on the calculation.

- Full CI uses `D = comb(n, n_alpha) * comb(n, n_beta)` and requires
  D ≤ 65,536 and n²D ≤ 8,000,000. Requesting `alpha_strings`, `beta_strings`
  or `apply` builds and retains those full-space tables on demand. Reading
  `dimension` only counts the sector.
- The selected path checks the worst-case neighbor count before allocating.
  For each spin with k electrons there are `k * (n - k)` singles and
  `comb(k, 2) * comb(n - k, 2)` same-spin doubles. Add both spins' counts
  and the product of their single counts for opposite-spin doubles.
  The requested cap times this sum must be at most 2,000,000 links. At
  half filling with 16 orbitals the limit is 345 retained determinants.
  A smaller sector can exceed this cap and still fit full CI. The error
  then names `run_active_space_ci`, which solves that sector exactly.
  The same check applies to the list supplied to `apply_selected`.
- The shared launcher can refuse a smaller calculation. The estimate
  includes link assembly, unique external targets, selection, eigensolver
  work and density contractions. No external terms are dropped to fit.

The [focused tests](../tests/test_qc_active_space.py) cover independent
occupation matrices, a large structural control, disconnected seeds,
signed cancellations and denominator refusal. The optional
[reference checks](testing.md) use H₂ and N₂. Each solve returns one
state. Gradients, state tracking and orbital optimization are outside
this interface.
