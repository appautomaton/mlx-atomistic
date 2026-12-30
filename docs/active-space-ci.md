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

from mlx_atomistic.qc import MolecularSystem, RHFConfig, build_ri_integrals, run_rhf
from mlx_atomistic.qc.active_space import (
    build_ri_active_space,
    run_active_space_ci,
    run_selected_ci,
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
from mlx_atomistic.qc.active_space import ActiveSpaceHamiltonian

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
  `coefficients[i]`. Bit p names column p in the active list. Creation
  operators are ordered by ascending active index, all alpha before beta.
  Each string list is in ascending integer order, with beta varying fastest.
- `rdm1` and `rdm2` are spin-summed over the **active electrons**. They
  describe the variational state. The energy and residual can be checked
  without rebuilding the determinant matrix.

```python
c = np.zeros(h.dimension)
c[state.determinant_indices] = state.coefficients
residual = h.apply(c) - state.total_energy * c
energy = (
    h.constant_energy
    + np.sum(h.one_body * state.rdm1)
    + 0.5 * np.sum(h.two_body * state.rdm2)
)
np.testing.assert_allclose(energy, state.total_energy, rtol=0, atol=1e-10)
print(np.linalg.norm(residual), state.full_residual_norm)
```

The Hamiltonian uses sparse alpha and beta one-electron links on both
sides of the orbital-pair integral contraction. The same intermediates
give the two densities. The real symmetric Davidson solver diagonalizes
spaces of at most 64 determinants directly. Larger spaces use iterative
operator applications. A fresh residual must meet `residual_tol` in the
solved space. An unconverged solve raises an exception.

## Interpret selected CI

Selection starts at the smallest diagonal. Each solve doubles the space
up to the requested cap. An external diagonal at or below the variational
energy plus 1e−10 Ha takes priority. Otherwise rank by the magnitude of
the Epstein–Nesbet term `|<a|H|ψ>|² / (E − H_aa)`. Ties use diagonal then
determinant index. The sum is withheld if any unsafe denominator remains.
A cap covering the entire spin sector invokes full CI.

Check both `residual_norm` in the selected space and `full_residual_norm`
including the discarded determinants. A small projected residual can coexist
with a poor expansion. Selection fixes spin projection but can mix total
spins. Inspect `spin_squared` even if the energy appears stable. Degenerate
roots and nearly tied configurations can depend on the supplied orbital
basis and floating-point ordering.

A local CPU check used N₂ in STO-3G with def2-SVP-JKFIT and all 14 electrons
in 10 spatial orbitals. Full CI agreed with independent PySCF 2.15.1 FCI on
the same fitted integrals at both distances to within 1e−9 Ha. A fixed
128-determinant selection illustrates the limitation of convergence inside
a subspace.

| Distance (bohr) | Full energy (Ha) | Selected energy (Ha) | Selected + PT2 (Ha) | Selected ⟨S²⟩ | Squared overlap with full CI |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2.1 | −107.660106 | −107.658702 | −107.660116 | 0.00049 | 0.99961 |
| 3.7 | −107.459344 | −107.456570 | −107.457946 | 0.24337 | 0.95825 |

Both projected residuals were below 1e−9 Ha. At 3.7 bohr the full residual
was 0.0522 Ha and the full solution was a singlet. The selected result
is unsuitable as a spin-pure substitute at that geometry. This check
isolates the CI solver at given integrals. It does not test basis or
density-fitting error.

## Limits and verification

The full sector size D is `comb(n, n_alpha) * comb(n, n_beta)`. Both paths
require n ≤ 16, D ≤ 65,536 and n²D ≤ 8,000,000. The selected reference
scans the same external sector and uses the same full-space action. Its
determinant cap reduces the variational space without promising lower wall
time or eliminating full-space storage. Shared memory admission can refuse
a calculation below these limits.

The [focused tests](../tests/test_qc_active_space.py) include a direct
occupation-space calculation, hidden external weight, imperfect spin,
frozen-core bookkeeping, denominator refusal and a separate opt-in
[reference comparison](testing.md) on H₂ and N₂. The solver provides one
state per sector and no gradients, state tracking or orbital optimization.
