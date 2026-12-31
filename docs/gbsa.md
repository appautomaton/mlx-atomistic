# GB-OBC implicit solvent

`GBSAForcePotential` evaluates OBC2 polar solvation and the ACE surface-area
term. Each atom contributes to the Born radius of every other atom. A
neighbor list or an explicit `pairs` argument cannot truncate this model.
For a supplied periodic cell the term uses minimum-image distances.

```python
import mlx.core as mx
from mlx_atomistic.gbsa import GBSAForcePotential

term = GBSAForcePotential(
    charges=[0.4, -0.7, 0.3],
    radius=[1.7, 1.55, 1.5],
    scale=[0.72, 0.79, 0.85],
    tile_size=2,
)
positions = mx.array([[0.0, 0.0, 0.0], [1.8, 0.2, 0.1], [0.4, 2.0, -0.2]])
energy, forces = term.energy_forces(positions)
mx.eval(energy, forces)
```

Supply coordinates and radii in angstroms, charges in elementary charges
and dimensionless scale factors. MLX uses float32. Energies are in kJ/mol
and forces are in kJ/mol per angstrom.

## Choosing a tile size

The default `tile_size=256` bounds both dimensions of each pair block.
The example uses two atoms per side to show how a final partial block
works. Smaller blocks reduce peak scratch space and require more
evaluations. The reduction order can change the last digits of a result.

For `N` atoms and block width `T`, work scales as `O(N²)` and live MLX
workspace as `O(N + T²)`. The constructor retains only charge, radius and
scale vectors. Before evaluating any block the runtime checks the shared
memory budget for the atom vectors, tile intermediates and local derivative
graph. A skew cell requires additional space for its image search.

The first pass sums both directed descreening contributions for each
distinct pair. The second pass computes the polar pair energy, direct
forces and energy derivatives with respect to both Born radii. The
atomic self-energy and ACE terms also contribute to the radius derivatives.
The last pass recomputes each descreening block to propagate those
derivatives to the coordinates. MLX evaluates the updated accumulators
before advancing to the next block.

## Differentiating the energy

Use `energy_forces` for MD. For a scalar calculation use `potential_energy`
or `ace_surface_area_energy`. Both scalar methods compute the derivatives
alongside the energy so an outer MLX transform can use the saved position
and cell gradients without retaining the pair graph. They support
first-order `mx.grad`, `mx.value_and_grad` and `mx.jvp`. A second derivative
raises `NotImplementedError`. The memory bound covers eager force evaluation
and these first derivatives of the scalar APIs. Differentiating the force
output and compiling the evaluator are outside this contract.

## Validation

The source tests in `tests/test_gbsa.py` check the isolated-atom, distant-ion
and overlapping-sphere limits and compare forces with finite differences.
`tests/test_gbsa_tiles.py` checks a dense pair reduction, partial and
diagonal blocks, skew-cell derivatives, memory refusal and peak allocation
at fixed tile size. Its opt-in Metal test compares the device force and both
directions of differentiation with a dense CPU calculation.
