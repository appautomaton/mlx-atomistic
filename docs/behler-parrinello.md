# Local angular descriptors for Behler-Parrinello models

`source` Pass a [compact neighbor list](./validation-and-performance.md#try-a-differentiable-active-region)
to `MLIPForceTerm` to evaluate the radial and angular descriptors of
`BehlerParrinelloMLP` on each atom's candidate neighbors. The following
example uses random weights to illustrate the interface.

```python
import mlx.core as mx
from mlx_atomistic.core import Cell
from mlx_atomistic.mlip import MLIPForceTerm
from mlx_atomistic.mlip_train import BehlerParrinelloConfig, BehlerParrinelloMLP
from mlx_atomistic.neighbors import NeighborListManager

cell = Cell.cubic(16.0)
x = mx.array([[0.2, 0, 0], [15.4, 0, 0], [0.4, 0.9, 0], [8.0, 8.0, 8.0]])
model = BehlerParrinelloMLP(BehlerParrinelloConfig((1, 8), cutoff=3.0), seed=7)
term = MLIPForceTerm(model, [8, 1, 1, 8], cutoff=3.0)
manager = NeighborListManager(cell, cutoff=3.0, skin=0.5)
pairs = manager.update(x).pairs
energy, forces = term.energy_forces(x, cell, pairs)
inspection = model.inspect(term.graph(x, cell, pairs))
```

## Reuse candidate indices

`source` Call `manager.update(x)` for each new geometry. Treat the returned
pair table and the graph's edge indices as immutable. A rebuild must supply a
new array, even when the number of pairs stays the same. Hand-built tables
must contain every required candidate exactly once with `i < j`. The physical
cutoff must cover the model cutoff before adding the skin.

`source` **Compatibility change.** For `MLIPEnsemble` and
`MLIPForceTerm(periodic=False)`, `uses_neighbor_list` changed from `False` to
`None`. Both still run without a manager. Both now expose the term cutoff as
`required_neighbor_cutoff`. MD rejects shorter lists and recomputes these
forces after a list rebuild.

`source` On a new compact table, the force term prepares the active region's
directed indices before taking coordinate derivatives. The model reads the
integer topology on the host and caches one generation. It groups centers by
candidate count and sorts each row by destination. Every step uses the current
MLX edge vectors, periodic images and cutoff mask. Skin candidates can enter
or leave the physical cutoff without rebuilding the rows. An isolated center
has zero descriptors and still passes through its species network.

`project-derived` A center with degree `d` uses fewer than `2d` slots in its
group. The angular work therefore scales with the sum of squared candidate
degrees. Dense neighborhoods can still require cubic work. Complete graphs,
isolated calculations without a candidate table and graphs outside the
model's current prepared generation use the dense calculation. For fixed
candidate compilation, build the graph once before tracing and compile again
when the candidate array changes.

## Ensemble energy and forces

`source` Use `MLIPEnsemble.energy_forces` for the float32 mean energy and
forces. MD steps that request only forces skip the energy reduction. Use
`predict` to inspect individual members, the NumPy float64 energy mean and
uncertainty estimates. Preparing new candidate indices still reads integer
topology on the host. Subsequent steps reuse the table.

`source` Read `ensemble.energy_mean_route` on the current MLX device to see
how MD reduces member energies.

| Route | When it runs | Reduction |
| --- | --- | --- |
| `cpu_fp64` | CPU | MLX adds each reference in float64, averages and returns float32. Dense MD can compile. |
| `metal_compensated` | Metal, up to 4,096 members with identical reference totals of magnitude at most 2²⁴ in the model's energy units | MLX averages the interactions with compensated FP32 addition and adds the shared offset in two parts. |
| `cpu_fp64_fallback` | Other Metal cases | The MLX CPU stream reduces the small energy array in float64. Model evaluation and forces stay on Metal. |

`source` Both Metal routes use eager execution. Neither requests the member
energy array in Python. The CPU fallback introduces a stream dependency.
Reduction order and model compilation can change rounding, especially near
cancellation. The compensated sum can retain a small contribution lost by
an ordered float64 sum. It does not guarantee exact summation across arbitrary
exponent ranges. Metal can flush subnormal FP32 values to zero.
See the [ensemble checks](../tests/test_bp_ensemble.py) for cancellation,
overflow and nonfinite inputs.

## Training and inspection

`source` For angular models with more than 64 atoms, descriptor fitting,
`train_mlip`, `evaluate_mlip` and `model.inspect(positions, atomic_numbers)`
screen the fixed input coordinates before evaluating angles. This uses a
quadratic pair table and reads the maximum degree once per batch. The batch
retains all neighbors up to that width. A fully connected center selects the
dense path. The neighbor membership stays fixed while MLX differentiates
displacements for the energy and force loss. A new minibatch gets new rows.
The general differentiable `interaction_energies_batch` interface uses dense
geometry because its coordinates can be traced inputs.

`source` [The local descriptor tests](../tests/test_bp_local.py) compare
compact and dense energies, forces and parameter gradients. They also count
angular inputs for uneven neighborhoods and check the route on Metal with
`--run-gpu`. The counts measure tensor shapes and do not predict elapsed time.
