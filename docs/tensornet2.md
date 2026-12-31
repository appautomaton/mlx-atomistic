# Local neural pairs in TensorNet2

For a nonperiodic structure with many atoms beyond the neural cutoff,
pass `neural_pairs="local"` to `tensornet2_energy`, `tensornet2_energy_forces`
or `AceFFForceTerm`. This works with AceFF-2.0 and AceFF-2-RESP-1. The
default `"dense"` keeps fixed shapes and supports compiled force evaluation.

## Evaluate a molecule

This example uses a [converted AceFF-2.0 package](validation-and-performance.md#run-aceff-20-locally)
and the 32-atom example in the checkout. Coordinates are in angstroms,
energies in eV and forces in eV/Å.

```python
import json
from pathlib import Path

import mlx.core as mx

from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from mlx_atomistic.tensornet2 import (
    AceFFForceTerm,
    TensorNet2Config,
    TensorNet2Weights,
    tensornet2_energy_forces,
)

package = load_mlip_safetensors_package("results/models/aceff_2_0/mlx-fp32")
config = TensorNet2Config.from_mapping(package.config)
weights = TensorNet2Weights.from_state_dict(package.weights, config)

molecule = json.loads(Path("tests/fixtures/mlip/ejm_31.json").read_text())
z = molecule["atomic_numbers"]
x = mx.array(molecule["positions_angstrom"], dtype=mx.float32)
out, forces = tensornet2_energy_forces(
    weights, config, z, x, total_charge=molecule["charge"], neural_pairs="local"
)
mx.eval(out.charges, forces)
print(out.total_energy_f64(), forces.shape)

# Reuse the composition when evaluating new coordinates.
term = AceFFForceTerm(
    weights, config, z, total_charge=molecule["charge"], neural_pairs="local"
)
interaction, forces = term.energy_forces(x)
```

The term returns the FP32 interaction energy. For the total including the
configured reference shift, use `out.total_energy_f64()` or
`term.total_energy_f64(x)`. AceFF-2.0 uses several latent charge channels.
For [AceFF-2-RESP-1](mlmm-explicit-water.md#aceff-2-resp-1), use
`out.final_charges` for the last charge prediction. A supplied
`charge_cotangent` still contributes the force from the charge response.

## What changes

The local route rebuilds directed edges on every call. It uses the same
FP32 distances, self edges, padding mask and cutoff envelope as the dense
route. Each molecule in a batch has its own edges and charge constraint.
If all pairs are active, the calculation uses the dense reductions.
The local term reads one edge count on the host and opts out of compilation.
Use the dense route inside `mx.compile` or when a fixed graph shape is
important. Floating-point reductions may differ in their last digits.

For the example above with a 5 Å neural cutoff, each learned pair projection
processes 520 rows instead of 1,024. With two copies separated by 40 Å in
one input, it processes 1,040 rows instead of 4,096. These counts describe
network work. They do not predict wall time.

The model still forms all pair distances and evaluates its original Coulomb
term, including any configured reaction field, and the RESP repulsion.
Long-range forces therefore remain present even when the only neural edges
are self edges. For batch size B and padded atom count N, these arrays
still use space proportional to B × N². Compacting the neural work cannot
make very large dense physical calculations fit an arbitrary budget.

The local route checks the shared budget before building pair geometry and
again before evaluating the network. The second estimate includes the
physical pairs, atom tensors, actual neural edge count and, for forces,
saved activations and adjoints. The dense estimate also allows for
concurrently queued layers, so a previously accepted job can require
more headroom. A refusal stops the calculation. For a
sequence of varying shapes on Metal, also bound the MLX allocator cache
and restore the original limit when finished.
