# MACE interatomic potentials

MACE is an equivariant message-passing network. It predicts the energy of a molecule, a
surface or a crystal from its atoms and positions. Forces and the virial are exact derivatives
of that energy. This implementation runs in MLX, with its own Metal kernels.

This version evaluates a model. It has no trainer yet, and it cannot load published MACE weights.
The messages between atoms are scalar (`L = 0`).

## Run a model

`MACEModel(config, seed=0)` creates a model with random weights, and `save` writes it to a new
directory. The examples below assume a trained model of copper in `copper-mace`.

The units of the force term are Å and kJ/mol. The three constants in the example convert to ps
and dalton.

```python
# dynamics.py
import mlx.core as mx
import numpy as np
from ase.build import bulk

from mlx_atomistic import MACEForceTerm, MACEModel
from mlx_atomistic.core import Cell
from mlx_atomistic.md import LangevinThermostat, SimulationConfig, simulate_nvt
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

atoms = bulk("Cu", cubic=True) * (3, 3, 3)
masses = atoms.get_masses()
rng = np.random.default_rng(1)
spread = np.sqrt(100.0 * BOLTZMANN_CONSTANT_KJ_MOL_K * 300.0 / masses)
velocities = rng.standard_normal((len(atoms), 3)) * spread[:, None]
result = simulate_nvt(
    mx.array(atoms.positions, dtype=mx.float32),
    mx.array(velocities, dtype=mx.float32),
    masses=masses,
    cell=Cell(atoms.cell.array),
    force_terms=MACEForceTerm(MACEModel.load("copper-mace"), atoms.numbers),
    thermostat=LangevinThermostat(temperature=300.0, friction=2.0, seed=2),
    config=SimulationConfig(
        steps=2000,
        dt=0.002,
        kinetic_energy_scale=0.01,
        force_to_acceleration_scale=100.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    ),
)
print(f"mean temperature {np.mean(np.array(result.temperature)[1000:]):.0f} K")
```

```python
# relax.py
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from mlx_atomistic import MACEForceTerm, MACEModel
from mlx_atomistic.ase import MLXCalculator

atoms = bulk("Cu", a=3.7)
term = MACEForceTerm(MACEModel.load("copper-mace"), atoms.numbers)
atoms.calc = MLXCalculator.from_force_terms(term)
BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=0.001, steps=100)
print(f"lattice constant {atoms.cell.lengths()[0] * 2**0.5:.3f} A")
```

With a model that was trained on the EMT potential of ASE, the mean temperature is 290 K, and the
lattice constant is 3.580 Å. EMT itself gives 3.590 Å.

The term builds its own neighbor graph with all periodic images, so small and skewed cells need
no supercell. Pass `pbc=(True, True, False)` for a slab. `per_atom_energies` includes the
reference energies of the elements. The energies in MD and ASE leave them out, because they
would cost FP32 precision.

## Settings of the model

`MACEConfig` needs `elements` and `cutoff`. All other settings have defaults.

| Setting | Default | Meaning |
| --- | --- | --- |
| `channels` | 128 | Width of the network. Multiples of four run faster on Metal |
| `l_max` | 3 | Largest degree of the spherical harmonics, 1 to 3 |
| `correlation` | 3 | Largest number of densities in one product, 1 to 3 |
| `layers` | 2 | Number of message-passing layers, 1 to 3 |
| `bessel_functions`, `cutoff_power` | 8, 5 | Radial basis and its smooth cutoff |
| `radial_widths`, `readout_width` | (64, 64, 64), 16 | Hidden widths of the two small networks |
| `mean_neighbors`, `scale`, `shift` | 1, 1, 0 | Normalization of densities and energies |
| `reference_energies` | zeros | Energy of an isolated atom of each element in eV |
| `first_residual` | `True` | Residual connection in the first layer |
| `agnesi_radii` | none | Covalent radii that turn on the Agnesi transform of the distance |

`parameter_shapes(config)` lists all parameters. The docstring of
[`MACEModel`](../src/mlx_atomistic/mace.py) explains each of them.

## Saved models

`save` writes the parameters in FP32 as safetensors, the settings as JSON, and checksums of
both. No file holds executable code. `load` checks everything and raises an error for a damaged
model. `MACEModel(config, parameters=arrays)` builds the same model from arrays in memory.

Each model names the convention `mlx-atomistic.mace.v1`. It fixes the radial basis, the order
and sign of the harmonics and products, the edge direction, all divisors, and the scale of the
energy. `load` refuses any other version, because the same numbers could then mean another
energy.

## How it runs on Metal

Two steps take most of the time: the sum over neighbors and the products of densities. Each has
a generated Metal kernel. Both are linear in every input, so each derivative is a kernel of the
same family with a permuted table. Forces use no other code for these steps.

- Each pair of atoms is evaluated once, because the radial functions depend on the distance only.
- The products use one symmetric function for each independent invariant, 13 in total for the
  defaults. The published form has 28 ordered products that span the same functions.
- The kernels need FP32 on Metal. The CPU and FP64 use plain MLX operations with equal results.
- The kernels add in a fixed order. Two evaluations of the same input give the same bits.

## Results

All limits were frozen before the first run. `current-verified` with MLX 0.33.0 on an Apple M5
Max. The models of these gates have random weights.

| Gate | Check | Largest error | Limit |
| --- | --- | ---: | ---: |
| 1 | Rotation, inversion, translation, permutation, relative, FP64 | 8.4e-15 | 1e-10 |
| 1 | Forces against energy differences, FP64 | 2.6e-12 eV/Å | 1e-7 |
| 1 | Jump of energy, force and force slope at the cutoff ± 1e-6 Å, FP64 | 1.9e-13 | 1e-10 |
| 1 | Supercells and distant molecules, FP64 | 4.4e-16 eV/atom | 1e-10 |
| 2 | Every operator against a separate NumPy version, relative, FP64 | 1.4e-14 | 1e-12 |
| 4 | Energy in FP32 on Metal against FP64 | 5.6e-6 eV/atom | 1e-5 |
| 4 | Forces in FP32 on Metal against FP64 | 1.4e-5 eV/Å | 5e-5 |
| | Published form with random weights, converted, energies and forces, relative | 1.0e-14 | 1e-10 |

With `agnesi_radii`, the force slope misses the limit of gate 1. It is 1e-7 eV/Å² at 1e-6 Å
from the cutoff. The slope is still continuous and goes to zero in proportion to the gap.

What these gates do not show:

- No gate measures the accuracy of MACE for a real material or molecule.
- Values from the upstream program were not available. The published form was rebuilt from its
  source text, so an error in reading the source would not show.

## Speed and memory

`dev-qualitative` Median time with the default model and about 50 neighbors for each atom, in
FP32 on an Apple M5 Max with other programs open. Times varied by up to 30 % between runs.

| Atoms | Task | Kernels | Plain MLX | Peak memory, kernels | Peak memory, plain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Energy and forces | 1.6 ms | 2.9 ms | 71 MB | 292 MB |
| 1,000 | Energy and forces | 8.3 ms | 34 ms | 0.96 GB | 2.2 GB |

- **The first call compiles.** It takes 0.4 s if macOS has not seen the kernels before, and
  about 40 to 110 ms afterwards. Plain MLX needs about 20 ms for 64 atoms, so the kernels are
  slower for a handful of evaluations.
- **Small models gain little.** With 16 channels and 27 atoms, the two routes take 1.4 ms and
  1.8 ms, and an earlier run showed no gain.
- **Many elements cost time and memory.** The model applies the matrices of all its elements to
  every atom. A model for 40 elements needs about 25 % more memory than one for a single
  element, and 2.6 times as much without `first_residual`.

## Limits

- `simulate_npt` rejects the term. The virial and the ASE stress are tested, but volume moves are
  not.
- MLX cannot differentiate through `MACEForceTerm`. Use `energy_forces_virial`, or call
  `MACEModel.atomic_energies` directly.
- Vector messages, heads for several data sets, short-range repulsion and density normalization
  are missing. Published models that use them cannot be expressed yet.

## Run the gates

```bash
# CPU
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s \
  tests/test_mace.py

# Metal
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s --run-gpu \
  tests/test_mace_metal.py

# Speed and memory, one at a time
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py
```
