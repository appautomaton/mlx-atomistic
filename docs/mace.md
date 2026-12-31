# MACE interatomic potentials

MACE is an equivariant message-passing network. It predicts the energy of a molecule, a
surface or a crystal from its atoms and positions. Forces and the virial are exact derivatives
of that energy. This implementation runs in MLX, with its own Metal kernels.

You train a model on your own energies and forces, stop and continue the training when you like,
and run the result in molecular dynamics (MD). The messages between atoms are scalar (`L = 0`).
Published MACE weights cannot be loaded yet.

## Train a model

The example learns copper from the EMT potential of ASE, so it needs no download. Replace the
first script with your own reference data.

```python
# make_frames.py
import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write

rng = np.random.default_rng(0)
frames = []
for run in range(5):
    for _ in range(20):
        atoms = bulk("Cu", cubic=True) * (2, 2, 2)
        atoms.set_cell(atoms.cell * rng.uniform(0.98, 1.03), scale_atoms=True)
        atoms.positions += rng.normal(0, rng.uniform(0.02, 0.15), atoms.positions.shape)
        atoms.calc = EMT()
        atoms.get_forces()
        atoms.info["trajectory"] = f"run{run}"
        frames.append(atoms)
write("frames.xyz", frames)
```

```python
# train.py
from mlx_atomistic import MACEConfig, MACEModel
from mlx_atomistic.mlip_frames import frame_statistics, read_extxyz, split_frames
from mlx_atomistic.mlip_graph_train import PotentialTrainingConfig, train_potential

frames = read_extxyz(
    "frames.xyz", length_unit="angstrom", energy_unit="eV", group_key="trajectory"
)
training, validation = split_frames(frames, validation_groups=["run4"])
statistics = frame_statistics(training, cutoff=5.0)
model = MACEModel(MACEConfig(**statistics.settings(), channels=32, l_max=2), seed=0)

def report(progress):
    if progress.record and progress.epoch % 10 == 9:
        errors = progress.record
        print(
            f"epoch {progress.epoch + 1}: "
            f"energy {1e3 * errors['validation_energy_rmse']:.2f} meV/atom, "
            f"force {1e3 * errors['validation_force_rmse']:.1f} meV/A",
            flush=True,
        )

result = train_potential(
    model,
    training,
    validation=validation,
    config=PotentialTrainingConfig(epochs=150, batch_size=4, learning_rate=0.01),
    checkpoint="copper.ckpt.safetensors",
    checkpoint_seconds=5.0,
    on_step=report,
)
print(f"{result.steps} steps, best epoch {result.best_epoch + 1}")
model.save("copper-mace")
```

The run takes 3,000 steps. The validation error ends at 3.9 meV/atom and 19 meV/Å.

The default weights favor the forces, which hold more information. The energies then lag behind.
A short second stage with a large energy weight and a small learning rate corrects them:

```python
# refine.py
from mlx_atomistic import MACEModel
from mlx_atomistic.mlip_frames import read_extxyz, split_frames
from mlx_atomistic.mlip_graph_train import (
    PotentialTrainingConfig,
    evaluate_potential,
    train_potential,
)

frames = read_extxyz(
    "frames.xyz", length_unit="angstrom", energy_unit="eV", group_key="trajectory"
)
training, validation = split_frames(frames, validation_groups=["run4"])
model = MACEModel.load("copper-mace")
config = PotentialTrainingConfig(
    epochs=50,
    batch_size=4,
    energy_weight=1000.0,
    learning_rate=1e-3,
    final_learning_rate=1e-5,
)
train_potential(model, training, validation=validation, config=config)
errors = evaluate_potential(model, validation)
print(f"{1e3 * errors.energy_rmse:.2f} meV/atom, {1e3 * errors.force_rmse:.1f} meV/A")
model.save("copper-mace-refined")
```

The validation error of the energy falls from 3.9 to 0.5 meV/atom, and that of the forces stays
at 19 meV/Å. The result holds the epoch with the smallest validation loss. A few frames with
extreme forces can dominate that loss and select an early epoch, so check the history.

- **Continue.** Start the same script again after an interruption. It reads the checkpoint and
  goes on with the next step. An interruption loses at most the steps since the last
  checkpoint, which `checkpoint_seconds` limits. The result is that of an unbroken run, bit for
  bit on the CPU.
- **Change something.** A checkpoint belongs to one model, one training configuration, one set
  of frames and one floating-point type. The trainer refuses a checkpoint that does not match.
  Give a new path to start again.
- **Split by trajectory.** Neighboring frames of one trajectory are nearly equal. `split_frames`
  keeps each group on one side and refuses equal structures on both sides.
- **Units.** Extended XYZ files do not record units, so `read_extxyz` requires them. Frames can
  differ in size and elements, and they can be molecules, slabs or crystals.

## Run a model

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

The mean temperature is 290 K, and the lattice constant is 3.580 Å. EMT itself gives 3.590 Å.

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

`frame_statistics` measures the elements, the normalization and the reference energies on the
training frames. Without `reference_energies`, it fits them to the composition. A fit describes
the training data well, but an isolated atom then has no meaningful energy. Pass computed atomic
energies if atoms leave or join a structure.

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

## Settings of the training

The loss is `energy_weight` times the mean squared energy error per atom plus `force_weight`
times the mean squared force error. The optimizer is Adam with bias correction.

| Setting | Default | Meaning |
| --- | --- | --- |
| `epochs`, `batch_size` | 100, 8 | Passes over the frames, and frames in each step |
| `energy_weight`, `force_weight` | 1, 100 | Weights of the two errors |
| `learning_rate`, `schedule`, `final_learning_rate` | 0.01, `"cosine"`, 0.0001 | Learning rate |
| `beta1`, `beta2`, `epsilon`, `amsgrad` | 0.9, 0.999, 1e-8, `True` | Constants of Adam |
| `weight_decay` | none | Decay constants by name pattern |
| `clip_norm` | 10 | Largest norm of the gradient |
| `average_decay` | 0.99 | Moving average of the weights, used for validation and the result |
| `trainable` | all | Name patterns of the parameters that change |
| `seed` | 0 | Order of the frames |

`source` The published MACE recipes apply a weight decay of about 5e-7 to some parameters only.
The same choice here is
`{"layers.*.mix.weight": 5e-7, "layers.*.product.weight": 5e-7, "layers.*.out.weight": 5e-7}`.

`train_potential` does not depend on MACE. It trains any model with the interface
[`PairPotential`](../src/mlx_atomistic/mlip_graph_train.py), which returns atomic energies from
the vectors between neighbors. `BehlerParrinelloMLP` keeps its own
[trainer](./behler-parrinello.md).

## How it runs on Metal

Two steps take most of the time: the sum over neighbors and the products of densities. Each has
a generated Metal kernel. Both are linear in every input, so each derivative is a kernel of the
same family with a permuted table. Forces and training use no other code for these steps.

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

| Gate | Check of the training | Result | Limit |
| --- | --- | ---: | ---: |
| 3 | Second derivatives against differences, relative, FP64 | 8.2e-10 | 1e-6 |
| 4 | Gradient of the loss in FP32 on Metal, relative, each parameter | 2.2e-6 | 1e-3 |
| 5a | Linear readouts against the exact least-squares minimum | 3e-12 above | 1 % |
| 5b | Loss after a perturbation of 1 % and new training | 15,000 times lower | 1,000 times |
| 5c | Force error for a Lennard-Jones solid, new trajectory | 2.6 % | 5 % |
| 5c | Force error for a three-body potential, new trajectory | 6.6 % | 10 % |
| 5d | 200 steps against 100 steps, a restart, and 100 steps, CPU | Same bits | Same bits |
| 6 | Energy drift of 108 atoms in 8 ps at 2 and 4 fs, for each atom | 4.3e-6 kJ/mol/ps | 0.005 |

A model with one density per product cannot see angles. Its error in the three-body test of gate
5c is 45 %, so the test does measure what it should.

What these gates do not show:

- No gate measures the accuracy of MACE for a real material or molecule.
- Gate 6 covers one solid for 8 ps. Long runs and liquids are open.
- Values from the upstream program were not available. The published form was rebuilt from its
  source text, so an error in reading the source would not show.

## Speed and memory

`dev-qualitative` Median time with the default model and about 50 neighbors for each atom, in
FP32 on an Apple M5 Max with other programs open. Times varied by up to 30 % between runs.

| Atoms | Task | Kernels | Plain MLX | Peak memory, kernels | Peak memory, plain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Energy and forces | 1.6 ms | 2.9 ms | 71 MB | 292 MB |
| 1,000 | Energy and forces | 8.3 ms | 34 ms | 0.96 GB | 2.2 GB |
| 64 | Training step | 3.0 ms | 5.2 ms | 136 MB | 417 MB |
| 1,000 | Training step | 24 ms | 73 ms | 1.9 GB | 3.4 GB |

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
- Training uses energies and forces. Stress labels are ignored.
- Pairs closer than 0.2 Å in the training data raise an error, because they come from wrong
  units or broken frames.

## Run the gates

```bash
# CPU
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s \
  tests/test_mace.py tests/test_mace_derivatives.py tests/test_mlip_graph_train.py

# Metal
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s --run-gpu \
  tests/test_mace_metal.py tests/test_mace_derivatives.py tests/test_mlip_graph_train_metal.py

# Speed and memory, one at a time
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace_training.py
```
