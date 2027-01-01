# MACE interatomic potentials

MACE is an equivariant message-passing network. It predicts the energy of a molecule, a
surface or a crystal from its atoms and positions. Forces and the virial are exact derivatives
of that energy. This implementation runs in MLX, with its own Metal kernels.

You train a model on your own energies and forces, stop and continue the training when you like,
and run the result in molecular dynamics (MD). The messages between atoms can be scalars, vectors
and tensors of degree 2. `MACEModel.load` also reads the original files of the MACE authors, for
the networks that it supports. The published MACE-MH-1 is tested. See
[Original MACE files](#original-mace-files).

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
| `message_degree` | 0 | Largest degree `L` of the messages between atoms, 0 to 2 and at most `l_max` |
| `nonlinear` | `False` | Nonlinear interactions, see below |
| `edge_channels` | all | Channels of the features that travel to the neighbors, one number for each layer |
| `shared_product` | `False` | One weight of each product of densities for all elements |
| `readout` | `"mlp"` | Last readout: one hidden layer, `"deep"` with two and biases, or `"linear"` |
| `repulsion_radii`, `repulsion_scale` | none, 1 | Covalent radii that turn on a repulsion of the nuclei, and its factor |

Two settings are degrees, and they do different things:

- **`l_max` is the angular detail that an atom sees around itself.** It is the largest degree of
  the harmonics of the neighbor directions.
- **`message_degree` is what atoms tell each other.** With `L = 0`, an atom passes on numbers
  that do not depend on orientation. With `L = 1` it also passes on vectors, and with `L = 2`
  tensors of degree 2.

This matters for structures that only differ in an angle between distant bonds. A chain of four
atoms, where only bonded atoms are within the cutoff, has the same energy for every torsion angle
if the messages are scalar, no matter how many layers the model has. With `message_degree=1` the
energy depends on it. The model still sees the same structure in every orientation, because
vectors turn with the atoms. The features of the last layer are scalars, so the setting has no
effect with `layers=1`.

Start with `L = 0`, which is the fastest. Compare it with `L = 1` on your validation frames when
angles matter. The section on [speed](#speed-and-memory) lists the cost.

The newest published models change the interaction itself. These settings give you the same parts
for a model of your own:

- **`nonlinear=True`** lets the radial functions depend on the elements of both atoms. It also
  passes the densities through a gate before they are multiplied, and it learns how to
  normalize them. Steps take about three times as long as with the same channels and
  `nonlinear=False`.
- **`edge_channels`** limits the expensive work on pairs. `channels=512, edge_channels=(128, 128)`
  keeps wide features on the atoms and sends 128 channels to the neighbors.
- **`shared_product=True`** keeps the number of weights small for many elements. It is one
  parameter in the training, and not a copy for each element.
- **`repulsion_radii`** adds the Ziegler-Biersack-Littmark repulsion of two nuclei. It acts where
  atoms come closer than in the training data, and it ends at the sum of both radii. Use the
  covalent radii in `ase.data.covalent_radii`. That sum must not exceed `cutoff`, or the energy
  steps there. The training then only learns the rest of the energy.

```python
from ase.data import covalent_radii

elements = (8, 14)
config = MACEConfig(
    elements,
    cutoff=5.0,
    channels=256,
    edge_channels=(64, 64),
    message_degree=1,
    nonlinear=True,
    shared_product=True,
    repulsion_radii=tuple(covalent_radii[z] for z in elements),
    mean_neighbors=45.0,
)
```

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

Each model names a convention. It fixes the radial basis, the order and sign of the harmonics,
couplings and products, the edge direction, all divisors, and the scale of the energy.

- `mlx-atomistic.mace.v1` is a model with scalar messages. The files are the same as before
  messages of higher degree existed, so older versions of this package can read new models, and
  old models keep their energies.
- `mlx-atomistic.mace.v2` is a model with `message_degree` 1 or 2.
- `mlx-atomistic.mace.v3` is a model with `nonlinear`, `edge_channels`, `shared_product`, a `readout`
  other than `"mlp"`, or a repulsion.

`load` refuses any other version, because the same numbers could then mean another energy.

## Original MACE files

The MACE authors publish models as files with the suffix `.model`. Pass such a file to `load`.
There is no conversion step, and nothing is written.

```python
from mlx_atomistic.mace import MACEForceTerm, MACEModel

model = MACEModel.load("network.model", head="omat_pbe")
term = MACEForceTerm(model, atomic_numbers)
```

- **Status.** MACE-MH-1 works with all six heads. See [MACE-MH-1](#mace-mh-1). No other published
  file has been tested, and one with an unsupported part is refused.
- **Safety.** Such a file is a Python pickle, which can run code in other programs. This reader
  decodes it as data. It imports and calls nothing that the file names, and it refuses every part
  that it does not know. PyTorch is not needed.
- **Known files.** A file with the name of a published model, such as `mace-mh-1.model`, must have
  the size and SHA-256 of that release. A damaged download is therefore refused.
- **Heads.** A file can hold several heads, for example one for each reference method. The model
  has one of them. Name it with `head`. Without a name, the error lists the heads of the file.
- **Identity.** `model.source` holds the digest of the file, the head and the conventions. `save`
  keeps it. A training run or an MD state continues only with the same file, head and rule for
  [several heads](#files-with-two-meanings).
- **Training.** The model is an ordinary `MACEModel`. Continue with your own frames as in
  [Train a model](#train-a-model). Several heads cannot be trained at the same time. Training does
  not change the reference energies. To add elements to a head of MACE-MH-1, see
  [below](#mace-mh-1).

Supported are `MACE` and `ScaleShiftMACE` with these parts. Any other part is refused by its name.

- **Interactions:** `RealAgnosticInteractionBlock` in the first layer, and
  `RealAgnosticResidualInteractionBlock`. Or `RealAgnosticResidualNonLinearInteractionBlock` in
  all layers, as in the published settings of MACE-MH-1.
- **Features:** `0e`, `0e+1o` or `0e+1o+2e` with the same number of channels for each degree, and
  another number of channels on the edges.
- **Radial functions:** Bessel functions, also with the Agnesi transform.
- **Repulsion and readouts:** the repulsion `ZBLBasis`, and linear, nonlinear and biased readouts.

Density blocks, such as `RealAgnosticDensityInteractionBlock`, are not supported yet.

The licenses of the published files differ, and some exclude commercial use.

### MACE-MH-1

`current-verified` The file `mace-mh-1.model` of the release `mace_mh_1` has the heads `omat_pbe`,
`matpes_r2scan`, `mp_pbe_refit_add`, `oc20_usemppbe`, `omol` and `spice_wB97M`.

The tests in `tests/test_mace_mh1.py` repeat these checks:

| Check | Heads and structures | Energy | Forces |
| --- | --- | ---: | ---: |
| FP64 against an independent evaluation of the file | All six. Water and silicon, also glycine for `spice_wB97M` | 4.2e-7 eV for each atom | 1.2e-6 eV/Å |
| The same with exact constants on both sides, relative | `omol`, `omat_pbe`. Water, silicon | below 1e-11 | 4e-14 |
| FP32 on Metal against FP64 | `omol`, `omat_pbe`. Glycine, and MgO and silicon with 64 atoms | 5.7e-7 eV/atom | 1.4e-5 eV/Å |

The limits are 1e-5 eV/atom and 5e-5 eV/Å, and 1e-11 for exact constants. The file stores its
constants and coupling tables with the precision of FP32, and this package uses exact ones. The
second row shows that this explains the first.

`dev-qualitative` Single runs during development covered more, and no test repeats them. The largest
differences were 4.3e-7 eV/atom and 1.9e-6 eV/Å in FP64, with ethanol and MgO. On Metal they were
8.9e-7 eV/atom and 2.1e-5 eV/Å. Every head ran there, each with two to eight structures of up to 64
atoms. One step of MD with 64 atoms of MgO took 6 ms on an M5 Max.

**These checks compare arithmetic. They do not show that a head suits a material.** One uses a head
outside its elements, silicon with `spice_wB97M`, in a model without `source`. Normal use refuses
that. The independent evaluation follows the source text of the MACE authors. Their own program was
not run, and their tests record no energies of this model.

- **Not every head knows every element.** `spice_wB97M` has reference energies for H, C, N, O, F, P,
  S, Cl, Br and I only. `omol` has none for Ne, Ac, Th, Pa, U, Np and Pu. `MACEForceTerm` refuses
  a structure with such an element. Use another head then. The other four heads accept all 89
  elements. This is a rule for this file, and it proves nothing about the training data. In other
  models a reference energy of zero can be valid, so they are not checked.
- **The rule follows `model.source`.** A saved model keeps it. A model that you train further in
  place also keeps it, and is still refused for the missing elements.
- **Energies of different heads are not comparable.** Each head follows another reference method.

To extend a head, build a new model with reference energies for the missing elements and without
`source`. Here `energies` has one value in eV for each element of `model.elements`. Then train it on
frames with these elements. `MACEForceTerm` accepts the new model even before the training. Do not
use its results for these elements until then.

```python
from dataclasses import replace

extended = MACEModel(
    replace(model.config, reference_energies=energies), parameters=model.parameters
)
```

### Files with two meanings

A file with several heads and the biased readout `NonLinearBiasReadoutBlock` can have two energies
for the same structure. Each head has its own hidden channels. mace-torch 0.3.14 lets the channels
of all heads enter the second hidden layer, and 0.3.15 and later keep them apart. The file does not
say which version trained it. If the difference matters for the head, `load` refuses the file until
you name the rule:

```python
model = MACEModel.load("network.model", head="omat_pbe", readout_heads="separate")
```

| `readout_heads` | Second hidden layer of a head | Use it for a model trained with |
| --- | --- | --- |
| `"separate"` | Takes the channels of this head | mace-torch 0.3.15 or later |
| `"mixed"` | Takes the channels of all heads | mace-torch 0.3.14 |

Ask the authors of the model if you do not know the version. The weights do not show it, because
training with separate heads leaves the unused weights at their random start values. The choice is
part of `model.source`, so a saved model keeps it. All other files have one meaning. They load
without the choice, and giving it changes nothing.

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
- The products use one symmetric function for each independent product. With `l_max=3` and three
  densities these are 13 scalars, 16 vectors and 20 tensors of degree 2. The published form has
  28, 58 and 73 ordered products that span the same functions.
- A nonlinear interaction evaluates its radial functions for both directions of each pair, because
  the two atoms have different roles. The kernels take one row for each direction.
- Messages of higher degree use the same kernels with larger tables. The table of the sum over
  neighbors has 16 entries for scalars, 86 with vectors and 215 with tensors of degree 2.
- The kernels need FP32 on Metal. The CPU and FP64 use plain MLX operations with equal results.
- The kernels add in a fixed order. Two evaluations of the same input give the same bits.

## Results

All limits were frozen before the first run. `current-verified` with MLX 0.33.0 on an Apple M5
Max. The models of these gates have random weights. The errors are the largest ones over models
with `L` = 0, 1 and 2, with linear and with nonlinear interactions.

| Gate | Check | Largest error | Limit |
| --- | --- | ---: | ---: |
| 1 | Rotation, reflection, translation and permutation of energy, forces and virial, relative, FP64 | 1.3e-14 | 1e-10 |
| 1 | The same for the hidden features of each degree, relative, FP64 | 5.8e-15 | 1e-10 |
| 1 | Forces against energy differences, FP64 | 1.2e-9 eV/Å | 1e-7 |
| 1 | Virial against strain differences, relative, FP64 | 2.8e-10 | 1e-7 |
| 1 | Jump of energy, force and force slope at the cutoff ± 1e-6 Å, FP64 | 1.7e-11 | 1e-10 |
| 1 | Supercells and distant molecules, FP64 | 4.3e-14 eV/atom | 1e-10 |
| 1 | Number of independent products for each degree against characters of the rotation group | Equal | Equal |
| 2 | Every operator against a separate NumPy version, relative, FP64 | 3.4e-14 | 1e-12 |
| 2 | Ordered products of the published form as combinations of ours, relative, FP64 | 2.7e-15 | 1e-12 |
| 4 | Energy in FP32 on Metal against FP64, one random model for each of 11 settings | 6.6e-6 eV/atom | 1e-5 |
| 4 | The same for one random model with the sizes of MACE-MH-1, 512 channels | **1.9e-5 eV/atom, missed** | 1e-5 |
| 4 | Forces in FP32 on Metal against FP64 | 1.6e-5 eV/Å | 5e-5 |
| | Original form with `L` of 0, 1 and 2 and random weights, energies, relative | 3.2e-13 | 1e-11 |
| | The same, forces and virial, relative | 4.2e-15 | 1e-10 |

With `agnesi_radii` or `nonlinear`, the force slope misses the limit of gate 1. It is between 1e-7
and 2e-5 eV/Å² at 1e-6 Å from the cutoff. The slope is still continuous and goes to zero in
proportion to the gap. The same holds for the end of the repulsion.

The energy of the model with 512 channels misses its limit in gate 4, and the miss is open. Single
atoms of these test structures have energies of up to 49 eV. Other random weights can miss the limit
with 128 channels too. See [Rounding of the energy in FP32](#rounding-of-the-energy-in-fp32).

| Gate | Check of the training | Result | Limit |
| --- | --- | ---: | ---: |
| 3 | Second derivatives against differences, relative, FP64 | 7.0e-9 | 1e-6 |
| 3 | Gradient of an energy and force loss against differences, each parameter, relative, FP64 | 7.1e-8 | 1e-6 |
| 4 | Gradient of the loss in FP32 on Metal, relative, each parameter | 4.6e-6 | 1e-3 |
| 5a | Linear readouts against the exact least-squares minimum | 3e-12 above | 1 % |
| 5b | Loss after a perturbation of 1 % and new training | 15,000 times lower | 1,000 times |
| 5c | Force error for a Lennard-Jones solid, new trajectory | 2.6 % | 5 % |
| 5c | Force error for a three-body potential, new trajectory | 6.6 % | 10 % |
| 5d | 200 steps against 100 steps, a restart, and 100 steps, CPU | Same bits | Same bits |
| | Force error for a torsion potential, new angles, `L = 1` | 3.6 % | 10 % |
| | Force error for the three-body potential with a nonlinear interaction | 6.4 % | 10 % |
| 6 | Energy drift of 108 atoms in 8 ps at 2 and 4 fs, for each atom | 4.3e-6 kJ/mol/ps | 0.005 |

Gates 5a to 5c and 6 use scalar messages and linear interactions. Gate 5d also ran over 32 steps
with `L = 1`, for both kinds of interaction.

A model with one density per product cannot see angles. Its error in the three-body test of gate
5c is 45 %, so the test does measure what it should. A model with scalar messages cannot see the
torsion. Its error in that test is 97 %. The torsion test is a fit with the normalization that
`frame_statistics` gives. Before training, the effect of a torsion can be tiny. In a chain whose
bonds are close to the cutoff, random weights change the energy by only a few parts in a million.

What these gates do not show:

- No gate measures the accuracy of MACE for a real material or molecule.
- Gate 6 covers one solid for 8 ps. Long runs and liquids are open.
- The original form was rebuilt from its source text. That version reproduces the energies, forces
  and stress that the MACE authors recorded for a small network with random weights and three
  structures. There are no such records for nonlinear interactions or for MACE-MH-1.
- `L = 1` learned a torsion that `L = 0` cannot learn. That does not mean that it is more accurate
  on your data.

### Rounding of the energy in FP32

The table compares FP32 on Metal with FP64 for 24 random models of each kind and four structures of
32 atoms. The energies of each model are scaled to a root mean square force of 1 eV/Å. The largest
energy of an atom is then typically 70 to 100 eV, without the reference energies. The limit of
gate 4 is 1e-5 eV/atom.

| Interaction, channels on atoms and edges | Error, root mean square | Largest error | Above the limit | Varies between structures by |
| --- | ---: | ---: | ---: | ---: |
| Linear, `L = 0`, 128 | 6.6e-6 eV/atom | 1.8e-5 | 12 % | 2.1e-6 |
| Linear, `L = 1`, 128 | 1.1e-5 eV/atom | 3.0e-5 | 31 % | 2.5e-6 |
| Linear, `L = 2`, 128 | 9.1e-6 eV/atom | 2.1e-5 | 28 % | 1.8e-6 |
| Nonlinear, `L = 1`, 128 and 128 | 2.6e-5 eV/atom | 9.0e-5 | 56 % | 7.6e-6 |
| Nonlinear, `L = 1`, 256 and 128 | 2.6e-5 eV/atom | 1.0e-4 | 47 % | 5.2e-6 |
| Nonlinear, `L = 1`, 512 and 128 | 2.2e-5 eV/atom | 7.4e-5 | 50 % | 1.1e-5 |

- **Cause.** In nonlinear models, most of it comes from the matrix products over the channels. The
  relative error of one product grows with the root of the number of channels. It is 2e-7 for 128
  channels and 4e-7 for 512. The sums over neighbors add little. FP32 on the CPU has errors of the
  same size.
- **Size.** The error is proportional to `scale` and to the outputs of the readouts. For a single
  atom, it is typically 3e-7 of their sum in linear models, and 1.1e-6 with 512 channels.
- **What cancels.** Most of the error in the table is a constant. It was the same in all disturbed
  structures of one crystal, so it drops out of their energy differences. The rest varies from
  atom to atom. Its mean over the atoms falls with the root of their number.
- **Forces.** They stay within their limit in gate 4.

These numbers are for random weights. The trained MACE-MH-1 has the same size and stays far below the
limit, with at most 8.9e-7 eV/atom, because its `scale` and energies are smaller. To check yours,
load it a second time with `dtype=mx.float64`, and compare the energies of some structures on the
CPU. Use FP64 if you need energies that are more precise than that.

## Speed and memory

`dev-qualitative` Median time with the default model and about 50 neighbors for each atom, in
FP32 on an Apple M5 Max with other programs open. Times varied by up to 30 % between runs.

| Atoms | Task | Kernels | Plain MLX | Peak memory, kernels | Peak memory, plain |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Energy and forces | 1.6 ms | 2.9 ms | 71 MB | 292 MB |
| 1,000 | Energy and forces | 8.3 ms | 34 ms | 0.96 GB | 2.2 GB |
| 64 | Training step | 3.0 ms | 5.2 ms | 136 MB | 417 MB |
| 1,000 | Training step | 24 ms | 73 ms | 1.9 GB | 3.4 GB |

The same model with messages of higher degree, measured in another run:

| Atoms | Task | `L = 0` | `L = 1` | `L = 2` | Peak memory for `L` = 0, 1, 2 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Energy and forces | 1.5 ms | 4.2 ms | 5.4 ms | 64, 111, 160 MB |
| 1,000 | Energy and forces | 6.8 ms | 12 ms | 38 ms | 0.95, 1.3, 1.9 GB |
| 64 | Training step | 3.0 ms | 5.5 ms | 10 ms | 145, 238, 394 MB |
| 1,000 | Training step | 24 ms | 41 ms | 112 ms | 1.9, 2.7, 3.5 GB |

Nonlinear interactions with `L = 1`, with 128 channels, and with 512 channels on the atoms and 128
on the edges:

| Atoms | Task | 128 channels | 512 and 128 channels | Peak memory |
| ---: | --- | ---: | ---: | ---: |
| 64 | Energy and forces | 3.7 ms | 4.7 ms | 312, 477 MB |
| 1,000 | Energy and forces | 36 ms | 51 ms | 3.6, 3.8 GB |
| 64 | Training step | 9.9 ms | 13 ms | 480, 967 MB |
| 1,000 | Training step | 107 ms | 170 ms | 6.0, 8.2 GB |

On the CPU and in FP64, the plain operations form each combination of a radial function and a
feature component. There, `L = 2` needs several times the memory of `L = 0`.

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
- A model has the same kind of interaction in all layers. Linear interactions with a density
  divisor, other radial functions, and features of unnatural parity, such as axial vectors, are
  missing.
- On Metal, a single atom needs at least four channels and four edge channels. MLX 0.33 stops with
  an error about a missing kernel otherwise. Plain operations need that for every structure.
- An MD checkpoint with a MACE term is refused if it comes from a revision before `message_degree`
  existed, also for a scalar model. The new settings are part of the identity of the term. Start
  such a run again. Saved models and training checkpoints of that revision still work.
- Training uses energies and forces. Stress labels are ignored.
- Pairs closer than 0.2 Å in the training data raise an error, because they come from wrong
  units or broken frames.

## Run the gates

```bash
# CPU
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s \
  tests/test_mace.py tests/test_mace_messages.py tests/test_mace_nonlinear.py \
  tests/test_mace_derivatives.py \
  tests/test_mace_source_form.py tests/test_mace_source.py tests/test_mace_original_file.py \
  tests/test_module_archive.py tests/test_mlip_graph_train.py

# Metal
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s --run-gpu \
  tests/test_mace_metal.py tests/test_mace_derivatives.py tests/test_mace_original_file.py \
  tests/test_mlip_graph_train_metal.py

# The published MACE-MH-1, if the file is in results/models/mace_mh_1/original
uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider -s --run-data \
  --run-gpu tests/test_mace_mh1.py

# Speed and memory, one at a time
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace_training.py
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py --message-degree 1
uv run --no-project scripts/worktree.py run python scripts/benchmark_mace.py --message-degree 1 \
  --nonlinear --channels 512 --edge-channels 128
```
