# DPA-4.5-Plus interatomic potential

DPA-4.5-Plus is a machine-learned interatomic potential from the DeePMD community.
One network with 12.4 million parameters covers molecules, crystals, surfaces and
metal-organic frameworks. MLX evaluates its energy, forces and virial without PyTorch.
The results agree with the official implementation within the limits below.

**Supported now:** energies, forces and virials of single structures, with or without
periodic images. **Not validated yet:** molecular dynamics. No energy conservation or
pressure control has been checked, so the term reports `supports_virial = False` and
`supports_npt = False` to the MD code. DPA-4.5-Mini, training and fine-tuning are not supported.

**License of the weights.** The [model card](https://huggingface.co/deepmodelingcommunity/DPA-4.5)
distributes the weights under CC BY-NC 4.0, which does not permit commercial use. A converted
package holds the same weights under the same license. This project does not bundle them. The
official code, [deepmd-kit](https://github.com/deepmodeling/deepmd-kit), is under LGPL-3.0.

## Get the weights

The [registry](../src/mlx_atomistic/dpa4_weights.py) pins the revision, size and SHA-256 of
the file. The loader rejects any other file.

```bash
revision=ddb4ec52bfa3a1d668fdad5f3a8ef0da23962b3f
model=results/models/dpa_4_5_plus
mkdir -p "$model/original"
curl --fail --location \
  "https://huggingface.co/deepmodelingcommunity/DPA-4.5/resolve/$revision/DPA-4.5-Plus.pt" \
  --output "$model/original/DPA-4.5-Plus.pt"
uv run python scripts/convert_dpa4_weights.py \
  --ckpt "$model/original/DPA-4.5-Plus.pt" --output "$model/mlx-fp32"
```

The download has 51.3 MB. The converter reads it with a restricted reader that runs no code
from the file. It writes a 49.6 MB safetensors package with a manifest. The conversion is
optional, because `load_dpa4_checkpoint` reads the original file directly.

## Evaluate a molecule and a crystal

Positions are in Å, energies in kJ/mol and forces in kJ/mol/Å.

```python
import numpy as np
from ase.build import bulk, molecule

from mlx_atomistic.dpa4 import DPA4ForceTerm
from mlx_atomistic.dpa4_weights import load_dpa4_package

weights = load_dpa4_package("results/models/dpa_4_5_plus/mlx-fp32")

water = molecule("H2O")
term = DPA4ForceTerm(weights, water.numbers, task="OMol25", charge=0, spin_multiplicity=1)
energy, forces = term.energy_forces(water.positions)
total = term.per_atom_energies(water.positions).sum()

crystal = bulk("MgO", "rocksalt", a=4.21)
term = DPA4ForceTerm(weights, crystal.numbers, task="Omat24")
energy, forces, virial = term.energy_forces_virial(crystal.positions, crystal.cell.array)
stress = -(np.array(virial) + np.array(virial).T) / (2 * crystal.get_volume())
```

`energy` leaves out the constant energy of each element, because that sum would cost precision
in FP32. `per_atom_energies` returns the complete energies in FP64. Their sum is the total that
the official code reports. Keep the term alive when you evaluate more positions of one system.

The term builds its own neighbor graph with all periodic images, so small and skewed cells need
no supercell. If you call `DPA4Model` with your own graph, the graph must cover the 6 Å cutoff.
A shorter graph raises a `ValueError`.

## Choose a task

The network was trained on nine datasets with different levels of theory. The task selects one
of them. **Never compare energies of different tasks.** `source` The model card recommends
Omat24 as the first choice, OMol25 for molecules, OC20M for catalysis, Alex2D for
two-dimensional materials and MPGen_OpenCSP for inorganic materials under high pressure.

| Task | Elements | Energy table |
| --- | --- | --- |
| `Omat24`, `Alex2D`, `MatPES` | 89, H to Pu without Po to Ra | isolated atoms |
| `OMol25`, `MPGen_OpenCSP` | 83, H to Bi | isolated atoms |
| `ODAC23` | 81 | fitted |
| `OC22` | 77 | fitted |
| `OC20M` | 65 | fitted |
| `Domains_Cluster` | 9 | isolated atoms |

The element counts come from the energy tables of the checkpoint. A term raises a `ValueError`
for an element outside its task.

`charge` and `spin_multiplicity` describe the whole system. The network receives them for every
task. Only molecules with the task `OMol25` have been compared with other values than the
default, 0 and 1.

## Atomization and cohesive energies

**Do not subtract tabulated atom energies from a total energy of this model.** For tasks with
isolated atoms, the official code at the pinned revision shifts the energy so that a neutral
singlet atom has its table energy. The tables seem to belong to ground-state atoms, such as
triplet oxygen. Each element therefore carries a constant error, for example 2.6 eV for
hydrogen in `OMol25`. This module reproduces the official values, including the error.

Forces, virials and relative energies with the same atoms on both sides are not affected. For
an atomization energy, evaluate the free atoms with their ground-state multiplicity:

```python
def total(numbers, positions, multiplicity):
    term = DPA4ForceTerm(weights, numbers, task="OMol25", spin_multiplicity=multiplicity)
    return term.per_atom_energies(np.array(positions, dtype=float)).sum()

oxygen, hydrogen = total([8], [[0, 0, 0]], 3), total([1], [[0, 0, 0]], 2)
atomization = oxygen + 2 * hydrogen - total(water.numbers, water.positions, 1)
```

`current-verified` This gives 230.5 kcal/mol for water, close to the literature value of about
233. With the table energies it would be 394.8. The official code gives the same two numbers,
the first one after its settings name the ground state of each atom. `source` deepmd-kit
[changed the rule](https://github.com/deepmodeling/deepmd-kit/commit/d08ba984917e) from
ground-state atoms to the default state on November 26, 2026. The checkpoint names no states.

## Agreement with the official implementation

`current-verified` with MLX on an Apple M5 Max. The reference is deepmd-kit at
[`ff78ea25`](https://github.com/deepmodeling/deepmd-kit/tree/ff78ea25652927d55a888ba6c433073aba02a125)
in FP64 on the CPU. Six structures cover a distorted molecule, an anion, triplet oxygen, a
strained MgO cell with two tasks, and a primitive silicon cell. The table lists the largest
difference of all six. The limits were set before the first comparison.

| Run | Energy, eV/atom | Force, eV/Å | Virial, eV |
| --- | ---: | ---: | ---: |
| CPU, FP64 | 2.0 × 10⁻¹³ | 1.6 × 10⁻¹³ | 3.5 × 10⁻¹³ |
| Limit for FP64 | 10⁻⁹ | 10⁻⁹ | 10⁻⁸ |
| CPU, FP32 | 1.7 × 10⁻⁶ | 1.7 × 10⁻⁵ | 2.1 × 10⁻⁵ |
| Metal, FP32, `MLX_ENABLE_TF32=0` | 2.4 × 10⁻⁶ | 8.4 × 10⁻⁶ | 7.5 × 10⁻⁶ |
| Metal, FP32, default MLX settings | 2.4 × 10⁻⁶ | 8.0 × 10⁻⁶ | 9.1 × 10⁻⁶ |
| Limit for FP32 | 10⁻⁵ | 5 × 10⁻⁵ | 10⁻⁴ |

The FP32 limits are about five times the difference between the official FP32 and FP64
results, which is 2.2 × 10⁻⁶ eV/atom, 1.1 × 10⁻⁵ eV/Å and 1.9 × 10⁻⁵ eV. Metal results
change slightly between runs, and the table lists the largest value of several runs.

- **Symmetry.** Rotation and inversion change the energy by less than 4 × 10⁻⁷ eV/atom in FP32.
- **Derivatives.** Central differences of the FP64 energy agree with the forces within
  4 × 10⁻⁸ eV/Å. The limit is 10⁻⁵.
- **Precision on Metal.** MLX can round matrix products to TF32 on some Apple GPUs. This module
  avoids that by itself, so you need no environment variable.

- **Known structures.** The bond of H₂ has its minimum at 0.742 Å and silicon has a lattice
  constant of 5.47 Å. Both match the usual reference values.

These checks show that both programs compute the same function. They do not measure its
accuracy for a material. `source` For that, see the benchmarks of the authors on the
[model card](https://huggingface.co/deepmodelingcommunity/DPA-4.5). This project has not
repeated them.

## Memory

An evaluation with forces keeps about 0.35 MB for each edge slot of a crystal. All atoms get
as many slots as the atom with the most neighbors, in rounded steps. In MgO this gives 96 slots
and about 33 MB for each atom, or 2.1 GB for 64 atoms. The term reserves a higher estimate in the
[shared compute budget](./runtime-boundaries.md#shared-compute-budget) and stops with an error
when the budget is too small.

`dev-qualitative`, `calibration_eligible=false`: forces for 64 MgO atoms took about 0.13 s on an
M5 Max.

## Run the checks

The CPU tests use a small random network that the official code also evaluated. They need no
download. The [fixture notes](../tests/fixtures/dpa4/README.md) describe the reference values.

```bash
uv run python -m pytest tests/test_dpa4.py tests/test_dpa4_weights.py
uv run python -m pytest -rs -s --run-data tests/test_dpa4_gates.py
MLX_ENABLE_TF32=0 uv run python -m pytest -rs -s --run-data --run-gpu tests/test_dpa4_gates.py
```

The last two need the original checkpoint. Set `MLX_ATOMISTIC_DPA45_CHECKPOINT` when it is not
at the path above. A test without its file is skipped, and a skipped test is not a pass.
