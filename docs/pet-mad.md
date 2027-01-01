# PET-MAD interatomic potentials

PET (Point Edge Transformer) is a machine-learned interatomic potential. It
predicts the energy of a molecule, a surface or a crystal from its atoms and
positions. Forces and stress are derivatives of that energy. MLX runs
the XS, S and M checkpoints of PET-MAD v1.6.0 and v2.0.0. Both families
cover elements 1 to 102 and target r²SCAN density functional theory (DFT).

**Choose a version.** Use v1.6 for the [existing validation results](#results).
Use v2 to study how the neighbor target affects accuracy and cost.
The [v2 checks](#validation-of-version-2) cover a smaller set of cases.

## Load a checkpoint directly

Choose a size and download its original file once. The [registry](../src/mlx_atomistic/pet_weights.py)
pins the revision, size and SHA-256 of each file. The weights are distributed
separately under BSD-3-Clause. This example downloads only XS.

```bash
name=pet-mad-xs-v2.0.0
revision=b97bebf0b793719509d1fa1ab3954862172bfa06
folder=results/models/pet_mad_xs_v2_0_0/original
mkdir -p "$folder"
curl --fail --location --skip-existing \
  "https://huggingface.co/lab-cosmo/upet/resolve/$revision/models/$name.ckpt" \
  --output "$folder/$name.ckpt"
```

```python
from mlx_atomistic import PETForceTerm
from mlx_atomistic.pet_weights import load_pet_checkpoint

name = "pet-mad-xs-v2.0.0"
path = f"results/models/pet_mad_xs_v2_0_0/original/{name}.ckpt"
weights = load_pet_checkpoint(path, checkpoint=name)
term = PETForceTerm(weights, [14, 14], num_neighbors=16)
```

Keep the term alive for successive evaluations. Direct loading checks the
original bytes and reads the conservative network in memory. It needs no
Torch installation or converted copy. The default checkpoint name for
existing callers remains `pet-mad-xs-v1.6.0`. Use `export_pet_package` only
when you need a separate safetensors package.

## Version 2 settings

`source` [UPET 0.4.0](https://github.com/lab-cosmo/upet/blob/v0.4.0/docs/src/models.rst)
uses smooth attention at the cutoff. Each neighbor can attend to itself at
full weight. The central query limits how much influence a new neighbor
can gain near the cutoff. The target is fixed when the term is constructed.

| Checkpoint | Default target | Supported targets | File size |
| --- | ---: | ---: | ---: |
| `pet-mad-xs-v2.0.0` | 16 | 8–32 | 22.1 MB |
| `pet-mad-s-v2.0.0` | 24 | 16–64 | 116.7 MB |
| `pet-mad-m-v2.0.0` | 32 | 24–72 | 461.0 MB |

The target counts weighted neighbors. The actual number of edges can be
larger. On the first wide graph the term chooses a packed width before
evaluating the network. Subsequent steps reuse that width and grow it if
needed. Compare fresh terms on the same structures. Lower targets can leave
the padded width unchanged and change the energy surface.

Version 2 defaults to spin-polarized isolated atoms for the energy reference.
Set `energy_reference="nsp"` on `PETForceTerm` to use the non-spin-polarized
convention of v1.6. This changes the composition offsets included in
`per_atom_energies`. It leaves interaction energies, forces and stresses
unchanged for the same weights. Use consistent reference states when
comparing structures of different composition.

## Validation of version 2

`project-derived` The [focused tests](../tests/test_pet_mad2.py) use
[frozen arrays](../tests/fixtures/pet_jax/README.md) for the smooth attention
weights and derivatives. XS uses a four-atom periodic Ni₂Bi₂ cell at target 16
with `solver="upstream"`. The test compares total energy, forces and stress
against published values on CPU float64 and Metal float32. The reference
records the generator version and omits the checkpoint digest.

For S and M, Metal checks the energy, one force component and one strain
derivative against the repository's independent float64 implementation
in polished mode. Synthetic inputs test the XS target range endpoints.
These checks establish implementation agreement on selected inputs only.
Long-time drift, general materials accuracy and pressure control remain open.

```bash
MLX_ENABLE_TF32=0 uv run --no-project scripts/worktree.py run python -B -m pytest \
  -p no:cacheprovider --run-data --run-gpu tests/test_pet_mad2.py
```

Select only the relevant checks locally. Missing checkpoints skip the
corresponding cases. The tables and timings below refer to v1.6.

## Version 1.6 baseline

| Model | Parameters | Cutoff | Published error in energy and force | Metal time for 64 Si atoms |
| --- | ---: | ---: | --- | ---: |
| `pet-mad-xs-v1.6.0` | 4.3 million | 7.5 Å | 15.01 meV/atom, 71.64 meV/Å | 6.4 ms |
| `pet-mad-s-v1.6.0` | 25.0 million | 8.0 Å | 9.62 meV/atom, 41.65 meV/Å | 11.5 ms |
| `pet-mad-m-v1.6.0` | 106.6 million | 8.5 Å | 8.10 meV/atom, 29.73 meV/Å | 42.0 ms |

`source` The errors are mean absolute errors against DFT on the MAD-1.6 test set,
from Table IV of [arXiv 2603.02089 v3](https://arxiv.org/abs/2603.02089).
Upstream calls S a good default for molecular dynamics (MD). The parameter counts
leave out the direct force and stress heads, which this runtime does not load.

## Get the weights

The v1.6 examples below use an existing converted package. To make one
from a [pinned v1.6 checkpoint](https://huggingface.co/lab-cosmo/upet/tree/ee840128e3f6d8bf1bc47963950939174643ee41/models),
choose an unused destination and run the converter explicitly.

```bash
size=xs   # or s, or m
model=results/models/pet_mad_${size}_v1_6_0
uv run --no-project scripts/worktree.py run python -B scripts/convert_pet_weights.py \
  --model "pet-mad-$size-v1.6.0" \
  --ckpt "$model/original/pet-mad-$size-v1.6.0.ckpt" --output "$model/mlx-fp32"
```

## Relax a crystal with ASE

`PETForceTerm` builds its own neighbor graph, so small and skewed cells need no
supercell. The complete stress tensor is available, so ASE can also relax the cell.

```python
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from mlx_atomistic import PETForceTerm, load_pet_package
from mlx_atomistic.ase import MLXCalculator

weights = load_pet_package("results/models/pet_mad_xs_v1_6_0/mlx-fp32")
atoms = bulk("Si", "diamond", a=5.6)
term = PETForceTerm(weights, atoms.numbers)
atoms.calc = MLXCalculator.from_force_terms(term)
BFGS(FrechetCellFilter(atoms)).run(fmax=0.01, steps=100)
print(atoms.cell.lengths() * 2**0.5)
```

With XS, the lattice constant becomes 5.44 Å. The measured value is 5.43 Å.

## Run molecular dynamics

The units are Å, ps, dalton and kJ/mol. The three constants in the example convert
between them.

```python
import mlx.core as mx
import numpy as np
from ase.build import bulk

from mlx_atomistic import PETForceTerm, load_pet_package
from mlx_atomistic.core import Cell
from mlx_atomistic.md import SimulationConfig, simulate_nve
from mlx_atomistic.units import BOLTZMANN_CONSTANT_KJ_MOL_K

weights = load_pet_package("results/models/pet_mad_xs_v1_6_0/mlx-fp32")
atoms = bulk("Si", "diamond", a=5.44, cubic=True) * (2, 2, 2)
masses = atoms.get_masses()
rng = np.random.default_rng(1)
spread = np.sqrt(100.0 * BOLTZMANN_CONSTANT_KJ_MOL_K * 600.0 / masses)
velocities = rng.standard_normal((len(atoms), 3)) * spread[:, None]
result = simulate_nve(
    mx.array(atoms.positions, dtype=mx.float32),
    mx.array(velocities, dtype=mx.float32),
    masses=masses,
    cell=Cell(atoms.cell.array),
    force_terms=PETForceTerm(weights, atoms.numbers),
    config=SimulationConfig(
        steps=500,
        dt=0.002,
        kinetic_energy_scale=0.01,
        force_to_acceleration_scale=100.0,
        boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K,
    ),
)
print(float(result.temperature[-1]))
```

Pass `active_indices` to apply the model to some of the atoms. The other atoms do not
enter it and get exactly zero force. `active_indices` alone is not an ML/MM coupling.

`mlx_atomistic.mlmm.CovalentMLMMForceTerm` couples a PET model to a classical system
with link atoms. The embedding is mechanical: the classical force field supplies all
interactions between the two regions. Electrostatic embedding does not exist for PET.
First remove the classical terms inside the active region with
`mlx_atomistic.prep.mlmm.strip_covalent_active_region`. Otherwise its energy counts
twice.
Give the class a `PETForceTerm` without `active_indices` and without periodic axes. Its
atomic numbers are those of the active atoms and then those of the link atoms. The
tests of this coupling use small synthetic PET models. There is no validation with the
released weights.

## Limits of the models

- **The energy zero differs from upstream.** MD and ASE leave out a constant
  composition energy for each element, because it would cost FP32 precision. Only
  energy differences at a fixed composition are comparable. `per_atom_energies`
  includes these constants. Their sum is the atomization energy that the model
  predicts.
- **The energy is not exactly invariant under rotation.** This belongs to the PET
  design. On the test systems of gate P6, a rotation changed the XS energy by up to
  7.4 meV/atom and an inversion by up to 18 meV/atom. The independent FP64
  implementation gives the same changes. For S the largest change was 5.3 meV/atom,
  and for M 2.7 meV/atom.
- **There is no dispersion correction.** The models follow r2SCAN and add no van der
  Waals term. No gate covers liquid water or other systems that dispersion holds
  together, so this runtime makes no claim about them.
- **Very short distances are unreliable.** `source`
  [Upstream issue 183](https://github.com/lab-cosmo/upet/issues/183) shows two nitrogen
  atoms of a N2H2 arrangement at 0.04 Å. The S model pulls them together. Do not use
  these models for collisions or for random starting structures with overlapping atoms.
- **Constant pressure is not supported.** `supports_npt` is false, and `simulate_npt`
  rejects the term. A Monte Carlo volume move needs a new graph for each trial cell, and
  no test covers that. The virial and the ASE stress are correct and tested.
- **ASE rejects one or two periodic axes.** `PETForceTerm` itself supports slabs
  through `pbc=(True, True, False)`.
- **MLX cannot differentiate through the term.** `mx.grad` raises an error, because the
  graph is built on the host. Use `energy_forces_virial`.

## Precision on Metal

Some Apple GPUs round the inputs of matrix products to TF32 by default. TF32
keeps only 10 bits of precision. With this rounding, PET-MAD-XS had errors of up to
2.1 × 10⁻³ eV/atom and 1.2 × 10⁻² eV/Å on 12 structures, and MLX gave no warning.

PET now checks the running MLX once and uses FP32 products when they are needed. The
default settings are therefore accurate. `MLX_ENABLE_TF32=0` turns the rounding off for
the whole process. PET does not need it, but AceFF and BioEmu-2 gates still ask for it.
Both settings pass gate P7.

## Memory with many different structures

MLX keeps freed Metal buffers and reuses them only for requests of nearly the same
size. A loop over structures of different sizes therefore fills the memory. With arrays
of the M size, 200 structures filled 105 GB on a Mac with 128 GB. MD of one system is not
affected.

Set a limit around such a loop and restore the old one afterwards:

```python
import mlx.core as mx

previous = mx.set_cache_limit(8_000_000_000)
try:
    for structure in structures:
        evaluate(structure)
        used = mx.get_active_memory() + mx.get_cache_memory()
finally:
    mx.set_cache_limit(previous)
    mx.clear_cache()
```

- `mx.get_peak_memory()` counts active memory only. Watch active plus cached memory.
- `current-verified` With a limit of 8 GB, the 200 structures stayed at 8.7 GB. A limit
  of 2 GB was as fast. Extra calls of `mx.clear_cache()` inside the loop brought no gain.
- `source` MLX 0.33.0 empties its cache when it reaches its limit of 499,000 buffers.
  `current-verified` 800,000 new buffers caused no error.

## Neighbor graph

The classical neighbor lists hold at most one image of each pair. PET needs all images,
so it uses a separate graph in `mlx_atomistic.mlip_graph`.

1. **Candidates.** A search on the host in FP64 lists every image within the cutoff plus
   a skin of 0.5 Å. The list is reused until a bound on the motion of atoms and cell
   fails.
2. **Kept edges.** On every evaluation, each atom gets its own cutoff that holds a target
   number of neighbors, 16 for XS, 24 for S and 32 for M. An edge stays if it is shorter
   than the mean cutoff of its two atoms.

The array widths grow in fixed steps when more edges are kept. A structure with more than
1,024 candidates or 256 kept edges for one atom raises an error and is never cut off.

The search for the cutoffs has two modes. The upstream code stops slightly early, so its
forces differ from the exact derivative of the energy. `solver="polished"` is the default
and removes this difference. `solver="upstream"` reproduces the published values.

## Results

All limits were frozen before the first run with trained weights. No limit changed
afterwards. `current-verified` at `cdd021c` with MLX 0.33.0 on an Apple M5 Max. P8 and P9
of S and M ran once, with default MLX settings.

| Gate | Check | XS | S | M |
| --- | --- | --- | --- | --- |
| P0 | Checkpoint and conversion, byte for byte | Pass | Pass | Pass |
| P1 | Graph edges against a brute-force search | Pass | Pass | Pass |
| P2 | FP64 NumPy implementation against upstream values | Pass | No values exist | No values exist |
| P3 | MLX in FP64 against the NumPy implementation | Pass | Pass | Pass |
| P4 | MLX in FP32 on the CPU | Pass | Pass | Pass |
| P5 | Forces and strain against energy differences | Pass | Pass | Pass |
| P6 | Translation, permutation, wrapping, supercell, padding | Pass | Pass | Pass |
| P7 | FP32 on Metal, with and without TF32 | Pass | Pass | Pass |
| P8 | Energy conservation in MD on Metal | Pass | Pass | Pass |
| P9 | Errors against DFT on Metal | Reported | Pass | Pass |

**FP32 on Metal, gate P7.** The table holds the largest error on 12 molecules and
crystals. The reference is upstream for XS and MLX in FP64 for S and M.

| Model | Energy, eV/atom | Force, eV/Å | Stress, eV/Å³ | Limits |
| --- | ---: | ---: | ---: | --- |
| XS | 1.1 × 10⁻⁶ | 1.2 × 10⁻⁴ | 5.2 × 10⁻⁷ | 2 × 10⁻⁵, 2 × 10⁻³, 2 × 10⁻⁴ |
| S | 7.3 × 10⁻⁷ | 1.0 × 10⁻⁴ | 3.5 × 10⁻⁷ | 2 × 10⁻⁵, 2 × 10⁻³, 2 × 10⁻⁴ |
| M | 1.0 × 10⁻⁶ | 1.5 × 10⁻⁴ | 5.5 × 10⁻⁷ | 5 × 10⁻⁵, 3 × 10⁻³, 3 × 10⁻⁴ |

**Energy conservation, gate P8.** 64 silicon atoms near 300 K without a thermostat. The
drift is the upper 95% bound for each atom, and its limit is 0.005 kJ/mol/ps. The ratio
compares the energy fluctuation at two time steps. It is 4 for a second-order integrator,
and the allowed range is 3.0 to 4.5.

| Model | Time steps | Length of each run | Largest drift bound, kJ/mol/ps | Ratio |
| --- | --- | ---: | ---: | ---: |
| XS | 2 and 1 fs | 10 ps | 9.9 × 10⁻⁵ | 4.02 |
| S | 4 and 2 fs | 10 ps | 2.5 × 10⁻⁴ | 3.98 |
| M | 4 and 2 fs | 6 ps | 1.3 × 10⁻⁴ | 3.99 |

**Errors against DFT, gate P9.** The structures are a fixed random sample of the 23,671
structures in the MAD-1.6 test set. Brackets hold 95% intervals. For S and M, the
published force error must lie inside the interval.

| Model | Structures | Energy, meV/atom | Published | Force, meV/Å | Published |
| --- | ---: | --- | ---: | --- | ---: |
| XS | 6,000 | 15.59 [14.42, 16.85] | 15.01 | 71.38 [70.00, 72.93] | 71.64 |
| S | 4,000 | 9.74 [8.58, 11.06] | 9.62 | 41.57 [40.41, 42.71] | 41.65 |
| M | 1,500 | 9.46 [6.78, 12.90] | 8.10 | 30.85 [29.34, 32.38] | 29.73 |

What these gates do not show:

- S and M have no upstream reference values. Their FP64 reference is the NumPy
  implementation in this repository. Upstream values confirm it for XS only.
- P9 for M rules out large errors only. A true force error 5% above the published one
  would still pass about half of the time.
- No gate compares with experiment. The gates check the port and not the training of the
  models.

## Speed and memory

`current-verified` Median time in ms for energy and forces of silicon in FP32, with a
reused graph. The Mac ran on AC power in automatic power mode with other programs open.
Metal times varied by up to 60% between runs, so treat them as approximate.

| Atoms | XS Metal | XS CPU | S Metal | S CPU | M Metal | M CPU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 6.4 | 19.2 | 11.5 | 74.6 | 42.0 | 189 |
| 216 | 12.0 | 59.8 | 33.9 | 222 | 97.3 | 555 |
| 512 | 22.3 | 179 | 85.9 | 513 | 240 | 1,281 |
| 1,000 | 70.9 | 337 | 253 | | | |

Active plus cached Metal memory at 512 atoms was 2.6 GB for XS, 4.7 GB for S and 7.4 GB
for M. Building the graph takes about 20 to 30 ms for 1,000 atoms and happens on the
host.

## Run the gates

The tests with random weights run by default and need no download. The gates need the
checkpoints in `original/`. Gate P9 also needs `mad-1.6-r2scan-test.xyz` from
[Materials Cloud record ffd5a-1hc37](https://archive.materialscloud.org/records/ffd5a-1hc37)
in `results/models/mad_1_6_r2scan/`. `source` The dataset license is CC-BY-4.0.

```bash
# XS, S and M on the CPU
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -s -rs --run-data tests/test_pet_gates.py tests/test_pet_size_gates.py

# XS on Metal, then S and M one at a time
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -s -rs --run-data --run-gpu tests/test_pet_metal_gates.py
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -s -rs --run-data --run-gpu tests/test_pet_size_gates.py -k size_s
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -s -rs --run-data --run-gpu tests/test_pet_size_gates.py -k size_m
```

A skipped gate is not a pass. The option `-rs` lists skipped tests with the reason.
