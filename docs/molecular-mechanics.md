# Molecular Mechanics Core

The MD engine now supports a programmatic molecular mechanics surface. It is not
a complete AMBER/CHARMM feature clone yet, but it is no longer limited to an LJ
fluid demo.

## Topology

`Topology` stores validated atom connectivity:

```text
bonds      shape (n_bonds, 2)
angles     shape (n_angles, 3)
dihedrals  shape (n_dihedrals, 4)
impropers  shape (n_impropers, 4)
exclusions shape (n_exclusions, 2)
charges    shape (n_atoms,)
```

`Topology.from_sequences(...)` is the intended v1 construction helper. Bonded
pairs are excluded from nonbonded interactions by default. Dihedral endpoints are
used as default 1-4 pairs for optional LJ/Coulomb scaling.

## Force Terms

Supported terms:

- `LennardJonesPotential`
- `CoulombPotential`
- `NonbondedPotential`
- `HarmonicBondPotential`
- `HarmonicAnglePotential`
- `PeriodicDihedralPotential`
- `ImproperDihedralPotential`
- `RBDihedralPotential`
- `PositionalRestraintPotential`

All terms implement `energy_forces(positions, cell=None, pairs=None)` and can be
passed together to `simulate_nve()` or `simulate_nvt()`.

## Nonbonded Rules

LJ and Coulomb support topology-aware nonbonded pairs:

- bonded-pair exclusions
- explicit exclusions and nonbonded exception overrides
- optional 1-4 scaling / overrides
- direct cutoff support
- orthorhombic periodic minimum-image behavior

`PMEConfig` supports PME assignment orders `2`, `4`, and `5`. Prepared artifacts
must carry explicit PME arrays/metadata before the runtime PME path is accepted;
unsupported or partial PME requests still fail closed.

PME charge handling is explicit:

- `reject_non_neutral` is the default and the backward-compatible behavior for
  existing artifacts without a policy field;
- `uniform_neutralizing_plasma` opts into the OpenMM-compatible scalar
  background correction for charged periodic systems;
- unknown policies, metadata/array disagreement, and charged reject-mode
  artifacts are errors.

`PMEExecutionPlan` owns the reciprocal state that is invariant for a fixed
cell. A plan has an inspectable fingerprint, setup/reuse counters, estimated
resident bytes, and strict validation across cell, mesh, alpha, cutoff,
assignment order, deconvolution, Coulomb constant, dtype/backend/device, and
background policy. `NonbondedPotential.bind_pme_plan(...)` binds one plan to
all PME force scopes; unbound direct API calls retain one-shot behavior. No
process-global PME cache is used.

The PME readiness check (`pme_readiness_report`) reports systems above 100,000
atoms or 1,048,576 mesh points as blocked. It does not choose the neighbor
backend. Large lazy-topology PME uses shared compact neighbors for LJ and
direct-space Coulomb and refuses a dense fallback. The
[engine guide](./metal-interaction-engine.md#when-a-run-uses-this-engine) lists
which backend a prepared run selects. Historical validation reports may record
the earlier `mlx_cell_blocks` representation; the physical PME contract is
unchanged. Two measured workloads now anchor this boundary:

- the 94,232-atom charged AMBER20 JAC envelope with explicit
  `uniform_neutralizing_plasma`, documented in
  [`scalable-charged-pme-runtime-m5max.md`](./benchmarks/scalable-charged-pme-runtime-m5max.md);
- the neutral 92,001-atom GPCRmd 729 CHARMM membrane fixture with
  `reject_non_neutral`, independent parity, bounded source-protocol NVT, and
  checkpoint restart, documented in
  [`gpcrmd-729-pme-runtime-m5max.md`](./benchmarks/gpcrmd-729-pme-runtime-m5max.md).

These are workload-specific fixed-cell results. Production NPT/cell changes,
analytic PME virial, triclinic PME, production-length stability, and broad
membrane readiness remain outside this boundary.

`NonbondedPotential` is the production-oriented direct pair path. It combines
mixed LJ and direct Coulomb terms, supports explicit nonbonded exceptions and
independent LJ/Coulomb 1-4 scaling, and reports component energies as
`nonbonded.lj` and `nonbonded.coulomb` in MD diagnostics.

## Bias a distance without changing the bond list

Adding a bond to a prepared system excludes that pair from ordinary
nonbonded interactions, even when the bond's spring constant is zero.
Keep the physical bonds and exceptions intact. Add the umbrella as a
separate force term.

Use zero-based indices in the **runtime order of the actual force term**.
Choose real atoms from `bundle.system`. The builder moves virtual sites after
the real atoms, so an index from `prepared` can point to a different atom at
runtime. This example assumes exactly one real atom named C1 and one named
C9, with ordinary Lennard-Jones and Coulomb interactions between them.
It converts a spring constant of 20 kcal/mol/Å² to kJ/mol/Å².

```python
from mlx_atomistic.enhanced_sampling import HarmonicCVBiasPotential
from mlx_atomistic.forcefields import NonbondedPotential
from mlx_atomistic.prep import build_mlx_simulation_bundle

bundle = build_mlx_simulation_bundle(prepared)
(nonbonded,) = (term for term in bundle.force_terms if isinstance(term, NonbondedPotential))
names = bundle.system.atom_names
(i,) = (index for index, name in enumerate(names) if name == "C1")
(j,) = (index for index, name in enumerate(names) if name == "C9")
bias = HarmonicCVBiasPotential.for_nonbonded_distance(
    (i, j), nonbonded=nonbonded, center=3.0, spring_constant=20.0 * 4.184
)
biased_terms = (*bundle.force_terms, bias)
```

Pass `biased_terms` as the MD force terms and keep the original cell for
minimum-image distances. With `run_umbrella_window`, pass
`base_force_terms=bundle.force_terms` and `restraint=bias` so the spring
is added exactly once. For an unbiased control use `bundle.force_terms`.

This opt-in constructor requires `lambda_lj` and `lambda_electrostatics` to
equal 1. It checks the supplied `NonbondedPotential` once for exclusions,
exceptions, non-unit 1-4 scaling and atom or type NBFIX overrides. It cannot
verify other force terms, cutoffs or charge values. Passing the inner
`potential` of a `PairRestrictedNonbondedPotential` cannot establish that
the wrapper's pair list includes `(i, j)`.

Callers that bypass `for_nonbonded_distance` receive no such check. For a
deliberate restraint on a bonded or modified pair, use
`HarmonicCVBiasPotential(DistanceCV((i, j)), center=3.0, spring_constant=83.68)`
with `DistanceCV` from `mlx_atomistic.enhanced_sampling`.

## Check that hidden states mixed under a bias

A distance or torsion bias can sample its own coordinate well while a
slower motion stays stuck. MBAR can then converge, neighboring windows can
overlap and two starts can agree on a wrong profile. None of these tests
looks at the slower motion.

If you know that motion and the bias depends on one coordinate alone, there
is a direct test. At a given value of the coordinate, every window and every
start must show the same share of each hidden state.
`diagnose_hidden_state_mixing` compares those shares, counts lasting
passages in both directions and looks for drift.

This example assumes that `records` holds one entry for each run. `distance`
is the biased coordinate in Å and `torsion` is the hidden one in radians, with
any number of full turns.

```python
import numpy as np

from mlx_atomistic.enhanced_sampling import (
    HiddenStateRun,
    diagnose_hidden_state_mixing,
    wrap_periodic_angle,
)


def torsion_state(angle):
    """Label the cores around 0 and pi as 0 and 1, and all other angles -1."""
    if not np.all(np.isfinite(angle)):
        raise ValueError("torsions must be finite")
    turn = np.abs(wrap_periodic_angle(angle))  # 0 at 0 and at 2 pi, pi at pi
    return np.where(turn < 0.7, 0, np.where(turn > 2.4, 1, -1))


runs = [
    HiddenStateRun(
        start=record.start,
        window=record.window,
        coordinate=record.distance,
        state=torsion_state(record.torsion),
        sample_interval=0.5,
    )
    for record in records
]
result = diagnose_hidden_state_mixing(
    runs,
    coordinate_edges=np.arange(3.0, 6.01, 0.25),
    population_tolerance=0.15,
    min_effective_samples=100,
    min_passages=12,
    min_dwell_samples=4,
)
print(result.verdict)
for reason in result.reasons:
    print(reason)
```

- **`pass`**: at least two starts each cover every bin. In each bin the full
  range over the starts, with its error bars, fits the tolerance. Shared bins
  link all windows, and the windows linked in a bin agree in the same way. The
  halves of the runs agree, and each start crossed often enough in both
  directions.
- **`conflict`**: parts of the data that agree in a mixed ensemble differ by
  more than the tolerance and their own error bars. This includes a start, a
  window or a run whose own halves differ. Longer runs help only if the hidden
  state starts to cross. Otherwise bias the hidden motion as well.
- **`insufficient`**: the data cannot decide. One start alone always gives
  this result unless its own data already conflict.

Only changes of the hidden state that show inside the reported range support a
pass. A run that stays in one core there, or that is always between the cores,
supports none, but it can still reveal a conflict. A range in which the state
never changes therefore stays `insufficient`, even if one state is truly
dominant there. No run counts for more than its number of changes in the range.

The links between windows are planned from the amount of evidence, before any
share is compared. Other overlaps are screened for a conflict, but a small
difference there that stays unresolved does not block a pass.

`result.comparisons` lists what a pass requires and every conflict, with
confidence limits. `result.runs` lists effective samples and passages for each
run. With a `sample_interval` it also gives the time between independent
observations.

**Choose the criteria for your system before you look at the result.** The
numbers above are placeholders, and the function has no defaults for them.

- Cover only the range that you will report. The verdict holds for all of it
  or for none, so analyze a narrower range separately.
- Two shares near one half typically need `4 / population_tolerance**2`
  effective samples each to agree. That is about 180 here, and more with many
  bins or starts.
- With `n` passages in each direction, a two-state free-energy difference
  has an error of about `kT * sqrt(2 / n)`. Twelve give 0.24 kcal/mol at
  300 K. The error bars run narrow when a run holds only a few passages, so
  do not set this number low.
- `min_dwell_samples` counts frames inside a core during one visit. Frames
  between the cores do not count.
- The bias still varies inside a bin and shifts the shares slightly. Wide
  bins can therefore show a conflict between windows that did mix.

Pass consecutive frames without gaps, with the same spacing in every run. The
function can check a supplied `sample_interval`, but it cannot detect a gap.
Give every independent run its own start identifier. Parts of one trajectory
are one run, and a copy with new velocities is independent only if it has
lost the memory of its starting structure.

To compare the final result from each start as well, pass `start_estimates`
as `{start: (value, standard_error)}` with an `estimate_tolerance`. For a
periodic coordinate, set `coordinate_period`.

The function reads recorded values only and writes nothing. It cannot find a
slow motion that you did not record, and it does not flag a run with too few
effective samples to test. A pass covers the named hidden state and the chosen
range of the coordinate.

## Force-Field Imports

The native importers in `mlx_atomistic.prep` return a `PreparedSystem`. They
accept AMBER topology and restart files, CHARMM PSF files with parameters
and coordinates, or a GROMACS topology with GRO coordinates. Expand GROMACS
preprocessor directives before import.

This example uses the small periodic GROMACS fixture from the checkout.
The importer converts GRO distances from nanometers to angstroms. Specify
the real-space cutoff in the prepared system's length unit.

```python
from mlx_atomistic.prep import (
    build_mlx_simulation_bundle,
    configure_prepared_pme,
    import_gromacs_top_gro,
)

prepared = import_gromacs_top_gro(
    top_path="tests/fixtures/gromacs/native-mini.top",
    gro_path="tests/fixtures/gromacs/native-mini.gro",
)
periodic = configure_prepared_pme(prepared, cutoff=9.0)
bundle = build_mlx_simulation_bundle(periodic)
config = bundle.simulation_config(dt=0.001, steps=2)
```

`configure_prepared_pme` returns a new system and requires an orthorhombic
cell. The cutoff must fit within half the shortest box length. The bundle
provides the system, force terms, constraints and units. For molecular NPT,
pass `molecule_ids=bundle.system.molecule_ids` to `simulate_npt` so each
molecule moves as a unit during a volume proposal. The
[production artifact checks](./production-md.md#production-artifact-contract)
apply separately.

CHARMM and GROMACS coordinates must list atoms in topology order. The importer
compares atom names and refuses a file whose order differs. Another naming
convention, such as `HN` and `H`, is accepted with a warning, and the topology
name is kept. Names give no evidence where labels coincide. Atoms that share a
name within a residue, and residues with identical atom names, cannot be told
apart this way. Check their order in the source files.

Force-field files may list types that the system does not use, such as GROMACS
virtual sites and massless types. The import fails only when an atom uses one.
A type with zero LJ well depth may have zero size, as for polar hydrogens in
AMBER. A PSF with the `CHEQ` flag is read as a fixed-charge topology when its
electronegativity column is zero. Drude PSF files are refused.

A CHARMM improper is supported in its harmonic form, with multiplicity 0. The
import fails when the topology uses an improper with another multiplicity.

Catch `mlx_atomistic.prep.TopologyImportError` for import failures. Use
`category` and `codes` to distinguish missing files, malformed records and
unsupported terms. The exception carries `path`, `line_number` and `section`
when available. Existing reports can continue to use `blocker_string`.

### Default restraint selection

Each imported atom belongs to one of the ligand, water, ion, lipid and receptor
masks. A listed residue name decides first. Other solvent is recognized only
when the file identifies it:

- Water is a neutral molecule of one oxygen bonded to two hydrogens. It may
  carry a recognized virtual site.
- An ion is an unbonded atom of a known ionic element with the matching integer
  charge, such as `Na+` or `CAL`.
- `CHL1` is a lipid when its composition is cholesterol.

All remaining atoms are receptor, and `restraint_mask` selects them for staged
equilibration. The masks add no constraint. They decide only which solver
handles the same pairs and lengths.

Two consequences need a check before a run. A structural ion bound to a protein
is an ion and is not restrained. Cosolvents, neutral single atoms, ions with
scaled charges and lipids under other names stay restrained. To choose the atoms
yourself, set `restraint_mask` with
`dataclasses.replace(prepared, restraint_mask=mask)`. Later steps keep that
choice.

### Import checks on large inputs

`current-verified` on 2026-12-19. At `6771298`, AMBER topology records
are converted as they are read, keeping the source line available for
errors. Each section must declare its format before data. Duplicate
sections and duplicate format directives raise `TopologyImportError`.
The CHARMM PSF reader checks charge and mass without allocating
a NumPy array per atom. For each input below, all 75 prepared arrays
matched `88f8c52` in name, dtype, shape and bytes. The comparison covered
ten source files. It checks compatibility with the earlier importer.

`project-derived` timings on an M5 Max in Low Power Mode. Four fresh CPU
processes per revision imported all four systems in the order shown.
The revisions ran in order BAABABBA, with A at `88f8c52` and B at `6771298`.
Each value is a median. Timing covers the public import calls and excludes
interpreter startup and fingerprinting.

| System | Atoms | A | B |
| --- | ---: | ---: | ---: |
| AMBER JAC | 23,558 | 0.370 s | 0.289 s |
| AMBER FactorIX | 90,906 | 1.453 s | 1.033 s |
| AMBER Cellulose | 408,609 | 9.905 s | 7.176 s |
| CHARMM GPCRmd 729 | 92,001 | 2.229 s | 2.159 s |
| Sum of import times per process | | 13.946 s | 10.643 s |

Median process peak resident memory fell from 1.216 to 1.001 GB. A prior
comparison at `7a8df14` had reached 1.748 GB while holding both raw tokens
and parsed values. The local source hashes, outputs and timings are in
`results/validation-d29dba3/imports/`. These measurements cover file
import only. [MD timings](./benchmarks/md-performance-decisions-m5max.md#dhfr-npt-integration-check)
are measured separately.

## Energy Decomposition

NVE and NVT results expose:

```text
potential_energy
potential_energy_by_term
```

`potential_energy` is the total potential energy. `potential_energy_by_term` maps
term names such as `bond`, `angle`, `dihedral`, `coulomb`, and `lj` to dense
per-step energy series.

PME component diagnostics additionally expose real, reciprocal, self,
exclusion/exception, and named `nonbonded.coulomb_background` contributions.
For fixed cell the uniform-background component changes scalar energy and has
zero coordinate force; it must not be interpreted as an analytic virial.

The diagnostic helper `summarize_md_result()` includes final and mean term-energy
summaries for notebook and benchmark output.
