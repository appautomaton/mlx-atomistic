# Production MLX MD Boundary

`mlx_atomistic` keeps the simulation engine lightweight. Core installs only MLX,
NumPy, and SciPy. Optional extras may parse chemistry/topology files or visualize
results, but `mlx_atomistic` owns trajectory generation.

## Dependency Extras

- `mlx-atomistic`: core MLX engine and reduced/physical-unit kernels.
- `mlx-atomistic[prep]`: topology/parameter import plus ligand chemistry/file
  parsing helpers. These tools do not run MD.
- `mlx-atomistic[viz]`: notebook visualization and trajectory analysis.

## Native Zero-OpenMM Preparation and CLI

`mlx_atomistic.prep.builder` prepares production `PreparedSystem` artifacts
directly from raw PDB, mmCIF, XYZ, SDF, MOL2, or SMILES inputs using only
Python, NumPy, SciPy, and MLX. No OpenMM, gemmi, or RDKit installation is
required for standard protein preparation, and optional gemmi or RDKit hooks
are used only when installed.

- **Structure cleaning and protonation:** `load_structure()`,
  `clean_structure()`, and `add_hydrogens()` select highest-occupancy altlocs,
  strip non-protein hetero records unless kept, detect disulfide bridges and
  missing loops, rebuild missing sidechain atoms and terminal `OXT`, add
  optional `ACE`/`NME` caps, and assign pH-dependent or explicit per-residue
  protonation states such as `{("A", 221): "GLH"}`.
- **Native XML force-field matching:** `XMLForceField` parses OpenMM-format
  XML force fields directly, including bundled AMBER `amber14/protein.ff14SB.xml`
  and `amber14/tip3p.xml` under `src/mlx_atomistic/prep/ff_data/` as well as
  user-supplied CHARMM36 XML files (`<CustomTorsionForce>`, `<Script>` improper
  tables, Urey-Bradley, CMAP, and `<LennardJonesForce>` NBFIX overrides).
  `charmm_residue_to_xml()` converts custom CHARMM `.rtf`, `.str`, and `.prm`
  residues into OpenMM-format XML.
- **Solvation, ionization, and small molecules:** `solvate_and_ionize()` tiles
  the bundled 216-water TIP3P box (`tip3p_box_216.json`), removes steric
  clashes, neutralizes net charge, and adds physiological salt.
  `prepare_molecule_from_file()` and `prepare_molecule_from_smiles()` build
  neutral or charged small-molecule inputs for MLIP or QC workflows.
- **End-to-end pipeline and CLI:** `prepare_pdb()` runs the full raw-PDB to
  `PreparedSystem` pipeline. The `mlx-atomistic` command-line tool exposes
  `mlx-atomistic prep`, `mlx-atomistic run` (including `--staged`
  minimize, heat, equilibrate, and production), and `mlx-atomistic inspect`.
  Both `mlx-atomistic run` and the Python runners (`Simulation`, `run_mlx`,
  `run_staged_protocol`, `run_steered_mlx`, and `run_ligand_receptor_replicas`)
  run purely in memory by default and write files only for explicitly provided
  output paths (`--out`, `--dcd-out`, `--thermo-log-out`, `--checkpoint-out`,
  `--topology-out`, `--equilibrated-out`, or `--summary-out`).

### Tell small molecules apart before you rank them

`prepare_molecule_from_file()` keeps a geometry and a net charge. Two
stereoisomers drawn with opposite wedges then look the same, and so do a
neutral amino acid and its zwitterion. Before you compare or deduplicate
ligands, read each record with
[`read_molfile_record()`](../src/mlx_atomistic/prep/builder/_molfile.py). It
keeps the formal charge of every atom and the direction of every stereo bond.

```python
from pathlib import Path

from mlx_atomistic.prep import read_molfile_record

unique = {}
for text in Path("ligands.sdf").read_text().split("$$$$\n"):
    if not text.strip():
        continue
    try:
        record = read_molfile_record(text)
        unique.setdefault(record.comparison_key(), record)
    except ValueError as error:
        print("set aside:", text.splitlines()[0], error)
```

- **Geometry.** `record.molecule` holds the usual input for QC, MLIP and MD,
  with the same atom order.
- **Unknowns.** `record.unresolved` lists what the file leaves open or what
  the reader does not interpret. Examples are an "either" bond, an isotope, a
  radical or an aromatic bond type. Such a record can be read, but
  `comparison_key()` refuses it.
- **Comparison.** Equal keys mean the same charges, bonds, stereo marks and
  coordinates. Different keys do not prove different molecules, because
  conformers and other drawings of one molecule differ too. For files with
  another atom order, pass the known mapping as `atom_order`.
- **Scope.** Only V2000 records are supported. The reader does not work out
  chirality, add implicit hydrogens or enumerate tautomers. An unmarked bond
  means that the file says nothing about its stereochemistry.

## Interactive In-Memory `Simulation` Runtime

For interactive and multi-segment workflows, `mlx_atomistic.Simulation` (and
`mlx_atomistic.prep.simulation_from_prepared`) keeps live MLX PRNG keys,
barostat RNGs, forces, neighbor lists, and compiled Langevin blocks hot across
segments without writing any files or directories by default.

### Inspect a segment and continue

Run these two blocks in the same Python interpreter or notebook kernel. The
two-atom fixture uses reduced units. For a production run, supply the actual
`PreparedSystem`, set `require_production=True` and use the intended protocol.

```python
from mlx_atomistic.prep import simulation_from_prepared, synthetic_prepared_system

sim = simulation_from_prepared(
    synthetic_prepared_system(), ensemble="nvt", temperature=1.0, seed=17,
    sample_interval=5, diagnostic_interval=1,
)
first = sim.run(7)
print(first.end_step, sim.summary()["diagnostics"]["latest"])
```

At this point the integrator is idle. Inspect the current positions through
`sim.inspect().state.positions`. To advance six more steps after inspection,
reuse the same object.

```python
assert sim.step == first.end_step == 7
second = sim.run(6)
assert second.start_step == 7 and second.end_step == 13
assert second.retained_frames == 0
```

The interpreter owns the live state. A new process cannot recover it from a
shared Python environment. `sim.checkpoint()` creates an in-memory restart
point. Only an explicitly exported checkpoint can survive process exit.

Resume a session checkpoint with `Simulation.from_checkpoint`. Provide the
same force terms, constraints and virtual sites. If the session had a neighbor
manager, supply one with the same cutoff, skin, check interval, backend and
pair rules. The saved forces and neighbor cursor belong to that policy.
Resume a prepared or staged checkpoint with `run_mlx(resume_checkpoint=...)`.
These two entry points verify different restart records. A session or prepared
NVT checkpoint without its boundary checksum requires a fresh start.

Each ordinary neighbor update checks the displacement from the build positions
before reusing a Verlet list. A single move can exceed half the skin even
after a series of small moves. The configured `check_interval` remains part
of the restart policy, but a value above one never skips this check. A
compiled Langevin block checks every proposed step on device. If any step
exceeds the active list's margin, the integrator replays the block from its
starting state with per-step checks.

Earlier versions could skip an interaction when `check_interval` exceeded
one and a pair entered the cutoff between checks. Resuming preserves the
saved forces. If an earlier run may have missed a pair, restart from a
known valid state.

A session checkpoint identifies the complete model of these built-in terms.

| Term | Inputs that must match |
| --- | --- |
| PET, MACE, AceFF, `MLIPForceTerm` with `BehlerParrinelloMLP`, and the ML/MM terms | Parameters, elements, active atoms, periodic axes and model settings |
| `PeriodicDFTForceTerm` | Pseudopotential content, symbols, grid, cutoff, k-points, functional, SCF settings, default cell and length unit |

Session checkpoints of these terms from earlier versions stop at resume. They
do not record which model produced the saved forces, so start those runs again.
Checkpoints of other terms are unaffected. A custom callable or model object is
still compared by its class name only. A periodic DFT term with a custom
functional can be saved but not resumed.

The density history of a periodic DFT term is not saved. The first SCF after a
resume starts cold, so expect agreement with an unbroken run within the SCF
convergence and not identical steps. The same holds for `QCForceTerm` and
`KSForceTerm` with
[`reuse_previous_scf=True`](runtime-boundaries.md#starting-from-the-previous-geometry).
Resume such a run with the same setting. Checkpoints of runs without it stay
valid.

For an independent analysis process, attach a
[shared-memory trajectory reader](md-shared-memory.md) before advancing.
The simulation owner keeps the live state and sends only requested samples.

### When memory pressure stops a run

During MD integration, the runtime rechecks the
[shared compute budget](runtime-boundaries.md#shared-compute-budget) after
about a second, at the next evaluation boundary with steps left to run.
This applies to `Simulation.run`, `simulate_nve`, `simulate_nvt`,
`simulate_npt`, `run_minimize_then_nvt`, `prep.run_mlx` and the runners below.
A long force evaluation, compiled block or exchange round can delay the
check. The timer skips minimization and never rejects the final step.

- NPT finishes a volume proposal and forwards its events first.
  `simulate_steered_nvt` and `prep.run_steered_mlx` finish accumulating
  steering work. The prepared runner uses the required steering memory
  request as its check when moving from equilibration to steering.
- `prep.run_ligand_receptor_replicas` checks the whole batch together at
  evaluations every 25 steps and before continuing from equilibration.
- `simulate_metadynamics_nvt` checks at evaluations between hill deposits.
  On a deposit step it finishes the hill and any scheduled grid snapshot
  first. `simulate_replica_exchange` waits until every replica has advanced
  and the entire swap round has been recorded.

#### Recovering after a refusal

- After a `Simulation.run` error, check `sim.advance_incomplete` first.
  If it is false, inspect `sim.step`. A refusal at a committed boundary
  preserves the state and random streams, even if a request for more memory
  fails after the final step. You can checkpoint that state or run only the
  remaining steps on the same object once memory is available.
- If `sim.advance_incomplete` is true, restore a checkpoint taken before
  the failed advance. A force evaluation can fail inside a step, including
  when periodic SCF stops for memory pressure. An SCF continuation can
  resume the electronic calculation alone. It cannot restore the MD step.
- For the direct and prepared calls above, a refusal at the timed MD check
  raises `MemoryError` with the last evaluated step and the longest observed
  interval between boundaries. Resumed steps use the checkpoint's
  numbering. Equilibration and production each count from
  zero. These calls return no partial trajectory or restart at that step.
  Start again from the original input or an earlier compatible checkpoint.
  Requested streams and reporters can already contain observations, so
  avoid appending duplicate samples when replaying. A sample alone cannot
  restore the random streams.
- Metadynamics updates the caller's bias in place. Completed hills remain
  after a refusal. To replay, restore the bias from the start of the run
  along with the original MD inputs. Depositing those hills twice changes
  the forces. For replica exchange, replay from the original ensemble and
  seed. A new call starts new random streams.

### Split a metadynamics run

`simulate_metadynamics_nvt` counts `pace` and `grid_snapshot_interval` in
absolute steps. The absolute step is `config.initial_step` plus the steps of the
call. With `pace=4`, hills fall on steps 4, 8 and 12 however you divide the run.

To continue, pass the final positions, velocities, step and time of the last
call together with its bias:

```python
from dataclasses import replace

state = first.result.final_state
second = simulate_metadynamics_nvt(
    state.positions, state.velocities,
    base_force_terms=terms, bias=first.bias, pace=4, masses=state.masses,
    config=replace(config, steps=5, initial_step=state.step, initial_time=state.time),
    thermostat=thermostat,
)
```

- Keep the Langevin seed. Its random stream follows `initial_step`. If you set
  `rng_step_offset`, take the new one from `first.result.thermostat_metadata`.
  Nosé–Hoover needs `chain_position` and `chain_velocity` from there.
- To store the bias between processes, use `bias.to_state_dict()` and
  `WellTemperedMetadynamicsBias.from_state_dict()`.
- Each call records its first and its last frame, so drop the repeated one when
  you join series. If a call stops on a deposit, its last energy comes before the
  hill and the first energy of the next call includes it.
- Constraints and compiled Langevin blocks can add FP32 rounding differences
  between a split run and one call.

A run that starts between two multiples of `pace` deposits its first hill after
fewer than `pace` steps. Earlier versions counted from the start of each call.
They placed the hills of such a run on other steps, and a call shorter than
`pace` placed none. Hills of calls that started on a multiple of `pace` are
unchanged. The same applies to snapshots and `grid_snapshot_interval`.

### Continue from another Python client

Use the optional local MD worker when the Python client needs to exit between
decisions. It owns one live `Simulation` for the current OS user. Importing
the package leaves the worker stopped. Direct Python and CLI runs work
independently of it.

Start a session in client A. This small example uses reduced units and CPU
float32. For a real input, pass a prepared system or an existing artifact
directory and set `require_production=True`. Set `device="gpu"` to require
Metal. The worker accepts scalar options from `simulation_from_prepared`
for NVT and Monte Carlo NPT.

```python
from mlx_atomistic.prep import service, synthetic_prepared_system

client = service.start(
    synthetic_prepared_system(), temperature=1.0, seed=17,
    sample_interval=5, diagnostic_interval=1,
)
print(client.session_id)
print(client.run(7)["step"])
```

Client A can exit. In client B, pass the ID printed above. If you lost it,
`service.current_session_id()` discovers the active owner. Verify the ID and
the returned state before changing or releasing it.

```python
from mlx_atomistic.prep import service

client = service.attach(session_id)
before = client.status()
assert before["step"] == 7
receipt = client.run(
    6, request_id="production-2",
    expected_step=before["step"], expected_revision=before["revision"],
)
assert receipt["step"] == 13
client.release()
```

For the same commands in a shell, use
`python -B -m mlx_atomistic.prep.service --help`. Use the same Python
environment and matching package sources in each worktree. A worker pins
its own source tree. Keep that checkout intact while the session is active.

- Commands are serialized. A busy mailbox rejects a second request. If the
  reply times out, the calculation may have advanced. Retry with the same
  request ID, original step, revision and options. The worker retains 16
  receipts. Older stale commands cannot advance the session.
- A `WorkerError` carries a `receipt`. A memory stop can leave committed
  progress. Check `status()` before continuing. An incomplete advance
  cannot be resumed. Release it and restart from a known good input.
- The worker retains no trajectory and sends bounded summaries only.
  In-memory inputs travel once through an anonymous pipe. The optional
  `max_working_set_bytes` bounds incoming array bytes and checks MLX active
  and cached memory at integration boundaries. It is not a process RSS cap.
- Use only with trusted clients under the same account. The control channel
  uses private POSIX shared memory and named semaphores on CPython 3.13.
  It creates no network listener or discovery file. It does not isolate
  clients from other programs running as the same user.
- `release()` discards the state. A lost owner raises `SessionLostError`.
  Attaching never recreates a calculation. The worker does not persist
  checkpoints or recover automatically after a crash.
- Cleanup after a crash needs Python's resource tracker, a helper process of the
  worker. If both are killed, for example with their process group, the private
  names stay registered. Status then times out and a new start reports an active
  worker, although the calculation is lost. No client removes these names,
  because a timeout does not prove that the owner is gone. Restarting the
  computer clears them.

### Choose what to retain before running

- `RetentionPolicy.none()` (the default) retains only the current state and a
  bounded scalar diagnostic summary.
- `RetentionPolicy.strict(max_bytes=...)` fails before advancing a segment if
  retained host NumPy frames would exceed the declared byte budget.
- `RetentionPolicy.ring(max_bytes=...)` retains the latest chronological frames
  within the byte budget.
- `RetentionPolicy.decimate(max_bytes=...)` keeps the first sample and doubles
  the stride through sample events whenever the buffer fills. It needs space
  for two frames. This changes only the retained history. The integrator and
  attached reporters keep their original cadence.
- `sim.estimate_export_bytes(fmt)` reports estimated payload bytes before
  exporting, and `sim.export(target, fmt=..., max_bytes=...)` writes DCD,
  compressed streaming NPZ, cold checkpoints, or JSON summaries only to an
  explicit path or in-memory stream.
- `Simulation` supports NVT, NPT (`barostat=MonteCarloBarostat(...)` or
  `CRescaleBarostat(...)`), and steered MD (`Simulation.steered(...)`) with
  explicit invalidation on `set_temperature`, `set_cell`, `set_force_terms`,
  and `minimize`.
- Steering without `reference_indices` pulls toward an absolute position.
  The live state and checkpoints then keep continuous coordinates, because
  wrapping the ligand would change its projection by a cell vector and add false
  work. Sampled frames and exports still follow `wrap_positions`, so resume from
  a checkpoint and not from a frame. Steering relative to a reference group wraps
  all coordinates as usual.
- Checkpoints of absolute steering from earlier versions hold wrapped
  coordinates. They resume, but the crossings and false work before the save
  cannot be reconstructed. Repeat such a run if the ligand crossed a cell face.
- `block_size` compiles several Langevin steps between neighbor checks for
  simple periodic runs without constraints. Systems with PME, exclusions or
  constraints use the per-step path. Read `langevin_block_size` and
  `langevin_block_fallback_reason` in the `nonbonded_report` of a run result to
  see which path ran.
- A run stops with `FloatingPointError` when its positions, velocities, forces,
  time or carried thermostat, cell or steering values are NaN or infinite. The check
  runs at each commit, which happens at least every `evaluation_interval`
  steps. The failed advance is not committed. The session then refuses its
  state, frames, exports and checkpoints, including frames kept before the
  failure.
  Restore a checkpoint taken before that run, then minimize the structure or
  reduce the time step.
- A nonfinite energy, temperature or pressure with a finite state does not stop
  a run. Diagnostics count it in `nonfinite_count`.
- Checkpoints with nonfinite restart values are refused when they are created,
  written or resumed. The history of volume proposals is an observation, so an
  infinite energy of a rejected proposal is kept. `run_mlx` stops before it
  writes a final checkpoint or trajectory archive, and `run_staged_protocol`
  before it writes an equilibrated system. Functions such as `simulate_nvt`
  return their raw arrays without this check.
- Observers are not transactional. DCD and XTC files, scalar logs and custom
  reporters receive events before the check at the end of the segment. After a
  failure they can hold samples of the failed advance, and an XTC file, log or
  custom reporter can hold nonfinite values. The DCD writer refuses such frames.

For a trajectory, pass `retention=RetentionPolicy.strict(max_bytes=budget)`
or `retention=RetentionPolicy.ring(max_bytes=budget)` when creating the
session. Import `RetentionPolicy` from `mlx_atomistic`. Inspect
`sim.summary()["frames"]` for the retained step range and dropped frame count.
Frames that were never retained or have been overwritten cannot be exported.
The retention budget covers frame storage. An export limit applies to the
encoded output. A capped NPZ export measures compressed bytes before opening
the destination, which takes an additional compression pass.

With decimation, `sample_event_stride` counts sample events, including any
requested off-grid final samples. NPZ preserves the actual steps and times.
DCD requires equally spaced steps and rejects an irregular series before
opening a file. Velocities are retained only with `retain_velocities=True`.

When you request `--out` or `--dcd-out`, the CLI prints one estimate to standard
error before opening any output. It shows the sample interval, frame and atom
counts, exact DCD bytes, and estimated NPZ bytes before compression for the
requested formats. Standard output remains valid JSON with `--json`. Use
`--max-trajectory-bytes` to reject an oversized plan before the run.

### Measure torsions after a fixed protocol phase

If the angles do not control the next step, run the phase in one call.
Use the sampling interval to set the observation times. Each new `run`
checks memory before advancing, and a long call still checks memory at
committed boundaries. A geometry calculation inside a reporter can fail
during an advance. Running it afterwards keeps a completed simulation
and its retained frames available if analysis needs more memory.

For a periodic prepared system, choose `frame_budget` for all samples,
including step zero on a new session. Supply zero-based atom quadruplets
from that system. This example keeps one block of angles at a time.

```python
from mlx_atomistic import RetentionPolicy, compute_dihedrals
from mlx_atomistic.prep import simulation_from_prepared

sim = simulation_from_prepared(
    prepared,
    ensemble="nvt",
    sample_interval=100,
    retention=RetentionPolicy.strict(max_bytes=frame_budget),
)
sim.run(40_000)  # 401 samples, including step zero

def measure_phase(frames, quadruplets, consume):
    for xyz, _, cells, steps, _ in frames.iter_chunk_views():
        consume(steps, compute_dihedrals(xyz, quadruplets, cell=cells))

measure_phase(sim.frames, quadruplets, consume)
sim.frames.clear()
```

The views share storage with the session. Finish using each block in
`consume` and budget separately for any results you keep. Clear the frames
only after all consumers succeed. If analysis runs out of memory partway
through, keep the completed frames. When memory is available, restart
the analysis with an empty accumulator to avoid counting blocks twice.

End a phase when a decision or a restraint change requires a pause.
Use a bounded reporter for analysis that must immediately affect the run.

### Review a long run without retaining its trajectory

The scalar summary uses online means and sample variances across all observed
diagnostics. Each field counts finite measurements separately. An unmeasured
pressure has count zero, while measured zero pressure is a valid observation.

For periodic systems, check `pressure_measured` before using a pressure value.
Atomic strain can stretch a constrained bond or move the parents of a virtual
site apart. In NPT, group each constrained pair and each site's parents in
the same molecule using `molecule_ids`. A grouped Monte Carlo session can
use the diagonal finite-difference oracle for virtual sites. The analytic
virial and C-rescale barostat do not support virtual sites.

Periodic NVE and NVT integrations have no molecular pressure groups.
For such systems with constraints or virtual sites, an explicit
`pressure_diagnostics=True` raises before integration. Automatic diagnostics
in `run_mlx` and `run_minimize_then_nvt` omit unsupported measurements and
record `pressure_diagnostics_reason` in the output metadata.

```python
from mlx_atomistic import RetentionPolicy
from mlx_atomistic.prep import simulation_from_prepared, synthetic_prepared_system

sim = simulation_from_prepared(
    synthetic_prepared_system(), temperature=1.0, diagnostic_interval=1,
    retention=RetentionPolicy.none(max_diagnostic_records=8, diagnostic_block_size=4),
)
sim.run(7)
sim.run(6)
energy = sim.diagnostics.summary()["stats"]["total_energy"]
print(energy["mean"], energy["sample_variance"])
print(sim.diagnostics.block_means())
print(sim.memory_usage())
```

A block spans four diagnostic events here and can cross a segment boundary.
The last eight individual observations and the last eight complete block means
are kept independently. Set `max_diagnostic_records=0` to keep just the latest
observation and aggregate statistics. A checkpoint restores integration state.
A new session starts fresh histories and statistics.

A fixed periodic cell is shared across frames as a read-only matrix view.
Frame admission reserves room for per-frame cells in case you change the
box later. Clear retained frames before switching between periodic and
nonperiodic systems so that all frames share the same box convention.

For a boundary check, pass `max_working_set_bytes` to `sim.run`. It counts
process-wide MLX active and cached bytes plus this session's projected NumPy
frame allocation, including unused capacity. It also includes declared
sample scratch and the [Interaction32 replacement schedule](runtime-boundaries.md#shared-compute-budget).
A ceiling that covered only the current schedule can now fail before the
first step. The first check precedes frame allocation. Subsequent checks
occur at most `evaluation_interval` steps apart.
On `MemoryError`, inspect `sim.step` and `sim.memory_usage()` before continuing
from the last committed step. The sampled peak excludes temporary allocations
between checks, other host allocations and OS swap.

### Follow hydrogen-bond paths without retaining frames

Bind candidate sites once for an intact, fixed-topology `PreparedSystem`.
Use the same atom order in the simulation. This example assumes the
system contains the specified oxygen. Choose a label from your own input.

```python
from mlx_atomistic import OnlineHBondPaths
from mlx_atomistic.prep import hbond_selection_from_prepared

sites = hbond_selection_from_prepared(prepared)
target = sites.atom(chain="A", residue_id=66, atom_name="OH")
query = sites.query(target=target, max_edges=3, distance_cutoff=3.3, angle_cutoff_deg=150)
snapshot = sim.inspect()
paths = query.evaluate(snapshot.state.positions, cell=snapshot.cell)
for start, end in zip(paths.offsets[:-1], paths.offsets[1:], strict=True):
    print(paths.triplets[start:end])

online = OnlineHBondPaths(query, stride_steps=100)
sim.run(1000, sample_interval=100, reporters=[online])
summary = online.summary()
print(summary.resolved, summary.unresolved, summary.path.fraction, summary.path.bounds)
```

The prepared selector combines bonds and distance constraints. By default
it selects N–H and O–H donors and oxygen acceptor candidates, excluding
flagged ions. Supply `donor_elements=("O",)` for oxygen donors only.
Review protonation and add or exclude acceptors explicitly with
`extra_acceptors` and `excluded_acceptors`. Use `HBondPathQuery` with
explicit index arrays for other role assignments. Rebind if the topology
changes. Automatic selection requires explicit hydrogens and a supported
real-atom layout.

- **Direction.** A path joins the acceptor of one bond to the identical
  donor atom on the next. Supply `sources=[start_atom]` to fix its start.
  Set `min_edges=max_edges` for an exact length. Every bond must be present
  in one frame. Different H atoms give separate paths. An internal water
  flag can also mark paths through both water and protein atoms.
- **Water bridges.** Set `kind="water_bridge"` and supply both endpoints.
  Each internal atom must be a water oxygen. Either direction of a bond
  is allowed, including one water accepting from two donors. Two donations
  from the same water require distinct H atoms. A bridge of order two has
  two waters and three edges. Rows always store donor, H, acceptor in
  that order even on a reverse traversal.
- **Geometry.** Defaults are D–A distance at most 3.5 Å and angle D–H–A
  at least 120° at H. With `distance_mode="hydrogen_acceptor"`, specify
  a suitable H–A cutoff. The angle uses the same periodic image as the
  distance. A path can cross the box and reach another image of the same
  molecule. Fixed-topology geometry alone cannot establish proton transfer.
- **Cost.** Each sample is staged on the CPU once, including from Metal.
  The search evaluates float64 distances in bounded blocks, starting at
  the target. The default limits are 2 million candidates, 4,096 distinct
  active edges, 100,000 traversal expansions, 256 paths and 64 MiB of
  workspace. Check `candidate_count` and `edge_count` on a typical frame.
  Shorter searches can reduce work substantially in bulk water.

A single-frame search raises `HBondSearchLimitError` on a search cap.
Online analysis records that sample as unresolved, reports the cap in
`limit_counts` and ends the current run. Each resolved frame contributes
at most one hit. Occupancy is hits divided by resolved frames. The bounds
count every unresolved frame as a miss or a hit. A zero denominator gives
`None`. Runs count consecutive samples. They break at gaps.

For stored frames, call `online.observe_frame(positions, step=step, cell=cell)`
in increasing step order on the same grid. For MD, pass the object directly,
without a wrapper, so the runtime can check memory and stride before stepping.
The adapter ignores off-grid final frames. Use `Simulation.run` for consecutive
segments. Direct `simulate_nve`, `simulate_nvt` and `simulate_npt` each emit an
initial sample. Use a fresh series for a new trajectory or call `clear()`
after rewinding. The staged `run_mlx` and `run_minimize_then_nvt` runners
cannot reserve this scratch and reject the reporter before starting.
Use `simulation_from_prepared` for live analysis of a prepared system.

### View retained frames without a topology file

With the optional `viz` libraries available, pass a `PreparedSystem` directly
to `mdanalysis_universe_from_arrays` or `mdtraj_trajectory_from_arrays`.
Both take positions in angstroms, times in picoseconds and optional
`cell_angstrom` box vectors. The viewers own editable coordinate copies.
For a large session, pass one bounded slice from `sim.frames.iter_chunk_views()`
at a time. MDAnalysis requires evenly spaced times. MDTraj accepts irregular
sample times. Both reject rotated boxes that cannot be represented without
also rotating the coordinates.

For a native record, `trajectory_record_to_mdtraj(prepared, record)` and
`trajectory_record_to_mdanalysis(prepared, record)` read its units and cell
history. The notebook bundle loader also uses the prepared topology and
returns `view_path=None` when there is no PDB.

An explicit `run_mlx(prepared, xtc_out=path)` uses MDTraj to stream XTC in
nanometers, one sample at a time. XTC alone requires neither retained frames
nor a separate topology file. Supply `topology_out` only if you need a PDB.
The trajectory byte cap covers DCD and NPZ. An XTC request with that cap is
rejected before opening an output.

Bundled examples remain available under `mlx_atomistic.prep` so notebooks can
also build fixed test fixtures without external inputs.

### Analyze an existing DCD in bounded chunks

For a recorded trajectory, pass a path or a readable binary stream to
`mlx_atomistic.io.iter_dcd_chunks`. Choose a positive `chunk_size` in frames.
For a running simulation, use the live session or its retained samples directly.

This example counts positive torsion angles for four atoms in a molecule
whose coordinates are already whole across the periodic boundary. Atom indices
are zero-based. Replace the four indices with the torsion of interest.

```python
from contextlib import closing

from mlx_atomistic.analysis import compute_dihedrals
from mlx_atomistic.io import iter_dcd_chunks

positive = total = 0
with closing(iter_dcd_chunks("recording.dcd", chunk_size=256)) as blocks:
    for block in blocks:
        angles = compute_dihedrals(block.positions, [[0, 1, 2, 3]])
        positive += int((angles > 0).sum())
        total += block.n_frames
        del angles, block
print(positive, total)
```

Each block owns its NumPy arrays. Float32 positions take 12 bytes per atom
per frame. Optional float64 lengths and angles in degrees add 48 bytes per
frame. The reader reserves one block and frame scratch. Budget separately
for blocks you keep, analysis scratch and results. Here `compute_dihedrals`
converts the block to float64 and returns one angle per frame in radians.

Blocks follow source order. The first and last nominal steps in each block
are `istart` and `nstep`, computed as header `ISTART + i * NSAVC` for zero-based
source frame `i`. The timestep `dt` retains the writer's units. For the original
header `NSTEP`, which may differ from the last sampled step, use
`read_dcd_frames` if the entire trajectory fits in memory.

Exhaust the iterator to check every record and the declared frame count.
A zero count means the reader counts complete frames until EOF. Closing
early skips validation of the unread suffix. The reader closes files it
opens and leaves caller-supplied streams open.

## Production Artifact Contract

A production artifact must include:

- explicit physical units for coordinates, mass, charge, energy, time, and
  temperature;
- topology arrays for bonds, angles, dihedrals, optional impropers, constraints,
  and nonbonded exceptions;
- per-atom LJ parameters and charges;
- force-field provenance and a compatibility report;
- no unsupported required terms.

`mlx_atomistic.artifacts.load_prepared_mlx_artifact(..., require_production=True)`
fails closed for reduced-unit demo artifacts, unsupported terms, missing arrays,
unsupported or incomplete PME/barostat requests, unsupported virtual-site
models and Drude/polarizable terms. TIP4P and TIP4P-Ew require the site
definitions and parent indices in the artifact. The integrator and trajectory
use real atoms. The prepared system retains the original site order.
OPC and TIP5P remain unsupported.

Fixed-cell orthorhombic PME is a bounded production surface:
accepted artifacts must provide complete configuration/readiness metadata and
must fit the measured atom/mesh/cutoff/cell envelope. NPT remains a proof
surface: `simulate_npt()` supports molecule-aware `MonteCarloBarostat` cell
proposals at exact in-loop intervals and continuous cell rescaling with
`CRescaleBarostat`, transactionally rebuilds cell-bound force and neighbor
state, and persists barostat state for checkpoint continuation.
The [DHFR Metal check](#dhfr-npt-restart-on-metal) passed strict replay
for one measured protocol. GPCRmd readiness tracks the remaining
`npt_workload_certification` gap separately from runtime support.

Readiness checks validate bond, angle and dihedral indices before converting
them to 32-bit integers. Pass the arrays with the metadata to check atom
bounds and parameter lengths. An explicit `nonbonded_cutoff` overrides
`protocol_metadata.nonbonded.cutoff`. The default of 10 in the prepared
length unit applies only when both are absent. A zero, negative, nonfinite,
boolean or null cutoff blocks the artifact.

The pair sum visits only the nearest image of each neighbor. With
`require_production=True`, a periodic system without PME is therefore refused
unless its cutoff is smaller than half of the smallest perpendicular cell
height. PME production runs already use this limit. Declare a shorter cutoff,
call `configure_prepared_pme()` or use a larger cell. The neighbor skin does not
count. Runs check the cell they start or resume from and every later volume
move. A Monte Carlo move past the limit is rejected, so smaller volumes are not
sampled. Stochastic cell rescaling cannot reject a move and stops with an error.

Prepared trajectories and checkpoints keep the requested
`constraint_max_iterations` and record the solver configuration in
`constraint_solver_report`. The report lists the constraint count and
effective iteration limit for each position solver. SETTLE always takes
three Newton steps, so it has no configurable limit. The SHAKE cluster solver and the remaining
distance solver in a partitioned system cap the requested limit at eight.
A standalone distance solver keeps the requested limit. These are
configured limits. They do not measure iterations taken to converge.

MD checks the final pair distances against each solver's absolute
`tolerance` in coordinate units (Å for prepared systems). A failed
projection raises `FloatingPointError`. An unsampled failure stays
flagged until the next evaluation or sampled-state boundary even if a
later step repairs the distance. Reported residuals remain the actual
absolute errors. The acceptance check accounts for rounding when storing
each pair of FP32 coordinates. For endpoints x and y and the lattice
shift t used by that bond, the allowance is
`2^-24 × norm(abs(x) + abs(y) + abs(t))`. Here `abs` acts componentwise.
The allowance applies only while it is at most 1/4096 of the target
length. Beyond that limit the raw tolerance must pass. Check the
geometry, time step and iteration budget after a failure.

A fresh input can need an initial projection. Restoring an initialized
checkpoint validates its distances without another projection. Failed
advances cannot publish a new checkpoint. Volume moves check distances
before committing a new neighbor list. The low-level projection routines
still return their coordinates and residual for inspection.

Project-defined NPT transfer runs use `run_mlx(..., protocol_overrides=...)`
instead of rewriting prepared source metadata. Trajectories and checkpoints
record the raw and resolved source protocol, the effective validation protocol,
and their exact diff. Resume fails closed when that protocol identity changes.
The GPCRmd 729 source workload remains fixed-cell NVT; an NPT transfer run is a
separate validation protocol, not a source-protocol reproduction.

## How an NPT restart works

Direct NPT and checkpoint continuation start from the supplied state.
They reject nonzero minimization or equilibration steps. For a fresh NPT run
that needs preparation, use `run_staged_protocol` or `mlx-atomistic run --staged`.

In NPT molecular dynamics, particle count stays fixed. A thermostat controls
temperature and a barostat samples changes in box volume at a target pressure.
Instantaneous temperature and pressure fluctuate.

For `N` integrated atoms with `C` independent distance constraints, the
default temperature uses total kinetic energy and `3N − C` degrees of
freedom. A positive `center_of_mass_motion_interval` selects internal
temperature. Each measurement then subtracts the mass-weighted mean
velocity and uses `3N − C − 3` modes, even between scheduled removals.
A single atom keeps three modes. Kinetic and total energy still include
translation. Nosé–Hoover uses the same thermal modes for both feedback
steps, velocity scaling and the default thermal mass. Langevin noise
continues to use the specified bath temperature.

Select a removal interval when the initial center-of-mass momentum is
fixed and should stay excluded. A centered starting draw alone does
not select internal temperature. When comparing older outputs, check
the convention. Earlier runs used total kinetic energy but subtracted
three modes for every multi-atom system.

`run_mlx()` resolves the protocol and builds the system, constraints and
force terms. For NPT it calls `simulate_npt()`, which advances fixed-cell
segments with the NVT integrator. When the barostat interval is two steps,
a checkpoint at step 3 splits the run like this.

| Absolute step | What happens |
| --- | --- |
| 0 | Prepare the initial constrained state. |
| 1–2 | Integrate at fixed volume, then try a box change at step 2. |
| 3 | Save the committed state. The next attempt remains due at step 4. |
| 4–6 | Resume from the saved positions and velocities. Try box changes at steps 4 and 6. |

An isotropic proposal scales all lengths together. An anisotropic proposal
changes one enabled axis. A membrane proposal varies the area of the plane
and the length along its normal independently under scalar pressure.
With `molecule_ids`, a box change translates each molecule by the movement
of its geometric center. Both NPT barostats require the two atoms of every
constrained pair to share a molecule ID, even with pressure diagnostics off.
For a constrained dimer, pass `molecule_ids=[0, 0]`. A Monte Carlo move then
scales one center and counts one molecule in the acceptance probability.
Projecting a stretched bond after scaling two atoms would give the wrong
volume factor. Unconstrained runs can omit IDs to scale each atom separately.

The decision depends on a potential energy change at the scale of `kT`, about
2.5 kJ/mol at 300 K. In PME the direct-space and exclusion subtotals reach
millions of kJ/mol and nearly cancel, so a single FP32 running total can lose
that scale. The fused Metal routes for orthorhombic cells split each value into
an integer multiple of `2^-20` kJ/mol and a remainder. They combine these
subtotals before converting the total to FP32. Adding the integers is exact
within a fixed range, but the total is not. Pair energies, work-group sums,
blocks of 32 values in long arrays and the remainders are still FP32, and the
final conversion rounds. Values outside the range use the ordinary FP32 sum.
Other routes, including CPU runs and triclinic cells, still add FP32 subtotals.

`current-verified` We replayed ten recorded box changes of the 23,558-atom DHFR
system on Metal, five times each, and compared them with OpenMM on the CPU. The
largest error in the energy change was 0.0753 kJ/mol, and repeats were identical
bit for bit. The ten are the smallest volume changes, at most 0.26%, among 40
trials from one short NPT run at `57128ec`. This checks energy changes at fixed
geometries. It makes no claim about equilibrium volumes or energies.

The geometric center needs coordinates that do not break a molecule at a cell
face. An earlier stage can leave such breaks because NVT and minimization wrap
each atom. NPT therefore rejoins split molecules along their bonds and
constraints once at the start, and molecules wider than half the cell stay
intact. It stops with an error when a split molecule has parts that no bond or
constraint connects, or when a molecule is bonded to its own periodic image.
Later NPT coordinates stay continuous and can extend outside the cell. Bonds
that only a machine-learned potential describes are not visible to this step,
so supply continuous coordinates for such molecules.

Each proposal uses the energy difference, pressure work, molecular volume
factor and proposal probabilities. Acceptance installs the new cell,
coordinates, forces, PME plans and neighbor state together. Rejection keeps
the previous physical state. Both outcomes advance the random stream and
attempt counters.

Use `checkpoint_out` to save and `resume_checkpoint` to continue with the
same prepared force field and protocol. The first resumed frame reports
the saved constraint error by measuring the restored coordinates without
projecting them again. `run_mlx()` verifies the force and constraint inputs
and checks PME plans against the restored cell. An explicit `barostat_mode`
must agree with the resolved protocol.

New prepared NPT checkpoints bind the integration force to the positions,
velocities, cell, step, time, force identity and neighbor state with
`npt_boundary_sha256`. Resume verifies that checksum before using the saved
force for the first kick. It refreshes diagnostics without advancing the
neighbor check interval. A mismatch stops the run. Older checkpoints with
`force_identity_sha256` but no boundary checksum recompute the force.
Checkpoints without a force identity remain readable with
`load_simulation_checkpoint()`. Start a new run to create a checkpoint with
verifiable force inputs.

The split-run regression in `tests/test_checkpoint_restart.py` exercises all
three modes. The separate `scripts/run_openmm_mlx_npt_parity.py` command
compares one scheduled isotropic volume proposal on a small AMBER system.
That check cannot establish equilibrium sampling or large-system performance.

## DHFR NPT restart on Metal

`source` 5DFR has 23,558 atoms and 7,024 molecules. Its prepared manifest
fingerprint is `40a429ec99304f001391704a053e9b4e9f73b3da927f942952607dbd39bb3bff`.
The DHFR runners preserve the source protocol and apply the validation
settings through `protocol_overrides`. The 750-step test used seed 313,
1 fs steps, 300 K, a nominal 1 bar, a 9 Å cutoff, order-5 PME on a 56³
mesh and an anisotropic box proposal every 25 steps.

`historical-frozen` at `4bbc7da` on Apple M5 Max, 2026-12-19. The
[old atmosphere conversion](./units.md#pressure-in-prepared-npt-simulations)
made the effective MLX target 0.986923 bar. Two continuous
runs and a 375 + 375 split produced identical sampled positions, velocities,
cell history, energies, temperature, pressure and virial tensors. The final
forces, barostat history and random state agreed. Each completed 30 proposals
and accepted 4. The largest distance constraint error was `1.795e-5 Å` or
less. Four additional fresh processes reproduced all 31 sampled frames and
final forces. The strict restart tolerance stayed at `1e-6`.

| Maximum absolute position difference | Before, `5e3b35f` | After, `4bbc7da` |
| --- | ---: | ---: |
| Saved step 375 vs first resumed frame | 0 Å | 0 Å |
| Continuous vs split at step 750 | 3.794872 Å | 0 Å |
| Two continuous runs with the same seed at step 750 | 3.804667 Å | 0 Å |

`historical-frozen` at `5e3b35f`. Two uninterrupted runs already differed
at step 25. Eight evaluations on the same coordinates and neighbor list
showed differences up to `7.324e-4 kJ/mol/Å` in direct space. At `4bbc7da`
all eight evaluations agreed exactly for compact direct space, order-5
PME, and the fused bonded and sparse forces.

The compact Metal path rounds each force contribution to a multiple of
`2^-28` in runtime force units and mesh contributions to `2^-40` in charge
units. It adds the resulting signed integers using two 32-bit atomic words
and a carry. A third word tracks overflow and invalid inputs. A nonfinite
or out-of-range contribution or a sum outside the signed 64-bit range
produces a nonfinite result. The runtime converts each sum back to float32
before integration. NPT uses the same reduction for indexed diagnostic
forces. Batched replica evaluations keep MLX's native scatter because
`vmap` cannot transform this custom Metal kernel.

Molecular centers and momenta use fixed-order gathers.
The pressure calculation contracts sparse pair forces directly with the
molecular strain displacement, including periodic image shifts.

The result covers 0.75 ps on one device with the compact `mlx_cell_pairs`
backend. It establishes replay for this workload. Equilibrium sampling,
different hardware, other neighbor schedules and other PME orders require
separate checks. A change in floating-point summation can change which
moves are accepted compared with earlier versions.

Local records are in `results/replay-89df5e2/final-750/report.json`,
`results/replay-89df5e2/final/forces.json` and
`results/replay-89df5e2/final-validated.json`. The earlier runs remain under
`results/validation-d29dba3/`. See the
[paired timings](./benchmarks/md-performance-decisions-m5max.md#dhfr-npt-integration-check)
for resource measurements.

### Replay at the corrected pressure

`current-verified` at `e8ffe4b`, 2026-12-19. The saved MLX target was
`6.02214076e-5 kJ/mol/Å³`, exactly 1 bar. Two 750-step runs reproduced the
same final positions, velocities and forces. Restarting after 375 steps
gave zero maximum absolute difference in the sampled series and final
state. The continuous trajectory accepted 4 of 30 proposals and had a
maximum distance constraint error of `1.7941e-5 Å`. The source-bound
report is under `results/science-c361d1e/npt-750/`.

### Extended 5DFR sampling

`project-derived` on Apple M5 Max, 2026-12-19. Both engines remained
numerically stable. **The retained windows do not establish equilibrium.**
In the 15 ps run, the mean volume in the second half of the retained window
was 963 Å³ lower than in the first half for MLX and 948 Å³ higher for
OpenMM. The volume standard deviations agreed closely despite this motion.

The two runs used independent initializations at 300 K and the corrected
1 bar target. The 5 ps run used seed 313 and retained (2.5, 5] ps. The
15 ps run used seed 7 and retained (10, 15] ps. These are separate
trajectories, with 100 and 200 retained samples per engine at 25 fs spacing.
The means and sample standard deviations below include autocorrelated
frames. The ± values describe the distributions, not uncertainty in the means.

| Window (ps) | Engine | Density (g/cm³) | Volume (Å³) | Temperature (K) | Pressure (bar) |
| --- | --- | ---: | ---: | ---: | ---: |
| (2.5, 5] | MLX | 1.013684 ± 0.001928 | 236727 ± 451 | 299.94 ± 1.99 | −127.03 ± 172.11 |
| (2.5, 5] | OpenMM | 1.013637 ± 0.000322 | 236737 ± 75 | 301.96 ± 1.98 | −42.24 ± 138.69 |
| (10, 15] | MLX | 1.020349 ± 0.002975 | 235182 ± 687 | 299.72 ± 1.80 | −0.26 ± 186.16 |
| (10, 15] | OpenMM | 1.016789 ± 0.002968 | 236005 ± 687 | 301.27 ± 1.77 | −71.57 ± 185.28 |

| Full run | Observed box changes / attempts | Maximum constraint error (Å) | Maximum energy excursion (kJ/mol per atom) |
| --- | ---: | ---: | ---: |
| MLX 5 ps | 22 / 200 | 1.955e-5 | 0.1424 |
| OpenMM 5 ps | 24 / 200 | 1.895e-6 | 0.0835 |
| MLX 15 ps | 124 / 600 | 1.955e-5 | 0.1622 |
| OpenMM 15 ps | 118 / 600 | 2.296e-6 | 0.1574 |

The empirical volume Wasserstein distances were 336 and 823 Å³. The
maximum empirical CDF gaps were 0.560 and 0.545. These quantities describe
the two finite samples. No equivalence threshold was applied. The MLX
BAOAB integrator reports full-step projected velocities. OpenMM
LangevinMiddle uses half-step velocities. Native kinetic energies and
temperatures can therefore differ. The thermostatted NPT energy excursion
is a stability check, not an NVE conservation test.

`source` The physical comparison uses the prepared v2 inputs, 1 fs steps,
order-5 PME on 56³, a 9 Å cutoff and anisotropic volume proposals every
25 steps. It runs MLX on Metal and OpenMM 8.5.1 on CPU with four threads.
The frozen v2 contract binds an older implementation, a 750-step schedule
and the Reference platform. These extended runs are separate diagnostics
and do not certify that contract. AC power and Low Power Mode were both
active. No performance comparison is implied.

The reports, trajectories, MLX checkpoints and process traces are in
`results/science-c361d1e/dhfr-long/seed-{313,7}/`. Both comparisons bind
implementation inventory
`3da85eea86b765853c3976687daefcba5cab473a435071b17094fb34a82300ff`.
The comparison stage rechecks the source and trajectory hashes and recomputes
the statistics. Use a fresh output root when the implementation changes.

```bash
out=results/dhfr-physical-check
prepared=results/dhfr-npt-closure/prepared
run_dhfr_window() {
  seed="$1"
  steps="$2"
  discard="$3"
  mkdir -p "$out/seed-$seed"
  for engine in mlx openmm; do
    if [ "$engine" = "mlx" ]; then
      MLX_ATOMISTIC_DEVICE=gpu uv run --locked --extra prep \
        python scripts/run_bounded_process.py --max-bytes 40000000000 --timeout-seconds 2400 \
        --trace-out "$out/seed-$seed/$engine-memory.json" -- \
        python -m scripts.run_dhfr_npt_physical --stage "$engine" --prepared "$prepared" \
        --out "$out" --seed "$seed" --steps "$steps" --discard-steps "$discard" || return 1
    else
      ref_py="$(python3 scripts/run_ref.py --print-python)" || return 1
      MLX_ATOMISTIC_DEVICE=gpu python3 scripts/run_ref.py \
        scripts/run_bounded_process.py --max-bytes 40000000000 --timeout-seconds 2400 \
        --trace-out "$out/seed-$seed/$engine-memory.json" -- \
        "$ref_py" -m scripts.run_dhfr_npt_physical --stage "$engine" --prepared "$prepared" \
        --out "$out" --seed "$seed" --steps "$steps" --discard-steps "$discard" || return 1
    fi
  done
  uv run --locked --extra prep python -m scripts.run_dhfr_npt_physical --stage compare \
    --prepared "$prepared" --out "$out" --seed "$seed" --steps "$steps" --discard-steps "$discard"
}
run_dhfr_window 313 5000 2500
run_dhfr_window 7 15000 10000
```

#### Predefined paired-window audit (seed 7 and seed 19)

`project-derived` from raw `scalars.npz` archives (git base `824e991`, SHA-256 verified against each engine `report.json`). This audit slices frozen, zero-post-selection windows from the 50 ps seed-7 pilot (`results/dhfr-pilot50-seed7-a6f1022/seed-7/`, implementation inventory `d436faa4b114077779cce1045948c0d7743762912488be5b7844fc1a96094c75`) and the 100 ps seed-19 run (`results/dhfr-seed19-100ps-824e991/seed-19/`, implementation inventory `f341f4829dea5601bc03823cab813636f1be41228460a2f0655730a32df3376a`). Output lives under `results/dhfr-seed19-100ps-824e991/paired-audit/report.{json,md}`.

All four post-25 ps windows share one prepared starting structure and overlap temporally on seed 19. They are **not four independent replicates**. The audit keeps `formal_pass_fail=false`, applies no density margin, certifies no bulk-water compressibility, and treats `insufficient_data` as a valid outcome. No multi-seed campaign exists beyond this pair.

| Window (ps) | Seed | Engine | V (Å³) [N_eff, FP] | ρ (g/cm³) | PE (kJ/mol) [N_eff, FP, dz/hz] | P (bar) [N_eff] | Lx, Ly, Lz start to end (Å) |
| --- | ---: | --- | --- | ---: | --- | --- | --- |
| (25, 50] | 7 | MLX | 234939 [10.5, F] | 1.02140 | -301659 [12.8, F, 0.46/-0.17] | 5.11 [178.0] | 61.40, 61.77, 61.64 to 60.50, 62.02, 62.32 |
| (25, 50] | 7 | OpenMM | 234808 [19.9, T] | 1.02197 | -301750 [9.8, F, -0.66/0.24] | 16.52 [213.0] | 61.77, 61.75, 61.64 to 60.42, 62.21, 62.30 |
| (25, 50] | 19 | MLX | 234917 [12.7, F] | 1.02149 | -301698 [12.4, F, 1.58/0.90] | -7.47 [184.9] | 61.28, 62.52, 61.01 to 61.65, 62.69, 60.68 |
| (25, 50] | 19 | OpenMM | 234955 [8.6, F] | 1.02133 | -301880 [17.2, F, -1.05/-0.15] | -24.92 [381.7] | 61.50, 61.66, 61.99 to 61.24, 62.18, 61.36 |
| (50, 100] | 19 | MLX | 234948 [21.5, F] | 1.02136 | -301488 [26.9, T, -0.25/-0.54] | 1.42 [353.9] | 61.65, 62.69, 60.68 to 62.07, 62.39, 60.57 |
| (50, 100] | 19 | OpenMM | 234413 [10.7, F] | 1.02370 | -301986 [18.5, F, 0.28/0.25] | 18.32 [468.9] | 61.24, 62.18, 61.36 to 60.93, 62.06, 62.03 |
| (50, 75] | 19 | MLX | 234809 [15.7, F] | 1.02197 | -301433 [19.6, F, 1.30/0.27] | 14.18 [200.9] | 61.65, 62.69, 60.68 to 62.03, 62.48, 60.63 |
| (50, 75] | 19 | OpenMM | 234351 [5.6, F] | 1.02397 | -302021 [7.2, F, 0.79/1.06] | 15.34 [252.6] | 61.24, 62.18, 61.36 to 60.98, 62.29, 61.35 |
| (75, 100] | 19 | MLX | 235088 [7.9, F] | 1.02076 | -301543 [10.0, F, -0.34/-0.67] | -11.33 [243.3] | 62.03, 62.48, 60.75 to 62.07, 62.39, 60.57 |
| (75, 100] | 19 | OpenMM | 234475 [7.8, F] | 1.02343 | -301951 [14.1, F, -1.09/-1.49] | 21.29 [206.8] | 60.98, 62.29, 61.35 to 60.93, 62.06, 62.03 |

`N_eff` is the Geyer initial positive sequence effective sample size, `FP` indicates whether Flyvbjerg-Petersen blocking observed a plateau (`T` or `F`), `dz` is the autocorrelation-adjusted linear drift z-score, and `hz` is the within-half Geyer difference z-score.

Key findings and open boundaries:

- **Bulk volume and density:** Cross-engine differences remain within estimated uncertainty (for example `+535.3 ± 295.1 Å³` and `-0.00234 ± 0.00129 g/cm³`, `z = +1.81 / -1.82` on seed-19 `(50, 100] ps`), yet stay `insufficient_data` because volume Geyer `N_eff` spans `8.6` to `21.5` across the predefined 25 ps and 50 ps windows (and `5.6` to `15.7` on the 25 ps sub-windows) with missing blocking plateaus on most series.
- **Anisotropic box shape:** The trajectories show variable axis histories, compatible with diffusive shape modes. Two seeds from one starting structure do not prove free diffusion or rule out engine bias, and shape stationarity is not declared a universal liquid requirement.
- **Potential energy open hypothesis:** On seed-19 `(50, 100] ps`, `PE(MLX) - PE(OpenMM) = +498.560 ± 178.708 kJ/mol` (`z_G = +2.790`, `z_B = +3.135`, status `insufficient_data`). This is neither a proven bias nor a pass. At step 0 on the shared structure, MLX and OpenMM differ by only `+2.236 kJ/mol` (`-299656.750` vs `-299658.986 kJ/mol`, and `scalars.npz` stores no per-term decomposition). Within-window volume coupling is strong (`r(V, PE) = +0.454` MLX, `+0.537` OpenMM, common within-engine slope `+0.3908 kJ/mol/Å³`), so the `+535.3 Å³` volume gap accounts for roughly `+209 kJ/mol` and leaves `+289.4 ± 148.8 kJ/mol` (`z_G = +1.94`, both residual series still `insufficient`). Internally from `(25, 50]` to `(50, 100] ps`, MLX PE rose `+210.2 ± 174.2 kJ/mol` (`z_G = +1.21`) at nearly constant volume (`dV = +30.8 Å³`, `V`-adjusted `+200.6 kJ/mol`, `dT = +0.91 K`, `V+T`-adjusted `+194.7 kJ/mol`), while OpenMM shifted `-106.4 ± 187.0 kJ/mol` with `dV = -542.3 Å³` (`V`-adjusted `+83.9 kJ/mol`).
- **Same-frame check.** `project-derived` OpenMM CPU rescored 20 saved frames per engine from seed 19 in `(50, 100] ps`. On the MLX frames, stored MLX energy minus OpenMM energy averaged `+0.684 kJ/mol`. On this sparse sample, using OpenMM for both sets of frames changed the mean gap from `+427.28` to `+426.59 kJ/mol`. The final MLX checkpoint forces at seeds 7 and 19 differed from OpenMM CPU by relative L2 errors of `1.71e-5` and `3.00e-5`. These checks cover the saved coordinates. The cause of the difference between trajectory means remains open.
- **Constraint error:** MLX sits at `1.56e-5 Å` mean on seed-19 `(50, 100] ps` (max `2.05e-5 Å` in seed 19 and `2.15e-5 Å` in seed 7), roughly `20x` OpenMM (`7.58e-7 Å` mean, max `3.27e-6 Å` across full runs), matching the partitioned SHAKE cluster and remaining distance cap of eight iterations. Seed-19 MLX constraint error shows a small upward drift over `(25, 100] ps` (`+7.59e-7 Å` span, `dz = +9.68`), with negligible correlation against PE (`r = +0.029` on `(50, 100] ps`).
- **Historical barostat records.** `historical-frozen` The final MLX checkpoints for seed 7 (`a6f1022`) and seed 19 (`824e991`) identify `mlx_cell_pairs` in `neighbor_policy_json`. The `proposal_history` in `barostat_json` retains 2,000 and 4,000 attempts, respectively, including the axis, scale factors, energy change, random draw and decision. The trial coordinates needed to rescore every attempt were not saved.
- **Later barostat error.** `project-derived` A separate 1,000-step NPT test at `57128ec` used `mlx_interaction32`. Across 40 trials the error in the energy change against OpenMM CPU had a standard deviation of `9.4 kJ/mol` at `kT = 2.5 kJ/mol`. This distorted some acceptance probabilities. The earlier runs used a different neighbor backend. Their energy gap cannot be attributed to that fused kernel.
- **Barostat adaptation.** Acceptance rose from 230 of the first 1,000 attempts in seed 19 to 25.9–28.3% in the next three blocks for MLX. OpenMM rose from 246 of 1,000 to 31.4–33.1%. The scalar series in `scalars.npz` omit the proposal step sizes and rejected axis choices.
- **Shared-start and velocity caveats:** Comparing MLX and OpenMM (or seeds from the same prepared coordinates) never yields independent equilibrium replicas. MLX stores full-step projected BAOAB velocities while OpenMM stores LangevinMiddle half-step leapfrog velocities, so raw temperature and kinetic-energy offsets cannot be read as thermostat bias without matching velocity conventions.
- **No matched-speed claim:** Seed-19 MLX ran on AC power (`powermode=1`, `1421.35 s`). Seed-19 OpenMM started on AC power (`powermode=1`) and ended on Battery Power (`powermode=1`, `1916.05 s`) with `Threads=4`, `OPENMM_CPU_THREADS` unset (`openmm_cpu_threads_env=null`), and `deterministic_forces="false"`.

```bash
prep=results/dhfr-npt-closure/prepared
out=results/dhfr-seed19-100ps-824e991
MLX_ATOMISTIC_DEVICE=gpu uv run --offline --no-sync python scripts/run_bounded_process.py \
  --max-bytes 40000000000 --timeout-seconds 3600 --trace-out "$out/seed-19-mlx-memory.json" -- \
  .venv/bin/python -m scripts.run_dhfr_npt_physical --stage mlx --prepared "$prep" \
  --out "$out" --seed 19 --steps 100000 --discard-steps 25000 \
  --mode streaming --chunk-steps 2500 --frame-interval 2500
ref_py="$(python3 scripts/run_ref.py --print-python)"
MLX_ATOMISTIC_DEVICE=gpu python3 scripts/run_ref.py \
  scripts/run_bounded_process.py \
  --max-bytes 40000000000 --timeout-seconds 4800 --trace-out "$out/seed-19-openmm-memory.json" -- \
  "$ref_py" -m scripts.run_dhfr_npt_physical --stage openmm --prepared "$prep" \
  --out "$out" --seed 19 --steps 100000 --discard-steps 25000 \
  --mode streaming --chunk-steps 2500 --frame-interval 2500
MLX_ATOMISTIC_DEVICE=cpu uv run --offline --no-sync python -m scripts.run_dhfr_npt_physical \
  --stage compare --prepared "$prep" --out "$out" --seed 19 --steps 100000 --discard-steps 25000 \
  --mode streaming --chunk-steps 2500 --frame-interval 2500
MLX_ATOMISTIC_DEVICE=cpu uv run --no-sync python scripts/analyze_dhfr_paired_windows.py \
  --seed7-dir results/dhfr-pilot50-seed7-a6f1022/seed-7 \
  --seed19-dir "$out/seed-19" \
  --out-dir "$out/paired-audit"
```

## Bounded GPCRmd 729 Fixed-Cell Result

The fresh production-readiness row uses
`gpcrmd-729-beta1-5f8u-cyanopindolol`: 92,001 atoms with receptor, ligand, POPC
membrane, TIP3P water, and sodium/chloride ions. Official source files were
reacquired with hashes, then parsed through the native CHARMM preparation path.

The fixed-cell orthorhombic NVT boundary now passes end to end:

- the strict prepared artifact and source workload manifest agree;
- independent OpenMM/OpenCL and MLX/Metal manifests match before numerical
  comparison;
- total/component energy and complete-force bounds pass;
- one warmup plus two measured 4 fs steps retain finite state with lazy
  `mlx_cell_blocks`/`NeighborBlocks`, shared LJ/direct-PME neighbors, one
  reusable PME plan, and no dense/tiled fallback;
- trajectory and checkpoint artifacts reload, and restart advances step/time
  from 3/0.012 ps to 4/0.016 ps without minimization or equilibration.

The quantitative record is in
[`gpcrmd-729-pme-runtime-m5max.md`](./benchmarks/gpcrmd-729-pme-runtime-m5max.md).
The regenerated blocker matrix marks the bounded fixture passed; the stale
`topology_terms` and `electrostatics_pme` blockers are no longer current.

This remains one bounded four-step fixed-cell result, not broad production MD
certification.

That validation records the backend used when it was produced. The current
production runner uses shared compact `mlx_cell_pairs`, dedicated order-five
reciprocal-PME Metal spreading/interpolation, and a fused parameterized
LJ/direct-PME Metal path. A matched 75-step DHFR NPT prefix passed the same
numerical gates while reducing complete wall time from 142.87 to a repeated
median of 13.77 seconds and peak process-tree memory from 27.33 GB to
5.18--6.11 GB across retained samples on an M5 Max in low-power mode. A
separate 2,269-atom alanine 50-step gate measured the reciprocal-kernel change:
0.853 to 0.537 seconds without pressure diagnostics and 1.313 to 0.987 seconds
with analytic pressure diagnostics, with fixed-coordinate OpenMM parity still
passing. Batched MLX rigid-water projection then reduced those medians to 0.419
and 0.863 seconds, respectively. A complete 100-step NVT plus 1,000-step NPT
check passed all 16 unchanged science gates in 15.899 seconds versus the prior
23.110 seconds, with `3.34e-6` A maximum constraint error and a 0.94 GB
process-tree peak. This is one-picosecond stability evidence; no
production-length claim is made.

## Validated Charged Fixed-Cell PME Envelope

The product runtime now has a measured charged-PME validation workload:

- deterministic AMBER20 JAC 2x2x1 replication with 94,232 atoms;
- fixed orthorhombic cell, 128x128x64 mesh, order-5 assignment, and 9 A cutoff;
- explicit OpenMM-compatible `uniform_neutralizing_plasma` policy;
- independent OpenMM manifest match plus passing total/component energy and
  complete-force bounds;
- one warmup plus two measured finite NVT steps using one reusable PME plan,
  lazy topology, shared exact direct-space neighbors, and no fallback.

The engine guide defines
[when a prepared run uses `mlx_interaction32`](./metal-interaction-engine.md#when-a-run-uses-this-engine),
including the fallback, NPT and resume rules. The force, trajectory, memory,
constraint, and multi-rebuild promotion evidence is recorded in
[`md-acceleration.md`](./md-acceleration.md).

The quantitative record and the three gitignored raw JSON paths are in
[`scalable-charged-pme-runtime-m5max.md`](./benchmarks/scalable-charged-pme-runtime-m5max.md).
The measured readiness checks admit at most 100,000 atoms and 1,048,576 mesh
points for supported orthorhombic fixed-cell configurations; that admission
limit is not a claim that every chemistry or configuration inside the rectangle
has been certified.

Non-neutral artifacts still fail closed unless they explicitly select the
supported background policy. Existing artifacts without the new field retain
`reject_non_neutral`; unknown policies and metadata/array disagreement are
errors. A bound execution plan is reused only while cell, mesh, alpha, cutoff,
assignment order, deconvolution, Coulomb constant, dtype/backend/device, and
background policy remain compatible.

## Archived ATP-Receptor Workflow

The old ATP/P2X4 notebook has moved to
`notebooks/archive/atp-pocket-mlx-demo/`. It remains useful as historical
reference for the internal 4DW1 pocket artifact, but it is no longer the active
macromolecule visualization workflow. For that archived example:

1. build the prepared artifact with `prepare_p2x4_atp(..., backend="production_mlx")`
   and `save_prepared_system(...)` if the artifact is missing or stale;
2. validate the generated artifact with `require_production=True`;
3. run MLX minimization, restrained NVT warmup, and production NVT if
   `trajectory.npz` is missing or stale;
4. animate and analyze only the saved MLX coordinates with one preloaded Plotly
   trajectory player, visible controls, a translucent frame-0 ATP overlay, and
   ATP center-of-mass motion relative to the receptor pocket.

Expected Python API flow:

```python
from pathlib import Path

from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.prepare import prepare_p2x4_atp
from mlx_atomistic.prep.runner import run_mlx

prepared_dir = Path("notebooks/archive/atp-pocket-mlx-demo/data/prepared/4dw1-atp")
prepared = prepare_p2x4_atp(
    pdb_path=Path("notebooks/archive/atp-pocket-mlx-demo/data/4dw1_atp_bound_p2x4.pdb"),
    backend="production_mlx",
)
save_prepared_system(prepared, prepared_dir)
run_mlx(
    prepared_dir,
    out=prepared_dir / "trajectory.npz",
    require_production=True,
    steps=5000,
    sample_interval=25,
    dt=0.002,
    temperature=300,
    friction=10,
    restraint_k=5,
    minimize_steps=50,
    equilibration_steps=100,
)
```

General user systems still need real topology/parameter import first:

```python
from mlx_atomistic.prep import (
    import_amber_prmtop,
    import_charmm_psf,
    import_gromacs_top_gro,
)
```

Accepted imports can carry RB torsions and PME assignment-order metadata into
the strict artifact gate. PME assignment orders `2`, `4`, and `5` are accepted
when the artifact includes complete PME configuration arrays; unsupported
force-field terms still produce blockers rather than partial production runs.

The internal 4DW1 force field is fixed-topology classical MD: no ATP hydrolysis,
bond breaking, ligand docking/search, membrane, solvent, PME, or NPT.

## T4L / Benzene Forced-SMD Method Demo

The active macromolecular notebook is now
`notebooks/ligand-receptor-motion/01-ligand-receptor-translational-motion.ipynb`.
Its primary realistic path uses a public GLP-1R / Exendin-4 trajectory. The MLX
section builds a small soluble T4 lysozyme L99A / benzene artifact from PDB
`4W52` and runs forced steered MD:

```python
from pathlib import Path

from mlx_atomistic.prep.io import save_prepared_system
from mlx_atomistic.prep.runner import run_steered_mlx
from mlx_atomistic.prep.t4l_benzene import prepare_t4l_benzene

prepared_dir = Path("notebooks/ligand-receptor-motion/data/prepared/t4l-benzene-smd")
save_prepared_system(prepare_t4l_benzene(), prepared_dir)
run_steered_mlx(
    prepared_dir,
    out=prepared_dir / "steered_trajectory.npz",
    steps=25000,
    dt=0.001,
    sample_interval=50,
)
```

The T4L artifact is labeled `mlx_internal_t4l_benzene_forced_smd_demo_v2`. It
includes explicit hydrogens, topology arrays, simple internal parameters,
constraints, nonbonded exceptions, receptor/ligand masks, and steering
provenance. It is appropriate for demonstrating MLX-generated ligand translation
under a moving COM restraint. It is not a validated CHARMM/AMBER production force
field, does not represent natural diffusion, and does not infer a real benzene
egress route. The steering direction is a documented heuristic radial vector
from pocket-center to ligand-center.

The same notebook keeps the public GLP-1R / Exendin-4 trajectory as a labeled
`public_md` comparison. That comparison is analysis input only.

## Remaining Production Gaps

The [5DFR sampling study](#extended-5dfr-sampling) concerns the general MD engine.
To assess NPT equilibrium, report equilibration intervals, block uncertainties
and effective sample sizes for bulk water and solvated dihydrofolate reductase
(DHFR) over independent multi-nanosecond trajectories. These comparisons are
separate from the mVenus optical study.

A GLP-1R / Exendin-4 production simulation generated by `mlx_atomistic` still
requires full membrane/solvent/ion setup, workload-specific PME/NPT validation,
validated CHARMM/AMBER force-field parity, and enhanced sampling beyond simple
SMD. The charged JAC PME result is a bounded fixed-cell validation surface, not
evidence for a complete membrane-production workflow.

For GPCRmd 729, the selected fixed-cell NVT fixture now has source-backed
preparation, independent parity, bounded finite execution, saved output, and
checkpoint continuation. The next gaps are larger than this closure:
at-scale production NPT certification, workload-validated cell changes and
analytic PME virial, triclinic PME, production-length stability, broader GPCRmd
coverage, and a general membrane-production readiness claim. No OpenMM/MLX
throughput ratio is valid until both engines run a matching runtime manifest.
