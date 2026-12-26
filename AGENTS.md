# Project Guidance

`mlx_atomistic` is an Apple-Silicon-native runtime for molecular dynamics (MD),
density functional theory (DFT), Torch-free ML interatomic potentials (`mlip`,
AceFF-2.0 / `TensorNet2`), and conformational sampling (BioEmu-2 Chignolin),
built on MLX and Metal. We ship the MLX runtime itself, while OpenMM, LAMMPS,
Quantum ESPRESSO, CP2K, GROMACS, and the local source trees under `vendors/`
stay strictly on reference and validation lanes. None of those external engines
sits on the `mlx_atomistic` runtime path or generates trajectories in its place.

## Shared rules

- Run Python, tests, linters, and scripts from the repository root through `uv`
  targeting Python 3.13 (`.python-version`). Run `uv sync --locked` only in the
  primary checkout. Linked worktrees share that environment through the
  [worktree runner](#worktrees-and-parallel-work).
  Do not add heavyweight dependencies without a concrete need, and keep
  gitignored `vendors/` and `results/` out of the runtime and packaging paths.
- For OpenMM, PySCF, or other external reference runs, use a persistent
  external reference environment through `python3 scripts/run_ref.py`
  (configured via `MLX_ATOMISTIC_REF_PYTHON` or gitignored `.env`, see
  `.env.example` and `docs/testing.md`). Never spawn disposable
  `uv run --with openmm` environments or build LAMMPS locally.
- Trust scientific and performance evidence in order: raw source inputs and
  parsed manifests first, then source-bound contracts and reports, then
  committed scientific summaries, and finally catalog, readiness, or narrative
  metadata. Label every piece of evidence `source`, `project-derived`,
  `historical-frozen`, or `current-verified`, and never treat missing outputs or
  a mismatched source fingerprint as current verification.
- Before assigning numerical work, [plan device placement](docs/testing.md#device-placement)
  for each operation. Name the production workload, CPU or Metal target,
  precision, dispatch and fallback conditions, and the smallest check that
  exercises the intended path. [Verify the executed route](docs/testing.md#verifying-the-execution-device)
  before reporting a target-device result. A CPU reference establishes
  correctness only for the code it runs.
- CPU numerics are the routine correctness baseline, and `pytest` defaults to
  the CPU backend. The opt-in markers `reference`, `data`, `gpu`, `perf` stay
  skipped unless their matching flag is passed. Pass `--run-gpu` after touching
  Metal code paths (`metal_kernels.py`, `interaction_engine.py`,
  `dft/_compact.py`, `_metal_precision.py`, `tensornet2.py`, `pet.py`, or
  `_bioemu2_model.py`) and verify Metal paths match CPU within declared
  tolerances. Run formal Metal and reference benchmarks one at a time across all
  worktrees so concurrent jobs never contend for the same GPU.
- When a Metal loop runs many array shapes, limit the MLX buffer cache with
  `mx.set_cache_limit(...)` and restore the old limit in `finally`. Check active plus
  cache memory, because `mx.get_peak_memory()` alone hides the cache.
- Keep in-process handoffs in bounded MLX or NumPy memory. Write files only for
  requested outputs, restart, evidence, or a tested file interface. Stream each
  requested trajectory once with bounded buffering. Schedule durable publication
  independently of sampling. Preserve scientific state and provenance, and fail
  explicitly before exceeding a declared memory budget.
- Use the [shared compute budget](docs/runtime-boundaries.md#shared-compute-budget)
  for local work, including tests and benchmarks. Inspect it with
  `uv run --no-project scripts/worktree.py memory`. Estimate simultaneous live
  allocations before starting a numerical stage. Reuse the grant inside the
  loop. Never start a private scheduler, purge another job's state or bypass
  a refusal by switching worktrees. Older code needs the primary launcher
  and an explicit `run --memory-mib N` forecast for each launched process.
- Daily development checks on shared multi-agent hosts use seconds-only,
  load-invariant structural assertions (call counts, byte transfers, route
  selection, memory bounds, and numerical parity sentinels) plus brief
  qualitative smoke checks labeled `dev-qualitative` with
  `calibration_eligible=false`. Full-scale quantitative benchmark sweeps and
  crossover threshold calibrations run separately only after explicit user
  approval.
- Edit guides in `docs/` and public Google-style docstrings in
  `src/mlx_atomistic/`. Keep docs, docstrings, and comments in plain English
  without mid-sentence em dashes or semicolons. Before pushing doc or API
  changes, run `uv run ruff check src tests scripts` or the worktree equivalent.
  CI checks the documentation sources without generating pages.
  The [central website](https://github.com/appautomaton/appautomaton.github.io/tree/main/sites/mlx-atomistic)
  owns rendering, search, preview and publication. Do not install frontend
  dependencies, generate website files or run frontend builds in this checkout.
  Leave routine updates to the central schedule. For an explicit request to
  [refresh the live documentation](docs/release.md#refresh-the-documentation),
  use the central workflow and report the selected source revision and outcome.

For RAM handoffs across MD, periodic DFT and molecular QC, follow the
[calculation state and output contract](docs/runtime-boundaries.md#calculation-state-and-outputs).
Distinguish resuming a solver, reusing immutable inputs and observing samples.

## MD handoff between decisions

For an interactive MD run, use one persistent Python process and keep the
same `Simulation` alive. Start from `mlx_atomistic.prep.simulation_from_prepared`
with the requested protocol. Run the requested segment, inspect `sim.summary()`
or `sim.inspect()`, and report the step, time and relevant measurements. If
the user wants to decide what comes next, stop advancing and keep the session
available. Resume with `sim.run(additional_steps)` on that object.

- When the launching client must exit, use the opt-in
  [local MD worker](docs/production-md.md#continue-from-another-python-client).
  Use `mlx_atomistic.prep.service.start` once and report its session ID.
  Reconnect with `service.attach(session_id)` and check status, revision and
  step before advancing. After a lost reply, reuse the original request ID
  and boundary. Release only when finished with that session.
- A shared Python environment shares dependencies only. The process owning
  the simulation must remain alive. Report lost state instead of silently
  restarting from the original inputs.
- Keep handoffs in memory. Do not use a trajectory, temporary file or RAM
  disk to pass state. Use `sim.checkpoint()` for an in-memory restart point.
- For live sample analysis in another trusted local process, use the opt-in
  [shared trajectory reader](docs/md-shared-memory.md). Budget the whole
  segment and finish every lease before reuse. Readers observe samples, and
  the original process retains the integrator and its random streams.
- Default to no frame history. If history is needed, select a bounded
  retention policy before advancing. Only export requested artifacts. Report
  the estimated size and retained range first, and enforce any byte limit.
  See the [working example](docs/production-md.md#interactive-in-memory-simulation-runtime).
- Use memory streams for local codec tests. Run necessary real-file tests in
  CI when local disk writes are disallowed. Verify Metal dispatch locally.

## Reporting progress

Prioritize active goals, recent changes and blockers that affect current
work. The MgO q10 60 Ha v5 precision investigation is a regression case.
Discuss it when the user asks about it or a workload needs that numerical
path. The wider GTH transferability boundary still applies to material
claims. See [the cold-start check](docs/dft-gth-transferability.md#cold-start-metal-precision-check-at-60-ha).

## Worktrees and parallel work

An editing worker finishes its assignment by reporting the changes it made, the
tests it ran, and any retained results or blockers.

When assigned a merge, verify that the required checks succeeded for the
current PR head, then pin the merge to that SHA. A completed check can have
failed. Verify the resulting commit and its CI on the target branch.

Read-only inspection needs no new worktree or environment. When several agents
or sessions edit files in parallel, the coordinator assigns one isolated
checkout to each editing worker. If the host or workflow already gave you an
isolated checkout, reuse it instead of creating a second one. Otherwise create a
managed tree under `.agents/worktrees/<name>` from the repository root:

    uv run --no-project scripts/worktree.py create feat-x
    uv run --no-project scripts/worktree.py list
    uv run --no-project scripts/worktree.py remove feat-x

For independent work, let `create` fetch and pin `origin/main`. Use `--base HEAD`
only to build on the calling checkout, or `--base <SHA>` for a specific commit.
The script's `--offline` flag uses a cached remote ref that may be stale.
Creating a tree never fast-forwards the primary checkout.

Keep the primary checkout on `main` and never switch branches inside a worktree
that another session is using. Write only in your assigned worktree. Run tools
from its root using the primary checkout's single `.venv` and the local `src/`.

    uv run --no-project scripts/worktree.py run python -m pytest -p no:cacheprovider
    uv run --no-project scripts/worktree.py run ruff check --no-cache src tests scripts

Use this wrapper for project commands in linked checkouts. Keep the ignored
`.venv` guard file in place. Never create a local environment, run `uv sync`,
change shared packages or symlink `.venv` from a worktree. Coordinate dependency
changes in the primary checkout. Avoid model downloads unless the assignment requests them.

The linked `.env` (when present), `vendors/`, `results/models`, and
`results/reference-inputs` paths are symlinks (read-only by convention, not
enforced by the OS), so treat them strictly as read-only inputs and keep the
`vendors/` reference boundary intact.

When setup fails or you encounter dirty files, unexpected ignored outputs, or
anything ambiguous, stop and raise it for review instead of forcing cleanup.
Only the owner removes a managed worktree after checking any retained outputs in
`results/`, and deletes the Git branch separately with `git branch -d` after
merge. Leave host-managed or detached checkouts with their owner.

## Where to look for this task

- [`README.md`](README.md): quick start, worktree flags (`--base`, `--branch`,
  `--offline`), the shared environment, optional short-job cache flags, and editor
  exclusions.
- [`docs/runtime-boundaries.md`](docs/runtime-boundaries.md): runtime vs
  reference engines, `vendors/`, and `results/` boundaries.
- [`docs/testing.md`](docs/testing.md): Linux CPU CI details, pytest markers,
  dependency groups, and opt-in reference, data, and GPU commands.
- [`docs/production-md.md`](docs/production-md.md): prepared macromolecular MD
  workflows and OpenMM runner commands.
- Keep open decisions and acceptance criteria in the primary checkout's
  local `.agents/roadmap/README.md` when available. Use its science and runtime
  pages from linked worktrees. Keep plans and assignments out of public docs.
  Git records delivery. Document supported usage, evidence and limits in
  `docs/`, and public interfaces in source docstrings.
- [`docs/mvenus-validation.md`](docs/mvenus-validation.md) defines the optical
  and molecular comparisons for mVenus and its variants.
- [`scripts/demo_bioemu2_chignolin.py`](scripts/demo_bioemu2_chignolin.py) and
  [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](src/mlx_atomistic/BIOEMU2_NOTICES.txt):
  Torch-free BioEmu-2 Chignolin demo runner, Gate A smoke checks, and bundled
  upstream notices.
- [Periodic DFT](docs/dft-production-core.md) and
  [GTH transferability](docs/dft-gth-transferability.md) describe the validated
  workflows and pseudopotential limits.
- [`docs/benchmarks/README.md`](docs/benchmarks/README.md): benchmark suites and
  Apple Silicon decision ledgers.
- [Documentation checks](docs/testing.md#documentation-sources) cover guide
  links, Google-style docstrings and public signatures.
