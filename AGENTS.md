# Project Guidance

`mlx_atomistic` is an Apple-Silicon-native molecular dynamics and density
functional theory (DFT) runtime built on MLX and Metal. We ship the MLX runtime
itself, while OpenMM, LAMMPS, Quantum ESPRESSO, CP2K, GROMACS, and the local
source trees under `vendors/` serve strictly for reference calculations and
validation. None of those external engines ever sits on the `mlx_atomistic`
runtime path or generates trajectories in its place.

This file holds the shared working rules for the repository, so read it in full
at the start of a session. Canonical narrative and benchmark docs live under
`docs/`. Our docs site renders generated pages under `site/src/content/docs/`,
so we never maintain those copies by hand. Check the matching file in `docs/`
whenever you need the full protocol or benchmark record behind a rule here.

## Ground rules

- Run Python, tests, linters, and scripts through `uv` (`uv run ...` and
  `uv sync ...`) rather than system `python3` or global binaries.
- Target Python 3.13, pinned in `.python-version`.
- Run Git, builds, tests, and edits from the repository root so tools load this
  file in full.
- Keep reference engines out of the runtime path. `vendors/` holds local
  reference source trees (read-mostly and gitignored), and `results/` holds
  local generated outputs (also gitignored). We do not import from, build
  against, or package either directory unless a task explicitly changes that
  boundary.
- Do not add heavyweight chemistry or ML dependencies without a concrete need.
- When making or checking scientific and performance claims, trust evidence in
  this order: raw source inputs and parsed manifests first, then source-bound
  contracts and reports, then committed scientific summaries, and finally
  catalog, readiness, or narrative metadata.
- Label every piece of evidence as `source`, `project-derived`,
  `historical-frozen`, or `current-verified`. If raw outputs are missing or a
  source fingerprint no longer matches, we never treat that result as current
  verification.

## Repository layout

    mlx-atomistic/        project root and standard checkout
    ├── src/              package source (mlx_atomistic/, including prep/ and benchmarks/)
    ├── tests/            pytest suite
    ├── scripts/          reference runners and site-doc generators
    ├── notebooks/        Jupyter notebooks driven from the project uv environment
    ├── docs/             canonical project and benchmark documentation
    ├── site/             Astro + Starlight landing page and generated docs site
    ├── results/          local generated outputs, gitignored
    └── vendors/          local reference source trees, gitignored

Core runtime modules live in `src/mlx_atomistic/`, topology import and system
preparation live in `src/mlx_atomistic/prep/`, and runnable benchmark CLIs live
in `src/mlx_atomistic/benchmarks/`.

## Environment and dependencies

We split `pyproject.toml` dependency groups so routine work stays fast and does
not compile external simulators:

- `test` (installed by default) installs `pytest` and `ruff` for fast,
  engine-free checks.
- `reference` installs OpenMM and builds LAMMPS locally for reference and
  parity runs.
- `docs` installs Griffe for static API-reference generation.
- `dev` combines `test` and `reference` for a full local validation setup.

Sync the group your task needs, such as `uv sync` for everyday work or
`uv sync --group dev` when running reference comparisons.

## Testing and CI

By default, `pytest` runs on the MLX **CPU backend**. `tests/conftest.py` sets
`MLX_ATOMISTIC_DEVICE=cpu` and pins the default device and stream to CPU, while
`src/mlx_atomistic/core.py` falls back to CPU whenever Metal is unavailable.
Because correctness does not depend on a GPU, our GitHub Actions workflow runs
cheaply on headless Linux runners.

Remote CI runs on `ubuntu-22.04` and installs `mlx-cpu` through the `cpu` extra
in `pyproject.toml`. We pin `ubuntu-22.04` because its `g++-11` compiles
`mlx-cpu` runtime CPU kernels cleanly, whereas `ubuntu-24.04` ships `g++-13`
and rejects them (`ml-explore/mlx#2281`). Hosted macOS runners cannot run our
test suite because MLX initializes Metal at startup and aborts on a headless VM
(`ml-explore/mlx#3148`).

We treat the Apple Silicon GPU as a local development and optimization
instrument rather than a routine CI gate. Do not assume a Metal device is
present in tests, and remember that local Mac laptops often run in Low Power
Mode, which throttles Metal clocks and shifts raw wall times.

In day-to-day work:

- Let remote Linux CPU CI catch broad regressions instead of running the entire
  suite locally after every small edit.
- Pass `--run-gpu` when you touch Metal code paths (such as `metal_kernels.py`,
  `interaction_engine.py`, or `dft/_compact.py`) as a local self-check.
- Treat CPU numerics as the correctness baseline. Any Metal fast path should
  match the CPU path within declared floating-point tolerances.

Pytest markers (configured in `pyproject.toml` and `tests/conftest.py`):

- `slow` and `integration` mark long-running or multi-component tests. The fast
  PR lane excludes `slow` with `-m "not slow"`.
- `reference`, `data`, `gpu`, `perf` are opt-in tiers that stay skipped unless
  you pass `--run-reference`, `--run-data`, `--run-gpu`, or `--run-perf`.

## Documentation and docstrings

Everything under `site/src/content/docs/` is generated and gitignored, and we
rebuild it for each content refresh. `scripts/sync_site_docs.py` renders
narrative and benchmark pages from `docs/`, and `scripts/gen_api_docs.py`
builds the API reference by parsing package docstrings statically with Griffe
(without importing `mlx_atomistic` or MLX). The Astro build also emits
`llms.txt`, `llms-full.txt`, and `llms-small.txt` so coding agents can read the
docs in a single fetch.

Public site delivery lives in `appautomaton/appautomaton.github.io` under
`sites/mlx-atomistic/public/`. We keep canonical documentation, docstrings,
generators, and Astro source here, and we do not deploy GitHub Pages from this
repository. Follow `site/README.md` (including `scripts/check_site_links.py`)
whenever submitting a validated build to the central publisher.

Edit `docs/` when changing narrative or benchmark summaries, edit Python
docstrings when changing API docs, and rerun the generators rather than editing
files inside `site/src/content/docs/`. Keep docs, docstrings, and code comments
in plain, direct English without leaning on mid-sentence em-dashes or
semicolons.

For public docstrings, follow Google style using `src/mlx_atomistic/core.py` as
a model, and leave one blank line after the closing quotes. Many public
docstrings are still short one-line summaries, and expanding them with `Args:`
and `Returns:` sections automatically enriches the rendered API pages.

CI checks docstring coverage and parameter drift across the public API
(`prep/`, `benchmarks/`, `tests/`, and `scripts/` are excluded in
`[tool.ruff.lint.per-file-ignores]` to match the generator's `SKIP` set):

- `ruff` rules **D101**, **D102**, and **D103** require docstrings on public
  classes, methods, and functions.
- `ruff` rule **D417** fails if an `Args:` block omits a function parameter.
- `scripts/gen_api_docs.py` exits non-zero if a docstring still documents a
  parameter that was removed from the signature.

Run `uv run ruff check src tests scripts`, `scripts/sync_site_docs.py`, and
`scripts/gen_api_docs.py` before pushing doc or API changes.

## Worktrees and parallel work

When running parallel code edits across separate agents or sessions, give each
worker its own linked Git worktree and `.venv` under the primary checkout's
gitignored `.agent/worktrees/<name>` directory, then merge back through normal
Git history. Use [`scripts/worktree.py`](scripts/worktree.py) instead of manual
sibling checkouts (`../mlx-atomistic-*`) or `uv sync --group dev` by default:

    uv run --no-project scripts/worktree.py create feat-x
    uv run --no-project scripts/worktree.py list
    uv run --no-project scripts/worktree.py remove feat-x

Key behavior and rules:

- **Primary resolution and base semantics:** `scripts/worktree.py` resolves the
  primary checkout via Git even when invoked from a linked worktree, so trees
  always live at `PRIMARY/.agent/worktrees/<name>` with no nested recursion.
  `create NAME` branches `feat/<name>` (or `--branch`) from the invoking
  checkout's committed `HEAD` (typically primary `main`, never uncommitted
  edits), or from an explicit `--base <ref>`.
- **Lightweight default environment:** `create` strips inherited
  `UV_PROJECT_ENVIRONMENT` and `VIRTUAL_ENV` variables and runs
  `uv sync --locked` inside the worktree. That installs only the core package
  and default `test` group (`pytest`, `ruff`) by reusing the default global
  `uv` cache and platform copy-on-write, avoiding duplicate LAMMPS builds,
  `node_modules`, model downloads, or cache copies. Add `--group reference` or
  `--group dev` only when a task explicitly requires OpenMM or LAMMPS.
- **Shared read-only inputs and isolated outputs:** `create` symlinks shared
  reference-only `vendors/` and `results/models` when available, while routing
  each worktree's `results` symlink to its own durable same-volume directory
  under `PRIMARY/results/worktrees/<run-id>`. Keep the `vendors/` reference-only
  boundary intact in every worktree.
- **Safe cleanup:** `remove NAME` only removes registered, clean managed trees
  without `--force`. It blocks on dirty or untracked changes and on unexpected
  ignored user files (such as `outputs/`, `scratch/`, `*.npz`, or a replaced
  `results/` directory), preserves non-empty durable outputs under
  `PRIMARY/results/worktrees/<run-id>`, prunes empty run wrappers, and keeps the
  Git branch unless `--delete-branch` is passed for an already-merged branch.
- **Optional low-write cache flags for short jobs:** Keep the global `uv` wheel
  cache enabled so worktrees reuse cached wheels cleanly. For short one-off
  script or test runs where local bytecode or pytest caches are unnecessary,
  pass `PYTHONDONTWRITEBYTECODE=1` and `pytest -p no:cacheprovider` rather than
  disabling global `uv` caching.
- **Resource ownership:** Keep the primary checkout on `main` and never switch
  branches inside a worktree another session is using. Each worker owns its
  `.agent/worktrees/<name>` tree, its `.venv`, and its
  `results/worktrees/<run-id>` output directory, while treating shared
  `vendors/` and `results/models` as read-only inputs. Run formal Metal and
  reference benchmarks one at a time across all worktrees so concurrent jobs
  never contend for the same GPU.
- **Editor and indexer exclusions:** `.agent/` is already in `.gitignore`, so
  Git, `rg`, and `ruff` skip `.agent/worktrees/` automatically. Exclude
  `.agent/worktrees/**` from IDE file watchers and search indexers (such as VS
  Code `files.watcherExclude`, `search.exclude`, and `python.analysis.exclude`,
  plus macOS Spotlight privacy exclusions if desired) to avoid re-indexing
  disposable checkouts and virtual environments.
