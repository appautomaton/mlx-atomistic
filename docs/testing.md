# Testing

The test suite is split into tiers so everyday pull-request checks finish
quickly and deterministically on CPU, while heavier or hardware-bound lanes run
on demand.

## Tiers (pytest markers)

- **(unmarked):** fast unit tests covering pure functions and tiny synthesized
  systems (2 to 10 atoms, 1 to 5 steps). This default lane finishes in seconds.
- **`slow`:** long-running physics, SCF, or benchmark tests taking longer than
  about one second. Remove the marker when a test becomes fast, because the
  pull-request lane skips every test that carries it. Measure with an empty and with
  a full MLX kernel cache, since compilation can dominate a short run. A test that is
  slow only with an empty cache can stay unmarked, because the pull-request lane keeps
  the cache.
- **`integration`:** multi-component end-to-end flows. This marker is a label
  rather than a speed gate: fast integration tests still run in the fast lane,
  and slow ones also carry `slow`.
- **`reference`:** tests requiring an external reference engine (for example
  OpenMM or PySCF). Skipped unless `--run-reference` is passed.
- **`data`:** tests requiring heavy gitignored datasets (such as external
  topology fixtures or OpenMM run reports). Skipped unless `--run-data` is
  passed.
- **`gpu`:** tests requiring a visible Metal GPU. Skipped unless `--run-gpu` is
  passed.
- **`perf`:** tests exercising DFT performance and formal-evidence governance.
  Skipped unless `--run-perf` is passed.

Markers are enforced with `--strict-markers`, so an unregistered marker fails
immediately.

## Commands

Local equivalent of the required pull-request lane:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
uv run --locked --no-default-groups --extra prep --group test python -m pytest -m "not slow" -n 4 --dist loadfile -rs --durations=25
```

GitHub Actions runs this command on `ubuntu-24.04` with the `mlx-cpu` extra. The
runner has four vCPUs, so each worker uses one BLAS thread and one OpenMP thread.
`--dist loadfile` keeps each file on one worker, together with its module fixtures.
Every worker is a separate process, so keep the memory of a single test below about
3 GB. `-rs` prints the reason for each skipped test, and `--durations=25` shows
the slowest ones.

On CPU, MLX compiles a C++ kernel for each new `mx.compile` graph and stores it in
`MLX_CPU_CACHE_DIR`, or in the system temporary directory when that variable is
unset. The workflow keeps this directory with `actions/cache`. A change to the MLX
version starts an empty cache. A change to `uv.lock` or the Python sources restores
the latest earlier cache. The release workflow uses no cache, so nothing that another
run wrote can reach a published package.

The workflow targets `ubuntu-24.04` because `mlx-cpu >= 0.33.0` ships
`manylinux_2_39` wheels (`glibc >= 2.39`) and resolves the earlier `g++-13`
CPU preamble issue (`ml-explore/mlx#2281`, `#3463`, `#4999`). Hosted macOS
virtual machines cannot run the MLX suite because Metal initialization aborts
without a GPU (`ml-explore/mlx#3148`).
The opt-in `reference`, `data`, `gpu`, and `perf` tests stay skipped unless
their matching flag is passed.

The pull-request and release workflows also build the wheel and the source
distribution, run `twine check`, and compare the archive contents with the release
rules. Every file under `src/mlx_atomistic` must be in both archives. They then install
the wheel in an isolated environment with only its core dependencies. The check verifies
the installed module path, imports every module of the package, runs a two-atom MD
trajectory and evaluates Gamma-point DFT stress on CPU. A module that imports a
package from an extra at the top level fails this check, so import such a package inside
the function that needs it. Keep `--isolated`, because `uv run --no-project` alone still
adds the packages of the local `.venv`. To run the same check locally, use a clean wheel
output directory.

```bash
uv build
uv run --no-project --with twine twine check dist/*
uv run --no-project --python 3.13.12 python scripts/check_dist_contents.py dist/*
uv run --no-project --isolated --python 3.13.12 --with dist/mlx_atomistic-*-py3-none-any.whl python -I scripts/check_installed_wheel.py
```

The weekly Linux CPU lane includes the `slow` tests. It runs in one process, which
also finds tests that pass only because the pull-request lane spreads the files over
four workers:

```bash
uv run --locked --no-default-groups --extra prep --group test python -m pytest -rs --durations=25
```

This lane first runs `uv lock --upgrade`, because users install the newest `mlx`, `numpy`
and `scipy` and not the versions in `uv.lock`. The log prints the versions that it tested.
When the lane fails, start the workflow by hand with `upgrade` turned off. If that run
passes, a new dependency version caused the failure. To repeat an upgraded run locally,
use a separate worktree, because the command changes `uv.lock` and the environment.

For a coverage report, add `--cov=mlx_atomistic --cov-report=term-missing` to a local run.

Two frozen references bring external engines into the pull-request lane without
installing them. `tests/fixtures/openmm/golden-reference.json` holds OpenMM energies and
forces for CHARMM, GROMACS and AMBER inputs, and `tests/fixtures/dft/` holds values built
with PySCF. Each file stores the hash of its generator script under `scripts/`, so run the
generator again through `scripts/run_ref.py` after changing it or its inputs. Never replace
these values with output of this package.

Run opt-in local tiers only after provisioning the required dependencies or
hardware. Keep everyday checks on the lightweight `test` group. For external
reference comparisons (OpenMM, PySCF, and similar), maintain a single
persistent external reference environment outside the repository and point
gitignored `.env` (see `.env.example`) or `MLX_ATOMISTIC_REF_PYTHON` at its
Python executable. Invoke it through `scripts/run_ref.py`, which prepends the
current checkout's `src/` to `PYTHONPATH` with zero disposable installs:

```bash
# Targeted OpenMM reference tests via the persistent external reference environment
python3 scripts/run_ref.py -m pytest --run-reference -m reference tests/test_openmm_mlx_parity.py

# OpenMM tests that also need materialized reference inputs require both flags
python3 scripts/run_ref.py -m pytest --run-data --run-reference -m "data and reference"

# Materialize pinned reference inputs once (offline copy or commit-pinned fetch)
uv run --no-project python scripts/materialize_reference_inputs.py --from-vendors
uv run --no-project python scripts/materialize_reference_inputs.py --fetch
uv run --no-project python scripts/materialize_reference_inputs.py --verify-only

# Local data tests (for example AceFF, BioEmu-2, or prepared-system fixtures)
# Set MLX_ATOMISTIC_REFERENCE_INPUTS_DIR to override results/reference-inputs
uv run --locked --no-default-groups --extra prep --group test python -m pytest --run-data -m data

# Targeted ML and BioEmu-2 data and Metal GPU verification lanes
MLX_ENABLE_TF32=0 uv run --locked --no-default-groups --group test \
  python -m pytest --run-data --run-gpu tests/test_aceff2_verification.py
MLX_ENABLE_TF32=0 uv run --locked --no-default-groups --group test \
  python -m pytest --run-data --run-gpu tests/test_tensornet2_resp.py tests/test_mlmm_resp.py
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest --run-data --run-gpu tests/test_mlip.py tests/test_mlip_dhfr.py
MLX_ENABLE_TF32=0 uv run --locked --no-default-groups --group test \
  python -m pytest --run-data --run-gpu tests/test_bioemu2_smoke.py
# PET-MAD needs no MLX_ENABLE_TF32=0. Run one size at a time (-k size_s or -k size_m).
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -rs --run-data --run-gpu tests/test_pet_metal_gates.py
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -rs --run-data --run-gpu tests/test_pet_size_gates.py -k size_s

# Full local reference suite via the persistent external reference environment
python3 scripts/run_ref.py -m pytest --run-reference -m reference

# Local Metal GPU and DFT performance tiers
uv run --locked --no-default-groups --group test python -m pytest --run-gpu -m gpu
uv run --locked --no-default-groups --extra prep --group test python -m pytest --run-perf -m perf
```

Linux CPU numerics are the routine correctness baseline. Metal is a local
development and optimization instrument on Apple Silicon: run `--run-gpu` after
touching Metal code paths (`metal_kernels.py`, `interaction_engine.py`,
`dft/_compact.py`, `_metal_precision.py`, `tensornet2.py`, `pet.py`, or
`_bioemu2_model.py`), and verify that Metal fast paths match CPU results within
declared floating-point tolerances.

A Metal test that evaluates many array shapes must limit the MLX buffer cache with
`mx.set_cache_limit` and restore the old limit in `finally`. MLX 0.33.0 rarely reuses a
buffer for another shape, so the cache can fill the memory of the Mac. Check
`mx.get_active_memory() + mx.get_cache_memory()`, because `mx.get_peak_memory()` leaves
out the cache. The [PET-MAD page](./pet-mad.md#memory-with-many-different-structures)
shows an example and the measurements.

## Dependency groups

- **`test`:** `pytest`, `pytest-cov`, `pytest-xdist`, `ruff`, and `ase`. Installed
  as the default `uv` group with no external simulators. ASE is here only for the
  calculator bridge tests. It is not a runtime dependency.
- **`docs`:** Griffe for static API documentation generation without importing
  MLX.

External reference engines (OpenMM, PySCF, and similar) stay outside
`pyproject.toml` and `uv.lock`. Provision them once in a separate persistent
environment outside the repository and point `.env` or
`MLX_ATOMISTIC_REF_PYTHON` at its Python executable for `scripts/run_ref.py`.

## Conventions

- Prove physics on tiny synthesized systems and never mock core numerics.
- Mock or guard only external boundaries such as optional packages, reference
  engines, file I/O, and network downloads.
- Keep heavy or gitignored datasets out of the fast lane by tagging them `data`.
- Write temporary outputs under `tmp_path`, never a fixed shared directory. Four
  workers run at the same time.
- Compare physics with an independent value: a closed form, an FP64 reference, or a
  published number. A finite result or agreement between two paths of the same code
  does not show that the value is right.
- Before you add a test for a bug, put the bug back and check that the test fails.
