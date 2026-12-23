# Testing

The test suite is split into tiers so everyday pull-request checks finish
quickly and deterministically on CPU, while heavier or hardware-bound lanes run
on demand.

## Tiers (pytest markers)

- **(unmarked):** fast unit tests covering pure functions and tiny synthesized
  systems (2 to 10 atoms, 1 to 5 steps). This default lane finishes in seconds.
- **`slow`:** long-running physics, SCF, or benchmark tests taking longer than
  about one second.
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
uv run --locked --no-default-groups --extra prep --group test python -m pytest -m "not slow"
```

GitHub Actions runs this command on `ubuntu-24.04` with the `mlx-cpu` extra.
The workflow targets `ubuntu-24.04` because `mlx-cpu >= 0.33.0` ships
`manylinux_2_39` wheels (`glibc >= 2.39`) and resolves the earlier `g++-13`
CPU preamble issue (`ml-explore/mlx#2281`, `#3463`, `#4999`). Hosted macOS
virtual machines cannot run the MLX suite because Metal initialization aborts
without a GPU (`ml-explore/mlx#3148`).
The opt-in `reference`, `data`, `gpu`, and `perf` tests stay skipped unless
their matching flag is passed.

The pull-request and release workflows also install the wheel in an
isolated environment with only its core dependencies. The check verifies
the installed module path, runs a two-atom MD trajectory and evaluates
Gamma-point DFT stress on CPU. To run the same check locally, use a clean
wheel output directory.

```bash
uv build --wheel
uv run --no-project --isolated --python 3.13.12 --with dist/mlx_atomistic-*-py3-none-any.whl python -I scripts/check_installed_wheel.py
```

The scheduled and manual Linux CPU lane includes `slow` tests and coverage:

```bash
uv run --locked --no-default-groups --extra prep --group test python -m pytest --cov=mlx_atomistic --cov-report=term-missing
```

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

- **`test`:** `pytest`, `pytest-cov`, `pytest-xdist`, and `ruff`. Installed as
  the default `uv` group with no external simulators.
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
- Write temporary outputs under `tmp_path`, never a fixed shared directory.
