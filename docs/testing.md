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

Before running the CPU suite, the pull-request lane runs `scripts/select_ci_tests.py --ci`
to record a proposed test-selection plan and a bounded runner and cache summary. The
workflow checks in `CI_TEST_SELECTION_MODE: "report-only"` as its default setting, so
every pull request and branch push still executes all non-slow tests while logging the
proposed candidate set. Setting `CI_TEST_SELECTION_MODE: "enforce"` in
`.github/workflows/ci.yml` activates narrowed file selection for qualifying pull
requests only, and restoring `"report-only"` or `"broad"` switches back in one line.
Selection never applies to `push`, `schedule`, `workflow_dispatch`, or release runs. A
pull request qualifies for narrowed selection only when its verified two-parent merge
diff stays within one reviewed allowlist (molecular quantum chemistry modules under
`src/mlx_atomistic/qc/` with `tests/test_qc_*.py`, or periodic plane-wave DFT modules
under `src/mlx_atomistic/dft/` with `tests/test_dft.py`, `tests/test_dft_*.py`,
`tests/test_mgo_*.py`, or `tests/test_pbe_*.py`) using regular `100644` file modes and
zero static consumer drift.
Mixed-domain changes and all other edits, including deletions, renames, non-regular
files, shared helpers, workflow edits, missing planner outputs, and unexpected event or
history shapes, fall back to the broad all-non-slow run before `pytest` starts, and a
failing `pytest` command never retries.
When a run executes in narrowed mode, it restores compatible MLX CPU kernel caches
without saving a partial broad cache. Do not switch `CI_TEST_SELECTION_MODE` to
`"enforce"` until hosted `report-only` summaries on both qualifying and broad pull
requests confirm expected candidate coverage, runner counts, and cache behavior.
Preview the selector decision locally against `main`:

```bash
uv run --no-project --python 3.13.12 python scripts/select_ci_tests.py --base main --target HEAD
```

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

## Verifying the execution device

Linux CPU tests provide the routine correctness baseline. Metal is a local
target for GPU validation and performance checks on Apple Silicon.

Start with the [production operation](./roadmap.md#device-placement) and
the question the check should answer. A code review or a call-count assertion
can establish that a redundant calculation was removed. Time an operation
only when the decision depends on its cost.

1. **Check numerical correctness.** Use a small analytic case or a CPU reference
   with declared tolerances. For a change to a
   Metal path, run the focused `--run-gpu` test and check parity on the same
   inputs. The flag enables the test. The test must select the intended
   device or backend and verify execution.
2. **Check dispatch.** Choose the smallest case that still exercises the
   production kernel, precision and data layout. Record the requested and
   observed routes. For [automatic QC](#checking-automatic-qc-dispatch),
   inspect `backend_used` and the `route`, `reason` and `copy_bytes` of each
   relevant `gemm_info` entry. A small product
   can run on CPU BLAS even when the solver requests Ozaki. A skipped test,
   a simulated hardware profile or a CPU fallback leaves GPU execution
   unverified. A forced Metal run checks the kernel only. Check automatic
   selection separately when it matters.
3. **Measure on the target device when needed.** Time CPU work on CPU and
   Metal work on Metal. For a mixed path, account for the handoff as well as
   each stage. Prepare inputs before timing a kernel and finish pending work.
   For lazy MLX results, call `mx.eval` on the outputs before stopping the clock.
   Include packing, copies and synchronization in a whole-stage measurement.
   Keep reference calculation and file output outside the interval unless
   they are part of the operation being measured.

For example, a change to the charge selector needs a CPU check of group
membership, atom order and charge. A change to the Metal potential kernel
needs a case that actually evaluates that kernel on the selected field.
For a change to the handoff, also check how often the field is packed or
read back. Unified memory still allows copies and synchronization stalls.

Keep daily probes to seconds and label timing `dev-qualitative` with
`calibration_eligible=false`. If the smallest representative case exceeds
the development budget, record the unverified route and defer its timing.
Reserve crossover changes for an approved calibration window.

A Metal test that evaluates many array shapes must limit the MLX buffer cache with
`mx.set_cache_limit` and restore the old limit in `finally`. MLX 0.33.0 rarely reuses a
buffer for another shape, so the cache can fill the memory of the Mac. Check
`mx.get_active_memory() + mx.get_cache_memory()`, because `mx.get_peak_memory()` leaves
out the cache. The [PET-MAD page](./pet-mad.md#memory-with-many-different-structures)
shows an example and the measurements.

## Ozaki-II precision checks

Run the focused tests before timing a change to packing, integer accumulation,
reconstruction or quantum chemistry (QC) dispatch. The first command runs in
the Linux CPU lane. Use the second on a supported Apple Silicon Metal device.

```bash
uv run --locked python -m pytest tests/test_ozaki_precision.py -m "not gpu"
uv run --locked python -m pytest --run-gpu -ra tests/test_ozaki_precision.py \
  tests/test_qc_rhf_mp2.py::test_ozaki_h2o_frozen_energies
```

- **Raw dot products** (`project-derived`). For finite inputs admitted by
  Ozaki-II, the target is the exact dot rounded once to IEEE 754 binary64
  with `roundTiesToEven`. Compare the bits, including the sign of a nonzero
  value that rounds to zero. The small analytic cases straddle rounding
  midpoints, the normal range and overflow. This contract covers dot results.
  It makes no claim about a complete IEEE 754 arithmetic environment, other
  rounding modes or exception flags. The explicit GPU path rejects nonfinite
  inputs and products beyond its integer capacity.
- **QC pre-rounding** (`project-derived`). The test computes `1 + tail - 1`
  with zero padding to a dot length of 1024. The exact answer is the original
  tail. With unit row maxima, target prefixes of 16 and 18 moduli give grid
  steps of `2^-56` and `2^-63`. Only one term can change, so the absolute
  error limits are half a step, `2^-57` and `2^-64` respectively. These bounds
  apply to this fixture only. Keep them independent of the implementation.
- **Water energies** (`historical-frozen`). The Metal integration test feeds
  the restricted Hartree-Fock orbitals into second-order Møller–Plesset
  perturbation theory (MP2). It checks convergence, actual GPU dispatch and
  the four stored PySCF energies in `tests/fixtures/qc/h2o_sto3g_ri.npz` within
  `1e-10` Hartree each. It needs no live PySCF run or duplicate CPU solve.

For broader coverage run `uv run --locked python -m pytest --run-gpu -ra
tests/test_ozaki_*.py tests/test_qc_rhf_mp2.py`. This adds exact rational
checks, complex products, split contractions, capacity rejection and CPU
comparisons. Check that Metal cases ran before reporting GPU accuracy.
Different summation orders can give different binary64 answers in NumPy
BLAS. Use exact or analytic answers to decide rounding correctness and keep
reference checks outside the timed region of performance benchmarks.

### Checking automatic QC dispatch

`RHFConfig`, `UHFConfig`, `RIMP2Config` and `RIUMP2Config` default to
`backend="auto"`. Inspect `result.backend_used` for the resolved backend and
`result.gemm_info` for individual contractions. Set `backend="cpu"` for
reproducible CPU runs or `backend="ozaki"` to request Ozaki-II explicitly.
The latter still checks the hardware and can use BLAS for small products.
Where supported, `mlx_fp32` requires an explicit request.

Automatic dispatch plans exchange once before the self-consistent field
loop. For correlation it uses the active orbitals after freezing and the
transformed factors before any row rounding. Both plans respect
`MLX_ATOMISTIC_DEVICE=cpu`, the current device, the configured workspace
and a unified memory estimate that includes MLX active and cached bytes
and the resident integral factors. No solver times both backends or runs
a second solve to check parity. Execution errors propagate.

For MP2, every active spin and tail tile must fit the prepacked Metal
path. The double-float reduction has a narrower exponent range than
binary64. The automatic policy keeps small relative orbital gaps and
extreme input scales on CPU. These checks cannot guarantee an absolute
error bound on every correlation energy.

The following tests use synthetic inputs and require no reference engine.
Two nonzero transitions with gaps of 4 and 2 Hartree give analytic
same-spin and opposite-spin energies (`project-derived`). The integration
test checks the default Metal route against those values within `1e-12`
Hartree without a second correlation solve.

```bash
uv run --locked python -m pytest tests/test_qc_auto.py -m "not gpu"
uv run --locked python -m pytest tests/test_qc_auto.py --run-gpu -m gpu -ra
```

For daily development checks, use `--mode dev --structural-only` for
zero-allocation metadata planning on any shape (explicitly recording assumed
hardware and operand bounds while leaving executed route and parity unobserved),
or omit `--structural-only` on a tiny dev fixture within the pre-allocation
budget.

To recalibrate the policy, run the paired benchmark on an idle machine with
`--mode formal`. It times exchange Gram products including row rounding, one
full RHF or UHF iteration, and complete correlation solves including the orbital
transformation. A single iteration measures the exchange decision without
claiming convergence. The first round warms each path. Six measured rounds
cover all permutations of CPU, Ozaki-II and automatic solver dispatch.
The standalone Gram timings compare the two explicit routes. Compare
median times, actual routes and numerical differences before changing a
threshold. Omit `--crossover` for the larger synthetic cases. Passing
`--mode formal` records intent only, and rows stay `calibration_eligible=false`
and `evidence_status=unverified` until normal power mode, AC power supply, a
quiescent host, an approved calibration window, at least six counterbalanced
repeats, and paired CPU/Ozaki parity, route, and memory checks are verified.

```bash
uv run --locked python scripts/benchmark_qc_dispatch.py --mode dev --method mp2 --case 68_258_1080_f19 --structural-only
uv run --locked python scripts/benchmark_qc_dispatch.py --mode dev --method mp2 --case dev_small
uv run --locked python scripts/benchmark_qc_dispatch.py --mode formal --repeats 6 --crossover
```

### Checking buffer reuse

The Metal tests in `tests/test_ozaki_metal.py` check shared memory and
result lifetime. A contiguous, native-endian, read-only input of at least
16 MiB can share its word buffer when Metal accepts the allocation. Leave
the backing storage unchanged through every alias until the call returns.
Writable inputs keep snapshot semantics. QC can share its privately rounded
panels without freezing caller-owned arrays.

A single unpadded real output tile can back a writable NumPy result. The
view holds the MLX allocation until the caller releases it. Complex, padded
and multi-tile results use a separate allocation. The synchronous host API
still waits for reconstruction and checks for invalid results. In the
Ozaki benchmark, `copy_bytes` estimates explicit copies and metadata reads.
It excludes shared word buffers. It does not measure physical memory traffic.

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
