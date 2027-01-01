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

Start with a regression that exercises the changed behavior. For example, compare the
radial SCF solution with its numerical reference after changing the eigensolver.
Use the short CPU checks for core dependency compatibility, or the Metal checks
to exercise the GPU paths listed below.

```bash
uv run --locked --no-default-groups --group test python -m scripts.ci_smoke cpu
uv run --locked --no-default-groups --group test python -m scripts.ci_smoke metal
```

The following is the broader Linux fallback for shared changes or an unverifiable
selection. Run it locally only when the focused checks cannot cover the risk.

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
CPU preamble issue (`ml-explore/mlx#2281`, `#3463`, `#4999`). The separate [hosted Metal checks](#hosted-metal) use macOS.
The opt-in `reference`, `data`, `gpu`, and `perf` tests stay skipped unless
their matching flag is passed.

Before running the CPU suite, the pull-request lane runs `scripts/select_ci_tests.py --ci`
to record a test-selection plan and a bounded runner and cache summary. The workflow sets
`CI_TEST_SELECTION_MODE: "enforce"` in `.github/workflows/ci.yml` to run narrowed file
selection for qualifying pull requests only, while the selector CLI retains
`"report-only"` as its conservative default. Restoring `"report-only"` or `"broad"` in
that workflow line returns all pull requests to the broad run in one edit.
A PR that only adds or edits Markdown guides, the README or listed CI files runs
the workflow, documentation and package boundary tests. Runtime files, shared
fixtures and dependency changes cannot enter through that rule.

Scientific changes qualify for selection when the verified two-parent merge
diff stays within a reviewed allowlist, uses regular `100644` files and passes the
static consumer checks. Source files must already exist. The eligible changes
fall into three groups.

- Molecular quantum chemistry modules on the list under `src/mlx_atomistic/qc/`
  and `tests/test_qc_*.py`.
- Periodic plane-wave DFT modules on the list under `src/mlx_atomistic/dft/`
  and `tests/test_dft.py`, `tests/test_dft_*.py`, `tests/test_mgo_*.py` or
  `tests/test_pbe_*.py`.
- Only `displacement.py` and `_species_transport.py` under `src/mlx_atomistic/`
  and their four tests under `tests/`. These are `test_displacement.py`,
  `test_collective_conductivity.py`, `test_molecular_displacements.py` and
  `test_species_transport.py`. The transport selection runs all four and
  `test_worker_origin.py`. A new package export or a reference from another
  runtime module, an unselected test or a Python script triggers the broad run.

All three selections include the selector contract, site documentation and
`tests/test_runtime_boundaries.py`, which checks package-wide source and
external-engine boundaries.
Mixed-domain changes and all other edits, including deletions, renames, non-regular
files, shared helpers, missing planner outputs and unexpected event or
history shapes, fall back to the broad all-non-slow run before `pytest` starts, and a
failing `pytest` command never retries.
When a run executes in narrowed mode, it restores compatible MLX CPU kernel caches
without saving a partial broad cache.
After a merge, CI still builds and exercises the installed wheel. When the pushed
tree exactly matches the second parent and CI passed that PR head against the
same first parent, it runs the focused CPU regressions. Direct pushes, changed
trees, missing evidence and API errors keep the broader CPU check. Release
verification is independent.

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

### Dependency checks

The Monday Ubuntu job resolves the latest compatible MLX, MLX CPU, NumPy
and SciPy in its temporary checkout. It exercises the Ne, F and B radial
PBE solutions, analytical H₂, energy conservation during NVE and the MACE
force, virial and atomic reference conventions. A successful check leaves
a marker keyed by the resolved lock, code, tests and workflow. A matching
marker avoids the install and tests. A cache miss runs the checks again.
The repository lock stays unchanged. If the upgraded checks fail, the job
keeps the failure and runs the same cases with the committed lock on that
runner. Its summary records whether the control also failed.

The CI workflow's manual choices are `locked` (the default) and `latest` for
the same focused cases. Compare the same revision under both to investigate
a dependency change. Isolate a failing dependency and reproduce the failure
before changing solver thresholds. Reserve `full` for a specific risk such as
test order or leaked state across modules. It runs all default CPU cases
including `slow` in one process under the committed lock.

```bash
uv run --locked --no-default-groups --extra prep --group test python -m pytest -rs --durations=25
```

### Hosted Metal

The [Metal workflow](../.github/workflows/metal.yml) uses GitHub's
`xcode-27` arm64 runner on pull requests that affect runtime sources,
selected GPU tests, shared fixtures, dependencies or the Metal workflow.
It also accepts manual runs. It records the OS, revision, MLX version and
device, then evaluates a matrix product on the GPU. The VM has 7 GiB, and a
minute of tests in one process can leave less free memory than the runtime
reserve. The cases therefore run in groups. Each group gets a new process and a
released file cache. Locally, all cases run in one process.

[The focused cases](../scripts/ci_smoke.py) check GTH and UPF force groups,
compact FFT round trips, bias forces, triclinic pair membership, strided products and their derivatives,
MACE custom kernel calls and long-range molecular exchange. Ozaki-II checks
compare signed integer products with an integer reference, check padded depth
and compare reconstructed binary64 results with exactly rounded dots. A small
solver case lowers the size thresholds for the test only and requires actual GPU
products alongside an explicit CPU control. Missing or skipped cases fail the job.
Results on a virtual GPU establish neither the hardware instruction used nor
performance on a physical Mac. No model download or external engine is needed.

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
# DPA-4.5-Plus. MLX_ATOMISTIC_DPA45_CHECKPOINT can name the checkpoint file.
uv run --locked --no-default-groups --extra prep --group test \
  python -m pytest -rs --run-data --run-gpu tests/test_dpa4_gates.py

# Full local reference suite via the persistent external reference environment
python3 scripts/run_ref.py -m pytest --run-reference -m reference

# Selected Metal checks and the separate DFT performance tier
uv run --locked --no-default-groups --group test python -m scripts.ci_smoke metal
uv run --locked --no-default-groups --extra prep --group test python -m pytest --run-perf -m perf
```

## Device placement

Plan each operation before assigning work. Describe the production shape
or batch, where its inputs and outputs live, the required precision and
the cost of synchronizing with the next operation. Choose the CPU, Metal
GPU or a split between them. For automatic dispatch, specify when each
route is eligible and what happens if hardware, accuracy or memory limits
exclude it. Revisit the choice when the workload changes.

`project-derived` These are planning targets. The linked implementations
and tests identify current coverage. A target alone gives no timing evidence.

| Operation and workload | Production placement and rationale | Smallest useful check |
| --- | --- | --- |
| Four or five state kinetics, gate counts, lifetime fits and sums of channel rates | CPU float64 for small matrices and scalar statistics. Consider batching only when many independent protocols dominate the run. | Use analytic photon counts and hold out one intensity. Check signed gaps and spin factors. |
| Protein preparation, atom mapping and [whole-group charge selection](../src/mlx_atomistic/qc/embedding_selection.py) | CPU for topology, spatial queries and discrete selections. Reuse indices for the same frame and selection. | Keep a complete water across a cutoff and check atom order and total charge. |
| State assignment and excited-state forces | CPU for matching a few roots in a common orbital basis. Eligible [tensor contractions](../src/mlx_atomistic/qc/_excited_metal.py) and [gradients](../tests/test_qc_embedding_and_grad_metal.py) can run on Metal. | Change orbital phases without changing the physical state. Compare a matched gradient on both paths. |
| Closed-shell orbital response for RI-CIS and RI-MP2 gradients | CPU FP64 search directions can use [factored exchange](../src/mlx_atomistic/qc/grad.py) when two occupied panels fit in the space of one AO panel. Every true residual, including certification of a Metal candidate, uses the full CPU density. | Compare the [explicit orbital Hessian](../tests/test_qc_cphf_exchange.py) with the returned Z-vector. Check the QM and embedding gradients after a CPU refinement. |
| [Embedding potentials](../src/mlx_atomistic/qc/_embedding_metal.py), exchange and correlation | Use the existing size and precision policies. Small or accuracy-sensitive work can stay on CPU. Eligible large contractions use Metal within the workspace budget. | Check a CPU case and a case that reaches the intended kernel. Verify the reason for any fallback. |
| Repeated MD force evaluation, periodic DFT grid transforms and ML potential inference | Target Metal for supported repeated array work. Keep intermediates on device across steps. Prepare inputs and summarize results on CPU where needed. | Run one representative step, transform or batch. Check [device residency](../tests/test_wave_e_gpu_residency.py) and numerical parity. |
| New ML models | Establish a CPU reference on a small case. Identify candidate Metal operations before designing the data layout. | Compare energies, gradients or state order at fixed inputs. Verify each accelerated operation before claiming GPU coverage. |
| [Molecular DFT](../src/mlx_atomistic/qc/mol_ks.py), [TDDFT](../src/mlx_atomistic/qc/mol_tddft.py), [dispersion](../src/mlx_atomistic/qc/dispersion.py), [periodic](../src/mlx_atomistic/qc/periodic_embedding.py) and [polarizable embedding](../src/mlx_atomistic/qc/polarizable_embedding.py), and [ensemble spectroscopy](../src/mlx_atomistic/qc/ensemble_spectroscopy.py) | CPU float64 for reference quadrature, [D3(BJ) dispersion](../src/mlx_atomistic/qc/dispersion.py), exchange-correlation and Becke-weight terms of [KS nuclear gradients](../src/mlx_atomistic/qc/mol_ks_grad.py) (their three-center integral and point-charge terms can use Metal), [RHF/UHF stability and spin-purity gates](../src/mlx_atomistic/qc/stability.py), [Kohn–Sham stability](../src/mlx_atomistic/qc/ks_stability.py), [FSSH](../src/mlx_atomistic/qc/nonadiabatic.py), and small systems. Opt-in Metal FP32 uses IEEE-754 24-bit `_gpu_gemm_fp32_nn` and `_gpu_gemm_fp32_nt` contractions (never raw 10-bit TF32 `mx.matmul`) with bounded cache caps for grid XC contractions, RI exchange/response builds, Ewald reciprocal sums, induced-dipole iterations, and batched cross-frame spectra. | Compare energies, gradients, excitation spectra, and state order on matched CPU and Metal fixtures. Verify each accelerated kernel before claiming GPU coverage. |

For molecular DFT, TDDFT and mVenus workloads, check these additional constraints.

1. **Precision and screening on Metal.** `source` Molecular DFT and
   TDDFT contractions on Metal keep IEEE-754 24-bit precision through
   `_gpu_gemm_fp32_nn` and `_gpu_gemm_fp32_nt` (never raw 10-bit TF32
   `mx.matmul`) inside bounded scratch and cache limits. Three-center
   integral builds screen primitive pairs and can apply Cauchy-Schwarz
   bounds. Molecular grids prune angular points and negligible weights, and
   XC kernels mask low densities. `current-verified`
   [`eval_ao_on_grid`](../src/mlx_atomistic/qc/mol_grids.py) screens
   atomic-orbital shells against each grid chunk bounding box and point
   using conservative `1e-15` upper-bound cutoffs, while
   [`eval_ao_on_grid_deriv2`](../src/mlx_atomistic/qc/mol_ks_grad.py)
   remains unscreened so GGA nuclear gradients gain no AO speedup there.
2. **Ensemble batching and frozen holdouts.** `current-verified`
   [`ensemble_spectroscopy.py`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py)
   batches the broadening of precomputed transitions across frames.
   [`prediction_protocol.py`](../src/mlx_atomistic/qc/prediction_protocol.py)
   fingerprints a declared protocol with SHA-256 and compares dark-state
   mechanisms by BIC. See [what it covers](./mvenus-validation.md#5-freeze-the-prediction-protocol) in step 5.
3. **Excited-state gradient quantum fallback and responsive dynamics (`project-derived` fallback policy, `current-verified` supporting modules).**
   If paired `S1` geometry relaxation exceeds the `15 meV` `RI-CIS` Stokes-shift
   budget, use the `RI-TDA` hybrid and range-separated excited-state analytical
   gradients in [`mol_tda_grad.py`](../src/mlx_atomistic/qc/mol_tda_grad.py) as
   the quantum fallback. They are tested on small molecules only and have not
   run on `mVenus`. The other supporting modules are
   [`nonadiabatic.py`](../src/mlx_atomistic/qc/nonadiabatic.py) (`FSSH` surface
   hopping) and [`polarizable_embedding.py`](../src/mlx_atomistic/qc/polarizable_embedding.py)
   (AMOEBA Thole induced dipoles).

For each task, name the analytic or CPU reference, tolerance and the
[check on the intended device](#verifying-the-execution-device).
Independent CPU checks can run in parallel. Coordinate Metal checks across
worktrees so one job uses the GPU at a time.

## Verifying the execution device

Linux CPU tests provide the routine correctness baseline. Hosted Metal checks
cover a small set of device paths. Verify hardware-specific behavior on a
matching physical device.

Start with the [production operation](#device-placement) and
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

For a daily comparison on a shared machine, use the same inputs and
precision policy for both variants. Change one factor. Compare the result
first, then the work done. For example, changing only a point-charge field
should require no new three-center integral build. A single clock reading
cannot establish that property.

Low Power Mode is suitable for a local development baseline. Record the
power mode, device, input dimensions, precision, actual dispatch and timed
region. Use one CPU math thread for small reference probes and serialize
GPU probes. Stop after a discriminating case passes. Reserve full sweeps
and calibration for the separate conditions below.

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

## Derivatives and numerical precision

`source` The default `backend="auto"` in `RHFConfig`, `UHFConfig`,
`RIMP2Config` and `RIUMP2Config` chooses CPU float64 or Ozaki-II once
per solve. The [planner](../src/mlx_atomistic/qc/_dispatch.py) checks
device and memory constraints, exchange tolerances, or active spin
channels and energy gaps before rounding inputs. Inspect `backend_used`
and `gemm_info` to see what ran. Production solves do not time both
backends or repeat a calculation for parity.

Ozaki-II uses signed INT8 inputs and INT32 accumulation on a Metal GPU
stream. On macOS 26 or later the first use of each tile requests Metal
Performance Primitives `matmul2d`. If the compiler rejects the cooperative
tensor allocation on a virtual GPU, that tile uses a signed integer Metal
kernel with the same packed inputs, output and workspace. Both routes
keep the reduction and reconstruction on the GPU. Device names do not
determine eligibility. The solver still checks memory, input range and
numerical tolerances. Execution failures propagate to the caller.

The separate QC FP32 path checks the two MPP tile heights once with a
product that would change if operands were rounded to TF32. Gradients,
MP2 and electronic response share this result. The check runs on the GPU
even when the caller enters a GPU stream from a CPU default. A failed
precision comparison keeps the existing precision-checked alternatives.
Memory and execution failures propagate to the caller.

`source` UHF and ROHF search for a saddle point after convergence. This part
runs on the CPU in float64 for every backend, and `gemm_info` does not list
it. Set `stability="off"` to time the iterations alone. See the
[stability settings](./runtime-boundaries.md#molecular-scf-results-and-starting-guesses).

`project-derived` The [Ozaki-II tests](#ozaki-ii-precision-checks)
check admitted raw dots against a single rounding to IEEE 754 binary64.
QC row rounding and the double-float energy reduction need separate
[analytic energy checks](../tests/test_qc_auto.py). Use the
[structural planner](#checking-automatic-qc-dispatch) during
development. Change thresholds only after an approved offline calibration
on a quiescent host with normal power mode and AC power. Compare warmed wall
times, numerical differences and actual routes. Include active and cached
memory in performance reports.

Keep a pure MLX energy path as the derivative reference. Check forces with
coordinate perturbations, virials with homogeneous strain, and parameter
gradients with a short fixed-seed trajectory. Track neighbor-list validity over
the entire perturbation, keep discrete choices such as image indices outside the
gradient, and add custom vector-Jacobian products only after matching the
reference.

| Operation | Precision experiment | Decision criterion |
| --- | --- | --- |
| Model message passing | Compare FP16 and BF16 with FP32 on supported hardware | Force tails and derivative errors at a measured latency and memory cost |
| Geometry and integration | Compare FP32 with compensated / dual-single position, velocity, and SHAKE updates | Long-run drift, constraint residuals, and restart reproducibility |
| Compact DFT and QC reductions | Compare device sums with Ozaki-II and selective CPU FP64 over shared memory | SCF residuals, force balance, stress, and wall time including synchronization |

Do not infer storage traffic, accelerator use, power, or throughput from unified
memory capacity. The
[MgO frozen-operator study](./dft-gth-transferability.md#precision-at-higher-cutoffs)
shows why an accurate final scalar sum alone can leave inaccurate orbital
actions. Test higher-precision kernels where the measured error originates.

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
  A dot that cancels almost completely in a single-column product goes to
  float64 BLAS instead, with the reason `dynamic range exceeds ozaki headroom`.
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

For RHF, UHF, ROHF, RKS and UKS, `backend_used="ozaki"` identifies the
selected exchange backend. Inspect each entry in `gemm_info` for the route
that ran. The Ozaki exchange path records each dispatched half-transform
in order before the final contraction of its panel. Look for
`[occupied half-transform]` or `[density half-transform]` in `reason`.
For example, a narrow occupied space can run the half-transform on BLAS
and the larger Gram product on Metal. The log omits direct NumPy work
such as the Coulomb build and diagonalization.

For molecular CAM-B3LYP, `RKSConfig.backend` and `UKSConfig.backend` govern
both full-range and long-range exchange. The CPU path uses float64. Automatic
Ozaki-II selection checks both metric ranks against the same set of live
factors. An explicit `mlx_fp32` solve shares a 512 MiB residency cap across
the two factors and streams slabs for a factor that does not fit. Only the
full-range factor contributes to the Coulomb matrix. The quadrature grid
has its own backend setting.

To check a Metal request, look for `long-range occupied exchange` or
`long-range density exchange` in each `gemm_info` entry's `reason`. The latter
applies to a supplied starting density. A `gpu` route indicates an Ozaki-II
product, `gpu_fp32` indicates an FP32 Metal slab and `blas` records a CPU
fallback. The [CAM-B3LYP tests](../tests/test_qc_ks_lr_exchange.py) compare
water and the hydroxyl radical with explicit spin contractions and CPU
analytical forces from the resulting orbitals.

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
- **`docs`:** Griffe checks documentation against Python signatures without importing MLX.

External reference engines (OpenMM, PySCF, and similar) stay outside
`pyproject.toml` and `uv.lock`. Provision them once in a separate persistent
environment outside the repository and point `.env` or
`MLX_ATOMISTIC_REF_PYTHON` at its Python executable for `scripts/run_ref.py`.

## Documentation sources

Write guides in `docs/*.md` and benchmark reports in `docs/benchmarks/*.md`.
Start each file with an H1 and use relative links to other guides and
repository files. Keep internal plans out of these directories.

Describe public classes, methods and functions in Google-style docstrings.
See [`core.py`](../src/mlx_atomistic/core.py) for examples. Ruff checks for
missing docstrings (D101, D102 and D103) and incomplete argument descriptions
in `Args:` sections (D417). Preparation and benchmark tooling are outside the
public API reference.

CI and release checks validate guide titles, relative links and documented
parameter names. They parse Python source without importing the package or
writing website files. You can run the same checks in the primary checkout.

```bash
uv run ruff check src tests scripts
uv run --locked --isolated --only-group docs python -B scripts/check_docs.py
```

The [App Automaton repository](https://github.com/appautomaton/appautomaton.github.io/tree/main/sites/mlx-atomistic)
handles page layout, navigation, search and publishing.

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
