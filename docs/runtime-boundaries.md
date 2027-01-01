# Runtime Boundaries

`mlx_atomistic` is the primary trajectory generator and product runtime for this
repo. The project can use external engines for reference runs and validation,
but project-owned trajectories should come from the MLX implementation unless a
future spec explicitly changes that boundary.

## Core Runtime

- `src/mlx_atomistic/` contains the MLX/Metal simulation library: force terms,
  neighbor-list/runtime paths, integrators, reports, and benchmarks.
- Core package dependencies stay lean: MLX, NumPy, and SciPy are the runtime
  surface in `project.dependencies`.
- `src/mlx_atomistic/prep/` prepares and validates inputs for MLX-ready artifacts.
  `src/mlx_atomistic/prep/builder/` provides a pure-Python zero-OpenMM builder
  (structure cleaning, pH protonation, OpenMM-format XML force-field matching,
  CHARMM RTF/STR/PRM-to-XML conversion, periodic TIP3P solvation and ionization,
  and small-molecule import) backed by bundled AMBER `ff14SB` and TIP3P XML data
  under `src/mlx_atomistic/prep/ff_data/` (attributions in
  [`src/mlx_atomistic/prep/ff_data/FF_DATA_NOTICES.txt`](../src/mlx_atomistic/prep/ff_data/FF_DATA_NOTICES.txt)).
  OpenMM and LAMMPS never sit on the runtime or preparation path.

## Calculation state and outputs

Pass arrays or validated result objects directly between stages in one
process. Keep ownership local to the calculation. Worktrees share installed
dependencies, but a shared Python environment gives separate processes no
access to each other's arrays.

| Operation | What the next stage may assume |
| --- | --- |
| Reuse immutable data | Check every input that defines the reused quantity. At fixed QM geometry and basis, external point charges change the one-electron potential and nuclear energy. The electron repulsion factors remain reusable. |
| Warm start | A density or orbital guess starts a new solve. Recheck convergence and state identity. |
| Continue a paused calculation | Restore a compatible accepted state, including the iteration cursor and required solver history. Reject stale or incomplete state. |
| Export or recover | Write only requested outputs, recovery checkpoints or scientific evidence. Exporting a snapshot must leave the running calculation unchanged. |

Use the smallest handoff that preserves the required state.

| Next action | Entry point | Check before proceeding |
| --- | --- | --- |
| Inspect and advance MD | [`sim.inspect()` and `sim.run(steps)`](production-md.md#interactive-in-memory-simulation-runtime) | Keep the same live session. Check the current step and time. |
| Analyze samples in a child process | [`sim.attach_sink(ring)`](md-shared-memory.md) | Pass the reader its anonymous pipes at launch. Finish all array use before acknowledging the sample. Only the simulation owner advances the integrator. |
| Resume periodic PBE | `run_periodic_scf(..., continue_from=handle)` | Use a nonempty continuation from a paused result or a [pressure refusal](dft-scf-core.md#host-memory-pressure-during-a-run) in the same process with unchanged inputs. If the solve converged, stop. A fresh density or orbital guess starts a new solve. |
| Move a molecule to a nearby geometry | [`project_scf_guess`](#molecular-scf-results-and-starting-guesses) | Use the same atom order, coordinate frame, charge, spin and orbital basis. Build the target integrals for the new coordinates. |
| Run molecular MD, a minimization or a scan | [`reuse_previous_scf=True`](#starting-from-the-previous-geometry) on `QCForceTerm` or `KSForceTerm` | Each SCF then depends on the one before. Keep tight SCF limits and check the electronic state. |
| Change a molecular embedding field | `vacuum.with_point_charges(system, basis, field)` | Keep the quantum geometry, electron count and bases fixed. Solve the electronic state for each field. |

When adding a consumer, check that observing or exporting leaves the next
scientific result unchanged. Compare continuations with uninterrupted runs
and reused calculations with independent builds. Check copies, retained
bytes and calls to expensive kernels as well as numerical agreement.

Account for simultaneously live arrays, scratch space and retained samples.
Count shared storage once. Keep observation frequency independent of disk
publication. A memory limit must never trigger an implicit spill to files,
including files on a RAM disk. In-memory state ends with its process unless
the caller explicitly arranges durable recovery or shared storage.

### Molecular SCF results and starting guesses

Use `qc.summarize_scf(result)` for RHF, UHF, ROHF, RKS or UKS. It reads
recorded diagnostics without copying orbitals or retaining grid arrays.
Check `converged` separately from `stability`. An untested state gives
`"not_checked"`. An unfinished search without a negative direction gives
`"inconclusive"`. A negative direction establishes `"unstable"` within the
tested channel, even if the lowest root has not converged.

For a converged Hartree–Fock state, pass `check_stability_with=integrals`
to request a fresh orbital Hessian analysis. This takes extra work. Read
`channels` for the perturbations tested and `stability_check` to distinguish
the short UHF or ROHF search (`"screen"`) from the converged analysis
(`"davidson"`). `"no_instability_found"` applies only to those rotations. It cannot establish the lowest energy across electronic
states. `summarize_scf` does not test a polarizable RHF calculation. Pass its
complete result to
[`qc.analyze_rhf_stability`](../src/mlx_atomistic/qc/stability.py) with integrals
that include the permanent charges. The induced dipoles then relax at every
rotation. This needs float64 and the direct dipole solver.

A converged UHF or ROHF state can be a saddle point, because convergence only
means that the energy is stationary. Its data are valid for that point, which
need not be the state you want. The `stability` setting of `qc.UHFConfig` and
`qc.ROHFConfig` decides what happens after convergence:

| Setting | Extra work | Result |
| --- | --- | --- |
| `"off"` | None | The state as converged, marked `"not_checked"` |
| `"check"`, the default | At most 60 Hessian products | The same state, with a warning if it is a saddle point |
| `"follow"` | The search, then a minimization for each of at most three moves | A lower state if one is found, searched again at the end |

```python
state = qc.run_uhf(integrals, spin=1, config=qc.UHFConfig(stability="follow"))
print(state.total_energy, state.s_squared, state.stability, state.stability_moves)
print(qc.analyze_uhf_stability(state, integrals).status)
```

`current-verified` on 2026-12-31 for NO₂ with def2-TZVP, bond length 1.1934 Å
and angle 134.1°, on the CPU in float64. The default start converges to a
saddle point at −204.04587 Eh. Following it gives −204.11999 Eh, 195 kJ/mol
lower and without an instability in real orbital rotations. Starts from ROHF
orbitals, from neutral atoms and with `mix_homo_lumo=True` reach the same state.

- **Proof.** `"unstable"` proves a saddle point. `"no_instability_found"` means
  that a short search found no way down. `analyze_uhf_stability` converges the
  lowest eigenvalues and is the stricter test. None of these proves the lowest
  state, so compare several starts when the state matters.
- **Units.** `lowest_curvature` is the full second derivative of the energy. It
  is twice the value that `analyze_uhf_stability` reports.
- **Spin.** The lower state can have more spin contamination. Triplet Si₂ with
  def2-SVP gains 0.010 Eh while ⟨S²⟩ rises from 2.02 to 2.60. Read `s_squared`
  before you use such a state as a reference for UMP2 or excited states.
- **Chosen states.** `"follow"` never leaves an `initial_density` that is
  stationary within `grad_tol`, even if tighter energy or density limits need
  more iterations to confirm it. It can leave a starting guess. `run_uhf` does
  replace a given state with an occupied orbital above an empty one. It warns,
  and `"follow"` can then continue from the new state. `run_rohf` keeps any
  stationary `initial_mo_coefficients`, in whatever order.
- **Device.** The search and the minimization run on the CPU in float64 after
  every backend. With `backend="mlx_fp32"`, `"follow"` rebuilds the Fock
  matrices there once before its first move. `backend_used` and `gemm_info`
  describe the iterations before the search.
- **Other methods.** `run_ri_ump2`, `run_uhf_gradient`, `run_riump2_gradient`,
  `run_ri_ucis` and `run_ri_uadc2` run UHF with the same default when they get
  no UHF result. They then repeat the CPU search and its warning at every
  geometry. Pass `uhf_config=qc.UHFConfig(stability="off")` to skip it, and
  keep the tight limits that gradients need.
- **Cost.** `dev-qualitative` For cations and radicals of 180 to 246 orbitals
  with def2-SVP, the check added 0.6 to 1.1 times the time of the SCF
  iterations. Leaving one saddle point of the anthracene cation added about
  six times the SCF time. Without a saddle point, `"follow"` costs no more than the
  check.

The CIS and TDA solvers refuse a reference when their lowest root is not above
10⁻⁶ Eh. A state then lies at or below the reference. This also occurs for a
determinant that was excited on purpose, for a stretched bond and for a
spatially degenerate open shell. Pass `allow_unstable_reference=True` to inspect
such roots. The result then reports `reference_stable_in_subspace=False`. All
roots can be positive for an unstable reference, as for NO₂ with def2-SVP.

`run_ri_cis_d`, `run_ri_adc2` and `run_ri_uadc2` always refuse such a reference,
because their corrections expand around it. The two ADC(2) solvers also refuse
a root at or below the MP2 ground state. Spin-flip TDA (`run_ri_sftda`) has no
such check, because its target states can lie below the high-spin reference by
design. `minimize_energy` shortens a trial step that reaches a refused geometry
and raises the error only for the starting geometry.

For a closed-shell ADC(2) calculation, inspect `backend_used` for the
folded operator and `eri_precision` for the supplied integral factors.
The two can differ. The read-only `folded_residual_norms` array reports
each returned root's residual in Hartree per unit singles norm on that
operator. Metal uses separate limits for the secular equation and the
antisymmetric component of the projected matrix. Check the residual
explicitly when a study requires a tighter limit.

Keep the original RHF orbitals and RI factors to check selected roots
in CPU float64. This example uses a study limit of 1e-5 Hartree.

```python
from mlx_atomistic import qc

states = qc.run_ri_adc2(rhf, integrals, n_roots=2, backend="metal")
first, = qc.evaluate_adc2_residuals(rhf, integrals, states, state_indices=[1])
if not states.converged or max(states.folded_residual_norms[0], first.residual_norm) > 1e-5:
    raise RuntimeError("The first ADC(2) state failed the numerical check")
```

State indices start at one. A single call transforms the supplied factors
once and evaluates one folded action per selected state. It runs no SCF or
eigensolver. This check can detect a discrepancy between the two operators.
It cannot test the accuracy of the original integral fit, the charge
environment or the assignment of a state across geometries.

A Kohn–Sham state also needs its molecule and basis, because the search
integrates the exchange-correlation response on the SCF grid. Call
[`qc.analyze_rks_stability`](../src/mlx_atomistic/qc/ks_stability.py) or
`qc.analyze_uks_stability` with the unchanged result and its integrals.
They cover LDA, GGA, global hybrids and CAM-B3LYP in float64 on the CPU.
They refuse other range-separated functionals, FP32 results and results
that do not record or reproduce their own model. For CAM-B3LYP they
rebuild the long-range exchange factor once, so pass the `aux_basis` of
the SCF if it is not the default of the orbital basis. The curvature is
that of the SCF energy, so its eigenvalues are not excitation energies.
Use the medium grid or a finer one for open-shell atoms and linear
molecules. Their free rotations of a partly filled shell can look
unstable on a coarse grid.

```python
state = qc.run_rks(integrals, basis, grid, functional="b3lyp")
found = qc.analyze_rks_stability(state, integrals, system=molecule, basis=basis)
if found["rks_to_uks_triplet"].status == "unstable":
    print("a broken-symmetry UKS state has lower energy")
```

To leave an unstable state, turn its orbitals along the reported direction
and start a new SCF from that density. You choose the state to follow, the
direction and the step. No solver does this on its own.

```python
mode = found["rks_to_uks_triplet"]
start = qc.rotate_ks_density(
    state, mode.unstable_rotation_vector,
    stability_channel=mode.stability_channel, step_size=0.5,
)
broken = qc.run_uks(integrals, basis, grid, functional="b3lyp", initial_density=start)
again = qc.analyze_uks_stability(broken, integrals, system=molecule, basis=basis)
```

- **Same model.** Keep the integrals with their point charges, the basis,
  the grid, the density floor, the functional and the spin. For CAM-B3LYP
  also pass the same `b_tensor_lr`. Otherwise the two energies cannot be
  compared.
- **Same orbitals.** Use the direction only with the result that was
  analyzed. A repeated SCF can return other orbital signs.
- **Step.** No step suits every state. For a lithium atom in a 2p state
  with CAM-B3LYP, steps of 0.05 and 0.25 led back to that state, while 0.75
  and −0.75 reached the 2s state. Try both signs, because the energy can
  differ between them.
- **Result.** Check convergence and stability again before you compare
  energies. A stable state need not be the lowest one.
- **Channel.** An unstable `"rks_internal_singlet"` shows that a closed-shell
  density of lower energy exists. Pass its single density to `run_rks`. Only
  an unstable `"rks_to_uks_triplet"` shows that breaking the spin symmetry
  lowers the energy.

Here `source` and `target` are two nearby closed-shell molecular systems.
The projection takes place on the CPU in float64. It can cost more than
the iterations it saves on small systems, so it is opt-in.

```python
from mlx_atomistic import qc

a = qc.load_basis(source, "sto-3g")
b = qc.load_basis(target, "sto-3g")
previous = qc.run_rhf(qc.build_ri_integrals(source, a))
integrals = qc.build_ri_integrals(target, b)
guess = qc.project_scf_guess(
    previous, source_system=source, source_basis=a,
    target_system=target, target_basis=b, target_integrals=integrals,
)
current = qc.run_rhf(integrals, initial_guess=guess)
report = qc.summarize_scf(current)
if report.converged:
    retained = guess.occupied_overlap(current)
```

Pass `initial_guess=guess` to `run_rhf`, `run_uhf`, `run_rohf`, `run_rks`
or `run_uks`. This checks target identity and keeps the occupied orbitals
for the first exchange build. Match the overlap cutoff and set the
open-shell spin explicitly. A projected UKS guess keeps automatic
charge-transfer restarts enabled. A raw `initial_density` selects a
state explicitly and suppresses those restarts.
The projection rejects known unstable ROHF sources, rank loss
and requires at least 90% retained squared norm by default for every
occupied direction. Check the state after the new solve, particularly
near a crossing. `min_projected_weight` measures the transfer into the
new basis. `occupied_overlap(current)` separately checks the occupied
spaces after convergence. A low value can reveal a state change even
when the projection was nearly exact.

The six gradient drivers, such as `run_rhf_gradient` and `run_uks_gradient`,
take the same `initial_guess` for the SCF that they run. They refuse it together
with a supplied SCF result. Pass `keep_scf_result=True` to get the SCF state as
`scf_result` of the gradient, for example to project it onto the next geometry.

#### Starting from the previous geometry

`QCForceTerm` and `KSForceTerm` can do this on their own. The option is off by
default, and every SCF then uses the default start.

```python
term = qc.QCForceTerm(
    ["N", "H", "H"], "def2-svp", method="uhf", spin=1, reuse_previous_scf=True,
    uhf_config=qc.UHFConfig(
        energy_tol=1e-12, density_tol=1e-10, grad_tol=1e-10, max_iterations=200,
        stability="follow",
    ),
)
```

- **History.** The energy and forces depend on earlier geometries within the SCF
  limits. In NVE this can add energy drift. A restarted run does not repeat the
  same numbers, because its first SCF uses the default start. Keep the tight
  limits that the term uses without a config.
- **Electronic state.** The calculation follows the state of the previous
  geometry. A fresh start can find another one. This keeps MD on one energy
  surface, but it also keeps a wrong state. A UHF run that begins on a saddle
  point stays there and warns at every step. `stability="follow"` leaves it. The
  stability search and the charge-transfer test of UKS run as without the option.
- **Saving.** Only the first iterations are saved. With tight limits and a small
  basis the count can even rise by one or two. For a small molecule with
  Hartree–Fock, the projection can take longer than the iterations it saves.
- **Default start.** The term falls back to it if the projection is refused, for
  example after a large move, or if the SCF from the previous state diverges or
  does not converge. Such a run is discarded, and RKS and UKS then give no
  warning about it. Other errors are reported.
- **Failures.** The state is replaced only after energy and forces have
  succeeded. A repeated evaluation therefore starts from the same state again.
  Call `term.reset_history()` to start without it.
- **Changed settings.** Other elements, another charge, spin or orbital basis and
  other SCF settings drop the state. SCF settings are the restricted or
  unrestricted treatment, the functional, the grid level, the SCF config, its
  auxiliary basis, and the thresholds, precision and backends of the integrals.
  Options that act after the SCF keep it, such as `mp2_config`, `aux_basis_mp2`
  and the Z-vector limits in `grad_config`.
- **Point charges.** New point charges keep the state too, because they move at
  every step of a QM/MM run. After a large change of the field, call
  `term.reset_history()` for a fresh start.
- **Memory.** The term keeps the matrices of one SCF result, which are 4 to 9
  square matrices in the number of basis functions. It keeps no integrals and no
  grid. The matrices count as memory in use when the next SCF asks for its share
  of the [compute budget](#shared-compute-budget).
- **Separate runs.** Use one term for each image, replica or finite-difference
  series. Otherwise each SCF starts from the state of an unrelated geometry.
- **Mixed orbitals.** `mix_homo_lumo=True` changes only the default start. The
  term refuses it together with this option.

`dev-qualitative` on the CPU, `calibration_eligible=false`. Steps are 0.5 fs at
300 K.

| Calculation | Iterations per step, default start | With the option |
| --- | --- | --- |
| RHF, water, STO-3G | 12.4 | 13.0 |
| RHF, water, def2-SVP | 16.3 | 14.0 |
| UHF, NH₂, def2-SVP | 23.8 | 21.0 |
| PBE, water, def2-SVP | 14.0 | 11.0 |
| PBE, ethanol, def2-SVP | 19 | 14 |

For ethanol a PBE step took 1.43 s instead of 1.71 s, and a Hartree–Fock step
0.33 s instead of 0.31 s. Over 100 fs of NVE for water with STO-3G and the tight
limits, the total energies of both runs agreed within 2 × 10⁻⁹ kJ/mol. With
limits of 10⁻⁶ Eh and 10⁻⁴ the option changed the drift by 0.05 kJ/mol per
picosecond. In the same test for NH₂, the default start jumped to a saddle point
260 kJ/mol higher after 17 fs. With the option the run stayed on its surface.

#### Starting from neutral atoms

Without a nearby state, `minao_scf_guess` sums the densities of the neutral
atoms. Other programs call this guess MINAO. It uses the occupied ANO-RCC
functions of H through Kr with spherically averaged occupations and projects
them into your orbital basis. No previous calculation is needed.

```python
from mlx_atomistic import qc

basis = qc.load_basis(molecule, "def2-svp")
integrals = qc.build_ri_integrals(molecule, basis)
guess = qc.minao_scf_guess(molecule, basis, integrals=integrals)
state = qc.run_rhf(integrals, initial_guess=guess)
```

`run_rhf`, `run_rks`, `run_uhf` and `run_uks` accept the guess. Without it,
the restricted solvers start from the core Hamiltonian and the unrestricted
ones from a generalized Wolfsberg-Helmholz matrix. These remain the defaults.

- **No chosen state.** The solvers treat this guess like their own default
  start. UKS keeps its charge-transfer check and recovery. The two spins start
  from equal densities, so a broken-symmetry singlet still needs
  `mix_homo_lumo`, which cannot be combined with a guess.
- **Ions.** The guess holds the electrons of the neutral atoms. The first
  diagonalization sets the electron count of the molecule.
- **Another state.** A different start can converge to a different
  stationary state, which may be lower or higher. For small main-group
  radicals the default start of `run_uhf` can stop at a saddle point that
  this guess avoids. SH in def2-SVP is 0.157 Ha too high from the default
  start. Stretched N2, TiO and FeO also changed, and FeO once ended higher.
  `stability="follow"` leaves a saddle point from either start.
- **Cost.** The first exchange build uses the few atomic functions instead of
  the whole density matrix. Building the guess can still take longer than the
  iterations it saves in Hartree-Fock on molecules of up to about ten atoms.
  `dev-qualitative` For octane with def2-SVP, RHF took 13 instead of 21
  iterations and about a fifth less time, including the guess.
- **Limits.** Elements beyond Kr are refused. `run_rohf` needs a full set of
  orbitals and refuses this guess. A one-electron system gains nothing,
  because the default start already solves it.

### Reusing molecular grid values

During a molecular RKS or UKS solve, the basis functions on the quadrature
grid stay fixed while the density changes. By default, the solver retains
all atomic orbital (AO) batches if they fit in 64 MiB and streams the whole
grid otherwise. To keep just the first complete batches that fit, set
`ao_cache_budget_bytes` on `qc.RKSConfig` or `qc.UKSConfig`.

```python
from mlx_atomistic import qc

config = qc.RKSConfig(functional="pbe", ao_cache_budget_bytes=32 << 20)
state = qc.run_rks(integrals, basis, grid, config=config)
```

Zero streams every batch outside the device cache. An explicit budget preserves the grid order and
batch boundaries. LDA values cost 8 bytes per point per AO. GGA values
and their three derivatives cost 32. For example, with seven AOs and GGA
batches of 2,048, 2,048 and 224 points, 458,752 bytes retain the first
batch. Evaluating the next one brings the live AO arrays to 917,504 bytes.

This budget limits only the AO values kept between passes. Before allocating
them, the solver reserves the retained arrays and the largest remaining
batch together with an estimate of the XC integration and SCF workspace.
A refusal stops the solve. Each SCF stage prepares its own cache.

For repeated Metal contractions, set `grid_backend="mlx_fp32"` and
`ao_device_cache_budget_bytes` on the same config. The device budget
defaults to zero. Metal keeps whole leading batches in float32 and the
host budget applies to the remaining points. A batch occupies one cache.
For example, 229,376 bytes retain one 2,048-point GGA batch with seven
AOs on Metal. UKS shares that batch between spins. Set
`ao_cache_budget_bytes=0` to stream the rest without retaining FP64 batches.
If the grid backend resolves to CPU, the host policy covers the entire grid.

The admission estimate includes the retained panels, a bounded staging
batch and contraction work. Density changes still require the same matrix
products on every pass. Pointwise XC and matrix accumulation remain on the
host in float64. Device panels expire when their SCF stage ends.

The standalone `qc.prepare_grid_ao_cache` keeps its all-or-stream policy.
Treat the basis, grid, weights and cached arrays as immutable. Build a fresh
cache after changing any of them. A supplied tuple of precomputed batches
is trusted as the complete sequence. Relabeling retained batches with
`dataclasses.replace` raises `ValueError`.

### Diffuse orbital functions

Anions, polarizabilities and weakly bound molecules depend on the outer
part of the electron density. For these, load `"def2-tzvpd"`. It adds the
[diffuse functions of Rappoport and Furche](https://doi.org/10.1063/1.3484283)
to `def2-tzvp` for every element from H to Kr except Ca, which has none in
the [source data](../src/mlx_atomistic/qc/data/BASIS_NOTICES.txt). Nothing
selects this basis unless you name it.

```python
fluoride = qc.MolecularSystem.from_positions(["F"], [[0.0, 0.0, 0.0]], charge=-1)
integrals = qc.build_ri_integrals(fluoride, "def2-tzvpd", aux_basis="def2-tzvp-jkfit")
print(qc.run_rhf(integrals).total_energy)
```

That energy is 3.6 mHa above the
[Hartree–Fock limit](https://arxiv.org/abs/1810.11651) of the ion. With
`def2-tzvp` the difference is 16.3 mHa. A
[test](../tests/test_qc_diffuse_basis.py) keeps both comparisons.

Always pass `aux_basis`. The package sets no default for `def2-tzvpd` and
stops if you leave it out, because no bundled set was designed to fit these
functions in the Hartree–Fock step. The correlation step of MP2 has a
[matching set](https://doi.org/10.1039/C4CP04286G). Name one set for each step.

```python
result = qc.run_ri_mp2(
    fluoride, "def2-tzvpd",
    aux_basis="def2-tzvp-jkfit",    # Hartree–Fock step
    aux_basis_mp2="def2-tzvpd-ri",  # correlation step
)
```

Without `aux_basis_mp2`, MP2 fits both steps with `aux_basis`. A separate test
on the hydride ion keeps the same JKFIT-fitted Hartree–Fock orbitals and changes
only the correlation step. The matching set then comes within 0.005 mHa of the
unfitted correlation energy, and `def2-tzvp-ri` misses it by 1.8 mHa. Check the
fitting error of your own energy differences, because one ion does not bound it.

Diffuse functions on neighboring atoms overlap strongly. For one water dimer
the condition number of the overlap matrix rises from about 930 to 16,600.
That is harmless in float64, but it grows with the size of the molecule.

### Molecules at a fixed torsion angle

[`qc.rotate_to_dihedral`](../src/mlx_atomistic/qc/torsion.py) turns one
side of a molecule as a rigid body. To compare relaxed conformers, use
[`qc.relax_at_dihedral`](../src/mlx_atomistic/qc/fixed_torsion.py). It
starts from that rotation, holds the signed angle exactly and lets all
other coordinates relax. Any function that returns an energy in hartree
and its gradient in hartree/bohr can drive it.

```python
def rhf(molecule):
    result = qc.run_rhf_gradient(molecule, "def2-svp")
    return result.total_energy, result.gradient

relaxed = qc.relax_at_dihedral(
    peroxide, atoms=(0, 1, 2, 3), moving_atoms=[3],
    angle_rad=1.6, energy_gradient=rhf,
)
if relaxed.converged:
    print(relaxed.energy - relaxed.start_energy, relaxed.energy_slope)
```

Use the geometry only if `converged` is true. It requires both the angle
and the remaining gradient at the returned geometry to pass. `status`
gives the reason otherwise, and `steps == 0` means that nothing was
relaxed. `energy_slope` is the derivative of the relaxed energy in
hartree/radian. The search finds a stationary point near the start. It
does not compare other conformers or check second derivatives.

### Interaction, relaxation and binding of two fragments

Two molecules in a finite basis borrow functions from each other, which can
make the complex appear too stable. The counterpoise functions correct this.
They answer different questions.

| Question | Use | What it leaves out |
| --- | --- | --- |
| How strongly do the fragments interact at this geometry? | [`qc.compute_counterpoise_interaction`](../src/mlx_atomistic/qc/counterpoise.py) | The energy that it cost to deform each fragment. |
| Where do two flexible fragments relax? | `qc.compute_counterpoise_total_gradient` | The comparison with separate fragments. |
| How strongly is the complex bound? | The relaxed total minus the energies of both fragments, each relaxed alone | Zero-point and thermal motion. |

Use the total to move atoms. The gradient of the interaction lacks the forces
inside each fragment and can point the wrong way along a bond. For the
subtraction in the last row, keep the functional, basis, auxiliary basis, grid
level and dispersion the same in all calculations.

The example uses hartree and bohr.

```python
from mlx_atomistic import qc

hydrogen = qc.MolecularSystem.from_positions(["H", "H"], [[0, 0, 0], [1.5, 0, 0]])
helium = qc.MolecularSystem.from_positions(["He"], [[0.7, 0, 5.0]])
pair = qc.compute_counterpoise_total_gradient(
    hydrogen, helium, "sto-3g", functional="b3lyp", dispersion="d3bj",
)
energy, gradient = pair.total_energy, pair.gradient
on_hydrogen, on_helium = pair.forces[:2], pair.forces[2:]
```

The rows hold the atoms of the first fragment and then those of the second.
`forces` is `-gradient`. `minimize_energy` expects the energy with the forces,
and `qc.relax_at_dihedral` expects it with the gradient. A force term that
returns these values needs its positions in bohr.

With `dispersion="d3bj"` the total already contains the dispersion energy of
the whole complex once. Do not add a `D3ForceTerm` or the dispersion part of
the interaction. The energies of the separate fragments then need their own
dispersion as well.

**Precision.** `minimize_energy` keeps float64 positions only if you pass an
`mx.float64` array without a cell, neighbor manager or virtual sites. It then
runs on the CPU. A NumPy float64 array becomes float32.

`QCForceTerm`, `KSForceTerm`, `CISForceTerm`, `TDAForceTerm` and `D3ForceTerm`
read positions in float64, but the active device decides the type of the
returned energy and forces. It is float32 on the GPU and float64 on the CPU.
`minimize_energy` selects the CPU itself in the case above. For direct finite
differences, enter a CPU stream before creating double-precision inputs.

```python
import mlx.core as mx

term = qc.D3ForceTerm(["H", "H", "He"], functional="b3lyp", unit="bohr", energy_unit="hartree")
with mx.stream(mx.cpu):
    positions = mx.array([[0, 0, 0], [1.5, 0, 0], [0.7, 0, 5.0]], dtype=mx.float64)
    energy, forces = term.energy_forces(positions)
```

`unit` and `energy_unit` only convert numbers. They default to angstrom and
kJ/mol and change no precision. The `force_tolerance` of `minimize_energy` is in
the units of the force term. Float64 positions do not tighten the electronic
calculation. Its convergence limits and the precision of its integrals have
their own settings.

## Shared compute budget

Local compute jobs for the same OS user share one admission ledger across
worktrees. Each Python process keeps its own interpreter, code and scientific
state. The ledger stores process IDs, kernel start times and reservations
in 32 KiB of shared memory. On macOS a separate page holds the last swap-out
count and two timestamps under the same lock. No background service is needed.

From a checkout with the current launcher, inspect the budget with
`uv run --no-project scripts/worktree.py memory`. All sizes are bytes.

| Field | Meaning |
| --- | --- |
| `physical_bytes` | Detected RAM on macOS or effective capacity on Linux. |
| `page_size_bytes` | Host page size used for macOS page counts. |
| `project_limit_bytes` | 65% of physical memory, subject to visible Linux cgroup limits. |
| `available_bytes` | The conservative free-page reading on macOS, or effective `MemAvailable` on Linux. |
| `reserve_bytes` | Safety margin within the current estimate of available memory. |
| `observed_bytes` | Process footprints on macOS or resident sizes on Linux. |
| `committed_bytes` | Sum of the larger of observed use and reserved peak for each process. |
| `outstanding_bytes` | Committed memory that has not yet appeared in process measurements. |
| `growth_bytes` | Headroom for new reservations, limited by both project capacity and current availability. |
| `elevated_pressure` | Whether macOS reports memory pressure above normal. |
| `recent_swapout` | Whether the controller recently observed macOS writing pages to swap. |
| `swapout_pages` | Cumulative macOS swap-out page count since boot. |
| `host_breakdown_bytes` | macOS physical page categories and the signed remainder outside those categories. |
| `host_overlapping_bytes` | macOS speculative, purgeable and inactive pages, plus reusable and cleaned queues where available. These overlap the breakdown. |
| `grant_bytes` | Reservation for the inspecting process, zero if unregistered. |
| `process_footprint_bytes` | Physical footprint of this registered macOS process. |
| `mlx_active_bytes`, `mlx_cache_bytes` | Live buffers and idle allocator storage visible to this process on macOS. |
| `process_known_bytes` | Larger of the available local footprint and MLX active plus cache readings. |
| `deferred_bytes` | Output capacity this macOS interpreter still protects for later use. |

The launcher reads physical capacity from `hw.memsize` on macOS. It does
not load MLX or inspect another process's allocator. Unavailable process
or MLX readings are `null`. Local diagnostics supplement the ledger.
Do not add them to `committed_bytes` or subtract them from `growth_bytes`.

On a 128 GiB Mac the project can commit at most 83.2 GiB. Other applications
can use the remaining 35% of RAM. The controller also checks how much new
growth the host can accommodate. The usual buffer is a quarter of free
pages with a floor of 2 GiB or 1/16 of physical memory, whichever is smaller.
File cache, inactive and purgeable page counts can overlap. They are never
added to the free count.

When that floor would block small jobs on a Mac with a warm file cache,
the controller can use a limited portion of free pages. This allowance
is the smallest of 256 MiB, half the free pages and 1/16 of the larger of
purgeable and non-speculative file-backed memory. It is shared across jobs
and subject to the same project cap and pressure checks. Even then, the
buffer cannot fall below the smaller of 512 MiB and 1/16 of physical RAM.
This rule adjusts the reserve within measured free pages. It gives no
spending credit for file contents, which may be busy or dirty.

Read `host_breakdown_bytes` separately from process footprints. The Mach
snapshot counts speculative pages with free pages and excludes them from
the file-backed row. Anonymous pages include reusable allocations. Wired
pages and the physical compressor store are separate. Where available,
the boot reservation comes from the kernel boot counter. A nonzero
`unclassified` value is reported as measured and never increases the budget.
Mach can reuse a cached snapshot during rapid requests. Where supported,
the controller also reads the free and speculative page counters through
`sysctl`. It uses the smaller of the two readings for `available_bytes`
and keeps the original Mach values together in the breakdown.

For example, with 40 GiB free, the buffer is 10 GiB. If the project has
already promised 4 GiB beyond its current footprint, at most 26 GiB of
new growth remains, subject to the project cap. Existing physical use
already reduced the free count, so only outstanding promises are subtracted.

Elevated macOS memory pressure stops new grants. An increase in the host
swap-out counter pauses growth for five seconds after the latest observed
increase. A nonzero counter at startup is history. A gap longer than 30
seconds starts a new baseline only when no registered owner remains.
This signal covers the whole host and cannot identify which process
initiated a write. A long `Simulation.run` rechecks at the first evaluation
boundary after each second before starting another block. A macOS refresh
that needs no growth can reuse an existing grant during a swap-out pause.
Elevated pressure or exceeding the project cap still stops the run at the
last committed step.

Linux uses `MemAvailable` and visible cgroup v2 headroom. It keeps the
smaller of 40 GiB and 31.25% of capacity as a reserve. Linux participants
should share the same PID, IPC and memory accounting domain.

### Launch and ownership

Use `uv run --no-project scripts/worktree.py run python ...` for compute
commands, including development benchmarks. Supply `run --memory-mib N`
before the tool name when the launcher cannot infer the work. The number
is a forecast for the process started by the launcher. It is neither a
preallocation nor a ceiling. A small job starts with a minimum reservation
of 128 MiB or 1/64 of capacity, whichever is smaller. For an external
reference use `python3 scripts/run_ref.py --memory-mib N ...`.

For an opaque command under the macOS process monitor, pass
`scripts/run_bounded_process.py --planned-bytes N --max-bytes M -- ...`.
The forecast reserves capacity before the command starts. Monitoring
still uses the separate process-tree ceiling `M`. If the forecast is
omitted, this wrapper conservatively reserves the stated ceiling.

The reservation survives `exec`. Workers such as pytest processes register
separately. An idle worker keeps its grant after the client disconnects.
Smaller nested requests cannot shrink a living process's high-water mark.
The next inspection or grant decision removes an ordinary reservation
only after confirming the owner's exit. If the operating system denies
that query, for example because another account now uses the same process ID,
the record stays. Inspection and new reservations then fail with a permission
error until that process ends.
A killed writer releases its kernel lock. An unreadable or incompatible
ledger blocks new reservations.

For [older checkouts](../README.md#quick-start), use the absolute path to
the primary launcher's `scripts/worktree.py` from the old checkout and
specify `--memory-mib`. An old copy of the launcher or unmodified Python
code run directly cannot enforce the new protocol. Launch independent
children through the same entry point.

### Temporary scratch in an interactive process

Use `temporary_compute_stage` for a synchronous calculation with a known
end. Reserve the maximum simultaneous growth, including new outputs,
intermediates and any overlapping workspaces. For example, a process
that already holds a small molecule's inputs can budget its next solve
and retain only evaluated energies.

```python
from mlx_atomistic import temporary_compute_stage
from mlx_atomistic.qc import run_ri_adc2

with temporary_compute_stage(additional_bytes=scratch_and_outputs_bytes):
    result = run_ri_adc2(rhf, integrals, n_roots=2, backend="cpu")
    if not result.converged:
        raise RuntimeError("ADC(2) did not converge")
    energies_ev = result.excitation_energies_ev.copy()
    del result
```

Use one thread and one task. Finish independent work before entry. Do
not suspend the stage or run another calculation concurrently. Evaluate
lazy results, close objects that could allocate later under a previous
grant, and synchronize custom streams before leaving. The context drains
the default CPU and available Metal streams. It cannot discover outstanding
work on other streams. Use ordinary process reservations when those
conditions cannot be met.

Nested stages keep the highest grant until the outermost exit, including
on exceptions. Exit in reverse order in the original context. The process
retains its entry grant, including the launcher forecast. The controller
accounts for the larger of the process footprint and MLX active plus
cached bytes. It invalidates previous scratch coverage before returning
unused capacity. A synchronization or ownership failure prevents release.
If MLX exceeds both the reservation and measured process usage, the
controller records that larger commitment and raises `MemoryError`.
An existing unscoped grant cannot be reduced by opening a new stage.

### Retaining output capacity between stages

Declare `retained_bytes` on the outermost stage for new capacity that can
materialize after exit. Include this amount in `additional_bytes`. For example, a
workflow can keep a bounded result buffer while returning larger scratch.

```python
import numpy as np
from mlx_atomistic import temporary_compute_stage

capacity = 8192
output_bytes = capacity * np.dtype(np.float64).itemsize
with temporary_compute_stage(
    additional_bytes=output_bytes + scratch_bytes,
    retained_bytes=output_bytes,
):
    energies = np.empty(capacity, dtype=np.float64)
    count = evaluate_into(energies)
```

The controller uses the larger of process footprint and MLX active plus
cached bytes as observed usage. It adds previously deferred capacity to
that observation and takes the larger of the sum and the existing grant
as the baseline. The peak request is this baseline plus `additional_bytes`.
After a clean exit the grant covers both the baseline and observed exit
usage plus any still-deferred prior pages, with the new `retained_bytes`
added once. If the exact remaining capacity is unknown, use the whole
output size and allow for any pages also resident at exit. A shortfall
is recorded before raising `MemoryError`.
An exception escaping the outer block keeps the full grant because a
partial output or traceback may still own storage. Return an explicit
status for an expected failure and handle it after a clean exit. Avoid
retry loops that keep adding a new peak to a failed reservation.

Count outputs from nested calls in the outer declaration. Declare each
increment once. The same interpreter carries it across later stages,
even if they omit `retained_bytes`. Cache growth cannot confirm that
output pages were written. If a later stage fills a previously reserved
buffer, specify only the portion known to be backed on successful return.

```python
with temporary_compute_stage(
    additional_bytes=scratch_bytes,
    retained_bytes=0,
    materialized_bytes=output_bytes,
):
    fill_entire_buffer(energies)
```

Leave `materialized_bytes` at zero if the fill is uncertain. Confirm
each prior byte only once. A failed entry, interrupted body, failed
drain or overrun confirms no pages. The existing grant remains a floor
until process exit. The deferred count belongs to this interpreter, so
finish the handoff before replacing it. No data is written on release.
Both modes obtain the starting grant and reserve the peak in one ledger
transaction. A shared scratch check can reuse its local coverage only
within the same active scope, process, thread, task and generation.

### What admission guarantees

Requests are serialized before the covered allocations. The controller
compares the process footprint with MLX active plus cached memory when
available, taking the larger value to avoid counting the same pages twice.
Keep a live owner for state, requested results and expensive inputs that
the next stage will reuse. Reuse covered sequential scratch within its
scope. The controller never evicts solver data, changes a cache limit
or spills results to a file.

On macOS a refused request can trigger one clear of the requesting
process's idle MLX pool. There must be a byte deficit the pool could
cover after allowing for the existing grant, deferred outputs and the
reserve. With a fixed grant, releasing resident pages simply increases
the outstanding promise by the same amount. Pressure and recent swap-out
block the trim.

If the pool shrinks before the operating system reflects the release,
the caller can wait up to one second for fresh measurements outside the
shared lock. There is no delay on an ordinary admission or immediate
recovery. The controller never adds the cleared size to free memory.
One fresh transaction checks all current owners before granting space.
Another job may have used that space in the meantime.

Without a neighbor list or explicit pairs, `NonbondedPotential` can list
every atom pair. This happens with PME or Ewald electrostatics, switching,
NBFIX, soft core, explicit `mlx_pairs` or exceptions outside the topology
exclusions. The forecast includes the pair list, forward force workspace
and dense PME image groups. An estimate above `memory_budget_bytes`
(32 GiB by default) raises `MemoryError` before list creation. Use a
`NeighborListManager` for larger systems. The dense Ewald reference sum
and differentiation through a retained graph require separate memory.

[`GBSAForcePotential`](./gbsa.md) uses every pair for implicit solvent,
even when other terms use a neighbor list. It retains three parameter
vectors and admits per-atom accumulators and a bounded pair tile before
evaluation. The default tile spans at most 256 atoms on each side.
At fixed tile size, energy and force workspace grows linearly with atom
count. The work remains quadratic. Evaluation stays eager to check finite
positions and release each tile. Both scalar energies support first
derivatives with respect to positions and the periodic cell.

For a `Simulation` without a neighbor list, the initial forecast includes
dense or tiled nonbonded scratch as well as any explicit all-pairs terms.
This also covers the standalone `CHARMMNBFIXPairOverridePotential`. If
the forecast is refused before the first step, the session remains usable.
The batched replica runner counts shared pair data once and reserves the
position-dependent workspace for every replica.

For Metal `mlx_dense_pairs`, the working set includes a bounded panel of
periodic images, the full boolean mask, row counts and the worst-case
accepted pairs. A running manager can overlap two lists during replacement.
Only that manager can reuse its reservation during the run. Separate
`build_neighbor_list` calls reserve their own outputs, even inside a
reporter or pressure diagnostic.

For `mlx_interaction32`, `Simulation.run`, the direct NVE, NVT and NPT
functions and `prep.run_mlx` estimate packed neighbor schedules before
advancing. A cell proposal or neighbor rebuild can hold two generations
at once. The forecast counts shared atom order and special work once per
generation, and credits the live schedule already in the allocator sample.
The initial estimate uses box density, the search radius and topology row
counts. It assumes nearby exclusions and 1–4 pairs usually share blocks.
A live manager uses retained capacities and the next growth increment.
Nonlocal exclusions, clustering or rapid compression can exceed this estimate. It covers
the packed arrays only. Sorting, build temporaries and force scratch have
separate costs. The estimate does not construct a neighbor list.

This is cooperative admission of estimated peaks. It cannot enforce a
kernel memory ceiling, prevent swap or isolate other software. Account
for concurrent work in the same interpreter, external kernels, custom
callbacks and short-lived buffers outside the model when setting a
forecast. A job can also stop if system pressure rises between stages.

## Scope of the native tools

- Supply classical parameters for novel ligands through templates, custom
  XML, converted force fields or a supported adapter. General parameter
  fitting and empirical pKa prediction are outside the core. Use explicit
  protonation overrides for scientific hypotheses.
- Reconstruct missing side-chain atoms from templates. Use an external
  structure model for missing loops and an existing topology for a
  prebuilt membrane. The builder does not pack asymmetric bilayers.
- Use the core trajectory analysis functions and `trajectory_adapters.py`
  for interchange. Full graphical visualization stays outside the runtime.

## Platform Boundary

`mlx_atomistic.runtime.get_platform_boundary_report()` describes the local
mini-platform boundary without importing reference engines. The report names the
product runtime, active MLX runtime information, reference-engine policy, and
local concept groups for runtime/backend, system/artifact, protocol, readiness,
validation, DFT/QM scope, and ML runtime scope.

## ML Runtime and Weight-Loading Boundary

ML interatomic potentials and conformational sampling run directly in MLX with
no PyTorch or JAX in `project.dependencies`, the core runtime, or the test
suite.

- `mlx_atomistic.mlip_weights` loads checksummed `model.safetensors` and
  `config.json` packages at runtime without importing `torch`, `pickle`, or
  `zipfile`. Its offline converter reads the pinned `Acellera/AceFF-2.0` and
  `Acellera/AceFF-2-RESP-1` checkpoints through size checks, SHA-256
  verification, hardened ZIP checks, and an opcode-restricted unpickler.
- `mlx_atomistic.pet_weights` does the same for the pinned `lab-cosmo/upet`
  checkpoints of [PET-MAD XS, S and M](./pet-mad.md). It shares the ZIP and pickle
  checks with the AceFF converter. Each checkpoint has one registry entry, and no option
  skips a check. The upstream PyTorch code is never imported or run, also not in tests.
- `mlx_atomistic.dpa4_weights` uses the same reader for the pinned
  [DPA-4.5-Plus](./dpa45.md) checkpoint. Its weights are licensed under CC BY-NC 4.0. The
  tests compare with frozen values of the official code, which this project does not run.
- `mlx_atomistic.mace` stores its own [MACE models](./mace.md) as checksummed
  safetensors and JSON with a convention version. It also reads
  [original files](./mace.md#original-mace-files) of the MACE authors as data, without PyTorch
  and without a conversion.
- `mlx_atomistic._bioemu2_weights` reads pinned `microsoft/bioemu2`
  `config.yaml` and `checkpoint.ckpt` archives directly into MLX arrays using
  the same Torch-free, restricted-unpickling model and writes no converted
  weight files to disk.
- No model weights are bundled in the package. Local checkpoints and generated
  safetensors stay under gitignored `results/models/`.
- Upstream MIT and BSD attributions for the BioEmu-2 MLX adaptation live in
  [`src/mlx_atomistic/BIOEMU2_NOTICES.txt`](../src/mlx_atomistic/BIOEMU2_NOTICES.txt).

## Reference Engines

- OpenMM is a reference and preview engine. Provision it once in a persistent
  external reference environment outside the repository (for example prebuilt
  native `osx-arm64` builds exposing `Reference`, `CPU`, `Metal`, and `OpenCL`
  platforms) and invoke it through `scripts/run_ref.py` via
  `MLX_ATOMISTIC_REF_PYTHON` or gitignored `.env`. We do not build OpenMM
  locally or install it into the project `.venv`.
- PySCF is an optional CPU quantum-chemistry reference engine provisioned in the
  same persistent external environment when needed, using prebuilt native
  binaries without local compilation.
- LAMMPS is a reference engine for GPU/OpenCL semantics and neighbor-list
  behavior. It is not installed or compiled by `uv sync` or `pyproject.toml`.
- GROMACS is a reference for biomolecular MD staging, PME/nonbonded performance
  shape, preprocessing boundaries, and trajectory-analysis conventions.
- CP2K and Quantum ESPRESSO are references for DFT/QM suite boundaries and force
  environment discipline, not product runtime engines for this package.
- External reference engines stay completely outside `project.dependencies` and
  `dependency-groups` in `pyproject.toml`.

## Vendor Checkouts

`vendors/` contains local reference source trees only. These trees are not
Python package inputs, are not imported by `mlx_atomistic`, and are not built by
`uv sync`. Use them for architecture study, algorithm references, and validation
planning. Validation contracts and `--run-data` tests do not read from
`vendors/` and stay unaffected when those source trees are upgraded or removed.

## Pinned Reference Inputs

Benchmark fixtures, pseudopotentials, and validation inputs live outside
`vendors/` under gitignored `results/reference-inputs/<project>/<tag>/<file>`.
Packaged metadata in
`src/mlx_atomistic/benchmarks/data/reference_inputs_manifest.json` pins each
asset's byte size, SHA-256 digest, and upstream commit.
`mlx_atomistic.benchmarks._reference_inputs` resolves those files read-only
without network calls and supports overriding the store root through
`MLX_ATOMISTIC_REFERENCE_INPUTS_DIR`. It never falls back to `vendors/`.
Historical v1 and v2 DHFR NPT stage reports created before contract decoupling
keep their original contract fingerprints and remain verifiable with
`--contract <historical-contract.json>`.

Materialize or verify the pinned files with the stdlib CLI:

```bash
uv run --no-project python scripts/materialize_reference_inputs.py --from-vendors
uv run --no-project python scripts/materialize_reference_inputs.py --fetch
uv run --no-project python scripts/materialize_reference_inputs.py --verify-only
```

## Notebook And Artifact Labels

Notebook data and generated reports should make the engine explicit:

- `mlx_atomistic`: product runtime output.
- `openmm-reference`: OpenMM preview or validation output.
- `lammps-reference`: LAMMPS reference or validation output.
- `gromacs-reference`: GROMACS reference or validation output.
- `cp2k-reference` / `qe-reference`: electronic-structure reference outputs.

Generated trajectories and heavyweight science artifacts should stay local and
ignored unless a later spec explicitly approves committing a small fixture.

## Platform Evidence

Runtime proof paths now carry compact platform metadata:

- prepared MLX trajectories and checkpoints record `platform_boundary` and
  `platform_readiness`;
- OpenMM parity reports record `platform_evidence` and label OpenMM as
  reference-only validation;
- charged-PME reports build the OpenMM workload independently from AMBER
  inputs, require a strict manifest match before energy/force metrics, and keep
  the reusable MLX PME plan on the product side;
- the GPCRmd 729 closure records source hashes, independent OpenMM parity,
  bounded MLX fixed-cell NVT and restart evidence, and a fresh blocker matrix
  without turning OpenMM or `vendors/` into runtime dependencies;
- MD performance payloads record `platform_evidence` for finite-output proof
  cases;
- DFT/QM scope is reported by `get_dft_qm_scope_report()` and
  `dft_qm_scope_readiness_report()`.

The generic short-range neighbor axis, the charged JAC fixed-cell PME axis, and
the selected neutral GPCRmd membrane fixture now have distinct at-scale MLX
evidence. The charged JAC result is documented in
[`scalable-charged-pme-runtime-m5max.md`](./benchmarks/scalable-charged-pme-runtime-m5max.md),
and the source-backed GPCRmd parity, bounded NVT, output, and restart result is
documented in
[`gpcrmd-729-pme-runtime-m5max.md`](./benchmarks/gpcrmd-729-pme-runtime-m5max.md).
Both keep OpenMM outside the product runtime. Neither establishes production
NPT, cell-changing dynamics, analytic PME virial, triclinic PME,
production-length stability, or broad production-MD certification.
