# DFT Periodic Collinear Spin

Periodic PBE/GTH calculations use separate spin-up and spin-down densities
in a shared self-consistent field (SCF) solver. The calculation can constrain
the total magnetic moment or use a common Fermi level.

The solver provides collinear forces and fixed-density spin-resolved band
energies through `run_periodic_spin_band_energies` for converged
`fixed_magnetization` fixed-occupation `ProductionSpinPBEExchangeCorrelation`
calculations with standard `Hpsi` precision on CPU or Metal. For GTH and scalar norm-conserving UPF systems (with or without `PP_NLCC`
nonlinear core correction) on CPU or Metal, `periodic_analytic_stress` and
`periodic_finite_difference_stress` also support the `frozen_variational`
response on converged `fixed_magnetization` fixed-occupation
`ProductionSpinPBEExchangeCorrelation` states with standard `Hpsi` precision
and unreduced k-point meshes, while reconverged spin stress, mixed GTH and UPF
inputs, smearing, unconstrained spin, durable checkpoints, cell optimization,
phonons and session adapters stay closed. Scalar
norm-conserving UPF inputs with `PP_NLCC` nonlinear core correction are also
supported on CPU or Metal for `fixed_magnetization` fixed-occupation SCF
(including same-process pause continuation via `pause_after_iteration` and
`continue_from`), fixed-density spin band energies, analytic fixed-cell
forces, and analytic or frozen finite-difference stress, keeping unconstrained
spin, smearing, durable checkpoints, optimization, phonons and session
adapters closed. `run_periodic_spin_band_energies`
retains band energies and direct residuals only without keeping eigenspaces or
inferring a Fermi level or band gap, and rejects `PeriodicFrozenDensity`,
smearing, unconstrained spin, point-group-reduced meshes and compensated `Hpsi`
precision. Non-collinear magnetism, spin-orbit coupling, constrained local
moments and DFT+U are outside the scope of this calculation.

## Public Contract

`PeriodicSCFConfig` retains `unpolarized` as its default. Collinear runs select
one of two electron-allocation modes:

- `fixed_magnetization`: the caller supplies total magnetization
  `M = N_up - N_down`; `N_up = (N + M) / 2` and
  `N_down = (N - M) / 2` remain fixed throughout SCF.
- `unconstrained`: both channels share one Fermi level and electrons may move
  between them. This mode requires finite-temperature occupations so level
  crossings remain well defined.

Unconstrained runs may supply an `initial_magnetization` seed. The seed only
splits the initial channel densities; it does not constrain the converged
moment. Fixed-magnetization runs reject a separate seed because their channel
electron counts already define the initial and accepted moment.

The result reports total density, the two spin densities, magnetization
density, integrated magnetization, per-channel k-point states and electron
counts, and either one shared or two fixed-channel chemical potentials. Total
charge and the requested fixed magnetization are hard convergence gates.

## Exchange-Correlation Functional

The production functional is spin-PBE with the Perdew-Wang 1992 uniform-gas
baseline. Exchange uses exact spin scaling:

```text
E_x[n_up, n_down] = 1/2 E_x^PBE[2 n_up] + 1/2 E_x^PBE[2 n_down]
```

Correlation uses PW92 spin interpolation for the local baseline and the PBE
spin-scaling factor

```text
zeta = (n_up - n_down) / (n_up + n_down)
phi = ((1 + zeta)^(2/3) + (1 - zeta)^(2/3)) / 2
```

in the PBE gradient correction. The two local potentials are obtained from one
MLX automatic-differentiation graph. At `n_up = n_down`, total energy, total
density, and both channel potentials must reproduce the existing unpolarized
PBE path within locked float32 tolerances.

## Runtime Architecture

The physical channel dimension belongs above the existing k-point scheduler:

```text
shared cell / GTH / Hartree(total density)
                    |
          spin-PBE potentials [up, down]
                    |
       existing k-point + Davidson machinery
             /                     \
       up channel               down channel
             \                     /
         occupation and density reduction
```

Cell geometry, plane-wave bases, local GTH, nonlocal GTH, Ewald energy,
k-point symmetry, compact batching, and Davidson code remain shared. Each spin
channel receives `V_local + V_H[n_up+n_down] + V_xc,spin`; no spin-specific
copy of kinetic or pseudopotential code is allowed.

By default the charge and the magnetization have separate mixers. The charge
uses the selected `mixer` with `mixing_beta`, and the magnetization uses linear
mixing with `magnetization_mixing_beta`. This makes the unpolarized subspace
explicit and permits separate bounded damping of magnetic oscillations.

### One history for both spin densities

`PeriodicSCFConfig(mixer="spin_diis")` is an option for `fixed_magnetization`
runs without smearing. It keeps one Pulay history of the spin-up and spin-down
densities, so both channels use the same coefficients in every step:

```python
from mlx_atomistic.dft import PeriodicCollinearSpinConfig, PeriodicSCFConfig

config = PeriodicSCFConfig(
    mixer="spin_diis",
    mixing_beta=0.6,
    spin=PeriodicCollinearSpinConfig(magnetization=1.0, magnetization_mixing_beta=0.2),
)
```

Each step first changes the charge by `mixing_beta` times its difference and
the magnetization by `magnetization_mixing_beta` times its difference. The
resulting pair of densities and its change then enter the shared history, with
no further damping. Unequal factors can push one channel below zero or into a
channel without electrons. Such values are set to zero before the pair is
stored, and each channel is then scaled to its fixed electron count.

Consider this option when separate mixing converges slowly for a system with a
gap in both channels. It changes the path to a solution and none of the
convergence thresholds. When several magnetic solutions exist, another path
can reach another one, so compare energies and densities. The evidence covers
a few small molecules, which is not enough to recommend it as a default or to
choose the two factors for other systems.

A run can pause and continue in the same process with
`pause_after_iteration` and `continue_from`. The continuation keeps the shared
history and rejects another mixer or other factors. Durable checkpoints do not
support this option and are refused before the calculation starts. The history
holds twice as many densities as `mixer="diis"`, and the memory request
includes them.

The float32 spin-PBE graph applies a `1e-7 bohr^-3` per-channel numerical floor
before differentiation and evaluates `(1 + zeta)` and `(1 - zeta)` directly from
the channel fractions `2 n_up / n` and `2 n_down / n` without a polarization
clip. This keeps the functional derivative finite for an empty floored minority
channel while preserving the potential of positive, above-floor dilute minority
densities. Channel density construction, normalization, and reported electron
counts still preserve an exactly empty channel when its occupation target is
zero.

## Implementation Status

The shared controller, fixed and unconstrained occupation modes, charge and
magnetization mixing, explicit channel results, non-magnetic equivalence, and
atomic checkpoint/resume are implemented. Checkpoints persist total, spin-up,
spin-down, compact orbital, charge-mixer, and magnetization-mixer state under
the existing validated artifact envelope. The periodic calculation contract
identifies this channel-ratio spin-PBE formulation as `production-spin-pbe-v2`,
and collinear `PeriodicDFTForceTerm` MD session checkpoints bind the same
identifier. Older `production-spin-pbe-v1` periodic checkpoints, stale
continuation handles, and earlier collinear spin MD session checkpoints are
rejected at resume so historical mixed potentials are not reused silently.
Unpolarized periodic contracts and pseudopotential fingerprints are unchanged.

The bcc iron PBE/GTH-q16 workload passes the magnetic validation checks.
Its one-atom primitive cell uses exact index-2 unfolding of conventional-cell k-points, Fermi-Dirac width `0.01 Ha`, a 150 Ha selected
cutoff, and an unconstrained initial moment of `2.2` electrons.

The selected 4x4x4 calculation converged to `2.41795` Bohr magnetons per atom;
the 6x6x6 check gave `2.33319`, against the locked published PBE context value
of `2.33`. The 200 Ha cutoff check changed the moment by `0.00035` and free
energy by `0.000136 Ha/atom`; the k-point check changed them by `0.08476` and
`0.000812 Ha/atom`. The magnetic state is `0.023828 Ha/atom` below the matched
unpolarized state.

The selected point took `10.727 s` on an Apple M5 Max in battery low-power
mode. Runtime accounting reported `110.32 MB` peak temporary storage,
`15.66 MB` persistent compact coefficients, and `10.18 MB` persistent
projectors. These are logical runtime counters, not process resident memory.

Historical-frozen Fe GTH-PBE-q8 evidence remains an explicit transferability
failure: after cutoff and k-point convergence it retained about `2.98` Bohr
magnetons per atom, outside the locked `2.33 +/- 0.40` material gate. The
threshold was not weakened; the q8 evidence predates a telemetry-only runtime
fingerprint change and is not labeled current-verified.

## Acceptance Criteria

- spin-PBE energy and both potentials pass finite-difference derivatives;
- equal spin densities reproduce unpolarized PBE energy and potential;
- channel exchange is invariant under swapping up and down;
- fixed and unconstrained occupations conserve total electron count;
- fixed magnetization conserves `N_up - N_down` at every accepted iteration;
- zero-magnetization periodic SCF reproduces the existing unpolarized result;
- checkpoint/resume reproduces both spin densities and channel occupations;
- one source-bound magnetic crystal passes energy, moment, and numerical
  convergence gates without running a reference engine on the MLX path;
- complete wall time and peak memory are measured once after the protocol is
  locked.

## Evidence Boundary

Deterministic functional and engine tests establish numerical semantics, not
material accuracy. The material gate uses a fingerprinted GTH-PBE source,
cell, k-point mesh, cutoff, smearing width, and magnetic reference. The verified
numerical claim is limited to the Fe q16 workload. The current point-group
density-reconstruction oracle gives reduced and full free energies of
`-123.62366184` and `-123.62366589 Ha/atom`, a `4.0505e-6 Ha/atom` difference
below the locked `5e-5` gate. Their moments are `2.34075` and `2.33818` Bohr
magnetons per atom, a `0.002563` difference below the `0.02` gate. This closes
the point-group SCF method blocker. The older cutoff, k-point, and ordering
artifacts predate the v2 orbit contract. The transferability matrix requires
exact identities before treating the complete q16 row as current
transferability evidence. The q8 failure remains explicit.
