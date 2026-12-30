# Static response of a periodic insulator

Use `mlx_atomistic.dft.periodic_linear_response` to differentiate the
orbitals, electron density and forces of a spin-paired GTH/PBE crystal
at fixed cell. Specify a real, cell-periodic scalar potential, a direction
of ionic motion, or both. The perturbation has zero wavevector. The
ground-state calculation can use multiple electronic k points.

## One force-constant column

Start with the same system and converged result as in the
[periodic SCF calculation](dft-scf-core.md). Select the MLX CPU before
creating the system. This small two-site example checks the method with
a synthetic pseudopotential. It has no material interpretation.

```python
import numpy as np
from mlx_atomistic.core import use_cpu_device
from mlx_atomistic.dft import (
    GTHProjectorChannel, KPoint, KPointMesh, PeriodicDFTSystem,
    PeriodicDavidsonConfig, PeriodicSCFConfig, PseudopotentialData,
    PseudopotentialFormat, periodic_linear_response, run_periodic_scf,
)

use_cpu_device()
pseudo = PseudopotentialData(
    element="H", format=PseudopotentialFormat.GTH, valence_charge=1.0,
    gth_rloc=0.25, gth_coefficients=(-1.0,),
    gth_channels=(GTHProjectorChannel(0, 0.3, ((0.5,),)),),
)
system = PeriodicDFTSystem(
    (4.0, 4.0, 4.0), (9, 9, 9), ((0.0, 0.0, 0.0), (2.0, 2.0, 2.0)), pseudo,
)
mesh = KPointMesh((KPoint((0.0, 0.0, 0.0), coordinate_system="reduced"),))
scf = run_periodic_scf(
    system, cutoff_hartree=6.0, kpoint_mesh=mesh,
    config=PeriodicSCFConfig(
        max_iterations=60, density_tolerance=5e-6, energy_tolerance=1e-6,
        orbital_tolerance=1e-5, davidson=PeriodicDavidsonConfig(tolerance=5e-6),
    ),
)
direction = np.zeros_like(system.positions)
direction[0, 0] = 1.0
response = periodic_linear_response(system, scf, displacements=direction)
column = -response.force_derivative
print(column[0, 0], response.relative_residual, response.electron_count_derivative)
```

The displacement is a direction in bohr per unit perturbation amplitude.
No atom is actually moved. For this unit direction the negative force
derivative gives a force-constant column in Hartree/bohr². The first
entry is about 0.0201. Compare it with the derivative of independently
converged forces at opposite displacements and halve the step to check
the comparison. This operation leaves the SCF state and its caches intact.
The [finite-displacement phonon workflow](dft-finite-displacement-phonons.md)
still assembles and validates complete phonon calculations separately.

## A periodic scalar potential

```python
x = np.arange(system.grid.shape[0]) / system.grid.shape[0]
perturbation = np.broadcast_to(np.sin(2 * np.pi * x)[:, None, None], system.grid.shape)
screened = periodic_linear_response(system, scf, local_potential=perturbation)
bare = periodic_linear_response(system, scf, local_potential=perturbation, screened=False)
print(np.linalg.norm(screened.density_derivative - bare.density_derivative))
```

Potential values are Hartree per unit amplitude. The density derivative
is signed and integrates to zero within numerical precision. Adding a
constant to the perturbation has no effect. A constant scalar potential
cannot represent a uniform electric field in a periodic crystal.

## Equations and numerical checks

For every occupied orbital, project the Sternheimer equation onto the
complement of the entire occupied space. With Q denoting that projector,

```text
Q (H − εᵢ) Q δψᵢ = −Q (δVext + δVH + δVxc) ψᵢ
δn = 4 Σₖ wₖ Re Σᵢ ψᵢ* δψᵢ
```

The coupled solve uses preconditioned conjugate gradients with the real
part of the k-weighted inner product. The Hartree action uses the signed
density change. MLX differentiates the production PBE potential in that
direction. Setting `screened=False` holds these two fields fixed. Ionic
motion differentiates both sides of each nonlocal projector, the local
potential phases and the ion-ion Ewald forces. No acoustic correction is
applied. The compact orbital derivatives follow the explicit k-point
order and the active plane-wave ordering of each source basis.

The solver checks the occupied residuals against the returned density and
computes an extra band per k point to check the sampled indirect gap.
The check applies only on the supplied mesh. It cannot exclude a band
crossing between samples. The final relative residual is recomputed by
applying the full projected operator to the candidate solution. A failed
gap check, nonpositive search curvature or iteration limit gives no
accepted response.

## Limits

Use fixed occupations, production PBE, GTH potentials, standard Hamiltonian
precision and a full mesh without point-group reduction. Time-reversal
partners use their original weights. The CPU route uses complex64
Hamiltonian actions and float32 exchange-correlation derivatives with
double-precision projections and Krylov arithmetic. Tightening the linear
tolerance cannot remove ground-state, grid or arithmetic error. Check
the mesh, cutoff and SCF accuracy against the observable of interest.

The function excludes smearing, spin polarization, UPF, finite-q
perturbations, homogeneous electric fields and Metal execution. It
does not compute dielectric tensors or a phonon dispersion.
