# Explicit-water ML/MM plan

This plan covers the first hybrid run in the project. AceFF-2.0 supplies the
internal energy of one alanine dipeptide molecule. Classical molecular
mechanics (MM) supplies the water and every solute-water interaction. Both run
in one MLX calculation in a fixed periodic box.

**Status:** gates 1 to 7 pass. Gate 8 ran in full on 2026-12-22 and its verdict is
`passed = false`. Three of its four checks pass, including both drift limits. The
fourth compares the energy fluctuation at two time steps. It gave 1.05 against a
range of 3.0 to 4.5, because noise that does not depend on the time step hides the
effect it looks for. No gate 8 setting or limit was changed after a result.

The verdict stands. The project owner reviewed it on 2026-12-22 and opened the next
step, [AceFF-2-RESP-1](#aceff-2-resp-1), by an explicit waiver of the fluctuation
check. That step gives the solute charges that follow its geometry. It is done, and its
own gates R0 to R7 pass.

| Gates | Question | Backend | Verdict |
| --- | --- | --- | --- |
| [1 to 4](#results-for-gates-1-to-4) | Is each classical term counted once, and does it match OpenMM? | CPU | Pass |
| [5 and 6](#results-for-gates-5-to-7) | Are the hybrid forces correct, also across periodic faces? | CPU | Pass |
| [7](#results-for-gates-5-to-7) | Does Metal match the CPU? | Metal, three neighbor lists | Pass |
| [8](#results-for-gate-8) | Is the energy conserved over 20 ps? | Metal, `mlx_interaction32` | **Not passed.** 3 of 4 checks pass |

The recorded values of gates 1 to 8 are `project-derived`. The code was not committed
when they were measured. The base commit is `3c6b672` and the MLX version is 0.31.2.
Gates 1 to 7 print their values and save no report. Power mode and memory were
recorded for gate 8 only.

`current-verified` at `07b4c64` with MLX 0.33.0. Gates 1 to 7 still pass. Gate 8 was not
repeated.

Gates 1 to 7 show that the energy is counted once and that the forces are its
derivative. No gate tests whether AceFF-2.0 improves conformer populations or
solvation free energies.

## Energy definition

```text
E(x) = E_MM_stripped(x) + 96.48533212331002 * E_AceFF(y(x_solute))
```

`E_MM_stripped` is the complete classical system with the solute's internal
terms removed. `E_AceFF` is the vacuum energy of the solute in eV and `y` is
its unwrapped geometry in Å. The factor converts eV to kJ/mol.

This is **mechanical embedding with fixed classical solute charges**.

- Solute-water Lennard-Jones and Coulomb terms use the force field's fixed
  parameters. Water never changes the AceFF energy at a given solute geometry.
- AceFF-2.0 predicts 16 latent charge channels for its own internal Coulomb
  term. They are not fitted atomic charges. They never enter particle mesh
  Ewald (PME) or any solute-water term.
- PME keeps the interaction between the solute and its own periodic images,
  using the fixed classical charges. Exclusions remove only the nearest-image
  pair. AceFF describes one isolated molecule and contributes no image term.
  The full and stripped systems share this convention, so it cancels when they
  are compared. For this neutral solute the leading image term is
  dipole-dipole.

## Test system

`source` The input is `alanine-dipeptide-explicit.prmtop` and `.inpcrd` from
the OpenMM 8.5.1 test systems at commit `f7fa0c27`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `.prmtop` | 357,642 | `c45ad8bdcdfc62584add4093edde188f4ab986f831da6c11a83e017873592106` |
| `.inpcrd` | 82,903 | `b2c167dc2be9aaba742ce85b44570a885c1ba1cb1d8ecddd29dab8878bb9b5e6` |

`current-verified` at `3c6b672`. The existing AMBER importer reads both files
without blockers. The system has 2,269 atoms, made of 22 solute atoms and 749
three-site waters. The box is 32.853 × 32.862 × 31.855 Å. The solute charge
sums to zero within FP32 rounding.

| Setting | Value | Reason |
| --- | --- | --- |
| Real-space cutoff | 12 Å | Must exceed the solute's extent. See [the cutoff rule](#keep-every-excluded-pair-inside-the-cutoff). |
| Ewald alpha | 0.28 Å⁻¹ | Keeps the real-space tail near 2 × 10⁻⁶ at 12 Å. |
| PME mesh | 48 × 48 × 48, order 5 | Spacing below 0.69 Å. Converged in the check below. |
| Lennard-Jones | 12 Å cutoff, no switch | Same setting in both engines. |
| Dispersion correction | Same explicit flag in both engines | Constant at fixed volume, so it adds energy and no force. |

Set the PME order explicitly. `PMEConfig` defaults to order 2 and OpenMM uses
order 5.

`project-derived` from a scratch CPU evaluation at `3c6b672` with these
settings and the original coordinates. The full classical system has an energy
of −24,619.67 kJ/mol. Against an 80 × 80 × 80 mesh, forces on the 48 × 48 × 48
mesh differ by 0.0010 RMS and 0.0055 maximum in kJ/mol/nm.

## Remove the solute's classical energy

Build the stripped system as a NumPy transform from one `PreparedSystem` to
another. The original artifact stays unchanged for the classical comparison.

`current-verified` at `3c6b672`. These are the imported counts. No term mixes
solute and water atoms.

| Term | All rows | Solute rows | Action |
| --- | ---: | ---: | --- |
| Bonds | 2,268 | 21 | Remove |
| Angles | 36 | 36 | Remove |
| Proper dihedrals | 48 | 48 | Remove |
| Improper dihedrals | 4 | 4 | Remove |
| Ryckaert-Bellemans, Urey-Bradley and CMAP | 0 | 0 | Remove when present. This keeps CHARMM and GROMACS inputs correct. |
| Exception rows that are pure exclusions | 2,304 | 57 | Keep as zero rows |
| Exception rows for scaled 1-4 pairs | 41 | 41 | Set charge product and epsilon to zero |
| Solute pairs with no exception row | 133 | 133 | Add zero rows |
| Distance constraints | 2,259 | 12 | Remove the solute rows and keep all 2,247 water rows |

After the transform all 231 solute pairs carry a zero exception row and the
table holds 2,478 rows.

- **How exclusions are stored.** The prepared artifact has no separate
  exclusion array. The importers write an excluded pair as an exception row
  with zero charge product and zero epsilon. `Topology` adds every exception
  row to `topology.exclusions`, and `NonbondedPotential` then removes its
  Lennard-Jones and Coulomb terms. The transform uses the same form, so the
  artifact schema does not change.
- **Bonds no longer imply exclusions.** `Topology` excludes bonded pairs by
  reading the bond list. Once the solute bonds are gone, only the 231 explicit
  rows protect those pairs.
- **What stays.** Solute charges, sigma, epsilon and masses remain on the
  atoms, because the solute-water terms need them.
- **Clear the solute's restraint mask.** The importers mark every non-water atom
  for optional positional restraints, and `run_mlx` applies them by default.
  The transform clears the mask on the solute so that no later run can hold it
  in place.
- **Fail closed.** Raise an error if a term mixes solute and environment atoms,
  the solute is not one complete molecule, an element is outside the
  checkpoint's list, the solute's hydrogen masses were repartitioned, or the
  solute charge is not zero. Also reject any force term outside the table above
  and PME, including implicit solvent, virtual sites and NBFIX overrides. Link
  atoms are out of scope.
- **Update the metadata.** Artifact validation checks declared term counts
  against the arrays. Write the new counts and record the source hashes.

### Keep every excluded pair inside the cutoff

Every excluded solute pair must satisfy this rule at every force evaluation.

```text
max solute pair distance < real_cutoff <= half the shortest box edge
```

The real-space sum includes excluded pairs up to the cutoff. The reciprocal
sum includes them at every distance. `_periodic_coulomb_corrections` then
subtracts the bare `q_i q_j / r`. Inside the cutoff the three parts cancel.
Beyond it the real-space part vanishes and an error of
`-q_i q_j erfc(alpha r) / r` remains, so the energy jumps when a pair crosses.
OpenMM subtracts `q_i q_j erf(alpha r) / r` for excluded pairs and has no such
jump. The two engines agree only while the rule holds.

`project-derived` from scratch probes at `3c6b672`, to be replaced by committed
tests:

- Rotating phi and psi in 10° steps with fixed bond lengths and angles gives a
  largest solute distance of 8.92 Å. A 9 Å cutoff leaves 0.08 Å, less than
  thermal motion. A 12 Å cutoff leaves about 3 Å.
- For one pair with a charge product of −0.25 e² and alpha 0.28 Å⁻¹, crossing
  the cutoff changed the energy by 1.4 × 10⁻² kJ/mol at 9 Å and
  5.9 × 10⁻⁵ kJ/mol at 12 Å.

Check the rule once when building the stripped system and again in the adapter
at every force evaluation. A violation raises an error that names the pair, its
distance and the cutoff. This check reads one number back to the host per
step. Keep it on for every run in this plan and measure its cost before
proposing anything cheaper.

## Adapter contract

`mlx_atomistic.mlmm.AceFFSoluteForceTerm` wraps the existing `AceFFForceTerm`.
`MLIPForceTerm` does not fit here. It builds edges from the MD neighbor list,
while AceFF builds its own graph and its internal Coulomb term needs every
solute pair. Build the term with `from_artifact`, which reads the selection,
bonds, cutoff and units from a stripped artifact and rejects a complete one.

1. **Selection.** `active_indices` lists the solute atoms in model order. The
   adapter gathers their positions and atomic numbers and scatters the forces
   back to an array for the full system. All other atoms receive exactly zero
   from this term.
2. **Unwrapping.** Build a spanning tree from the original solute bonds before
   they are removed. Round each parent-child displacement to its nearest
   lattice image and sum the integer shifts from the root. Apply
   `stop_gradient` to the integer shifts and to the origin shift. The model
   receives one connected molecule for any wrapping of the input. The shifts
   are undone without adding FP32 rounding to the stored coordinates.
3. **Units.** Derive both factors from the artifact's declared units.

   | System units | Coordinate factor to Å | Energy factor | 1 eV/Å becomes |
   | --- | ---: | ---: | ---: |
   | Å and kJ/mol | 1 | 96.48533212331002 | 96.485 kJ/mol/Å |
   | nm and kJ/mol | 10 | 96.48533212331002 | 964.853 kJ/mol/nm |

   The force carries both factors, `F_system = c_length * c_energy * F_model`.
   Use the CODATA factor and not the rounded 96.4916 from the OpenMM-ML
   adapter.
4. **Gas-phase Coulomb only.** Lock `coulomb_cutoff=None` and `cell=None` in
   the wrapped model and reject any other value. The published toluene check
   uses a 12 Å reaction field with a solvent dielectric of 78.3. That mode
   imitates solvent screening. Using it here would screen the solute twice,
   since the water is explicit.
5. **Reference energies.** Leave per-atom reference energies out of the
   dynamics. They are constants and would cost FP32 precision.
6. **Declared limits.** Set `supports_virial = False` and
   `supports_npt = False`. Reject pressure diagnostics and NPT.

## Dynamics settings

- **Integrator.** Use `simulate_nve` with the stripped force terms plus the
  adapter. `run_mlx` accepts no extra force term.
- **Unit scales.** Pass `kinetic_energy_scale=0.01`,
  `force_to_acceleration_scale=100` and
  `boltzmann_constant=BOLTZMANN_CONSTANT_KJ_MOL_K` (0.00831446261815324) for Å,
  dalton, ps and kJ/mol. `SimulationConfig` defaults all three to 1.0 for
  reduced units and raises no error when they are wrong. The Boltzmann constant
  sets the 300 K equilibration and every reported temperature.
- **Constraints.** Water stays rigid with SETTLE. The solute has no
  constraints because AceFF supplies its X-H stretching forces.
- **Time step.** Start at 0.5 fs. Use 0.25 fs to check integration order. Allow
  1 fs only after it passes the same energy test. Do not repartition hydrogen
  masses.
- **Precision.** Set `MLX_ENABLE_TF32=0` before MLX is imported.

## Acceptance gates

Run the gates in order. A failure stops the work. Do not change a threshold
after seeing a result.

OpenMM runs only as a reference through `python3 scripts/run_ref.py` using
OpenMM 8.5.1 in the persistent external reference environment, on its
double-precision `Reference` platform with the same alpha, mesh, order,
cutoff and dispersion flag. Create its system with `constraints=None` and
`rigidWater=False` so that every bonded term is present. By default OpenMM
ignores periodic images in its exclusion correction, so give it whole,
unwrapped molecules.

| Gate | Check | Pass condition |
| --- | --- | --- |
| 1. Accounting | Row counts match the table above. All 231 solute pairs are in `topology.exclusions`. No solute bonded term, scaled 1-4 term or constraint remains. The cutoff rule raises an error on a stretched solute. | Exact |
| 2. Full classical system | Bond, angle, torsion with improper, Lennard-Jones and Coulomb energies against OpenMM, plus forces on every atom. | Bonded terms within 0.002 kJ/mol. Nonbonded energy within 5 × 10⁻⁵ relative. Force error at most 3 RMS and 12 maximum in kJ/mol/nm. |
| 3. Stripped classical system | The same comparison with solute bonded constants set to zero and all 231 pair exceptions zeroed in OpenMM. | Same as gate 2, with every solute bonded energy exactly zero. |
| 4. Removal identity | Full minus stripped equals the solute's classical vacuum energy from OpenMM without a cutoff. Check energy and solute forces. Water forces must not change. | OpenMM within 0.001 kJ/mol and 0.01 kJ/mol/nm. MLX within 0.05 kJ/mol and 0.5 kJ/mol/nm, with [the Coulomb energy measured on the changed rows](#measure-the-coulomb-change-in-gate-4). |
| 5. Hybrid derivative | Central finite differences of an FP64 reference energy against MLX hybrid forces, on all 66 solute coordinates and at least 40 water atoms, including those nearest the solute. Check the adapter's own contribution separately. | Hybrid forces within the gate 2 limits. Adapter forces within 5 × 10⁻⁴ eV/Å after unit conversion, and exactly zero on water. |
| 6. Periodic faces | Move the solute across each face, one edge and one corner. Separately, add random lattice vectors to individual solute atoms. | AceFF energy within 10⁻⁵ eV and forces within 5 × 10⁻⁴ eV/Å. Total energy and forces within the gate 2 limits. |
| 7. CPU and Metal | Every energy term and force with `MLX_ENABLE_TF32=0`. | AceFF limits from gate 6. Classical limits from gate 2. |
| 8. Short NVE | The four runs described below. | See below |

**Gates 2 and 3** use the limits already set by the repository's OpenMM
comparison scripts. They bound FP32 and PME error across the whole system and
could hide a small solute error. Gate 4 closes that gap because the mesh error
cancels in the difference. Its MLX force limit equals the adapter limit in
gate 5.

#### Measure the Coulomb change in gate 4

The MLX Coulomb energy is a sum of parts as large as 638,000 kJ/mol, where FP32
values are 0.0625 apart. A difference of two totals cannot resolve 0.05 kJ/mol.
The exclusion correction alone has this size, because it covers every water.
Gate 4 therefore requires all of these for MLX.

1. The real-space, reciprocal, self and background PME energies are identical in
   the full and stripped systems. The difference must be exactly 0.0.
2. Every exclusion and exception row that involves a water atom is identical in
   both systems.
3. The change in the rows inside the solute matches the OpenMM vacuum Coulomb
   energy within 0.05 kJ/mol. The runtime's own row function evaluates them.
4. The plain difference of the two Coulomb totals matches within 0.25 kJ/mol,
   which is four FP32 steps. This is a coarse check on the assembled energy.

The first three conditions together cover every contribution to the Coulomb
energy. The 0.05 kJ/mol limit also applies to the sum of all removed terms.

Gates 2 to 4 each run on the original coordinates and on one copy with a fixed
random displacement of 0.03 Å per coordinate. The original waters sit at their
ideal geometry, so only the displaced copy exercises the water bond terms.

**Gate 5** needs an FP64 reference. Near the total energy of −24,620 kJ/mol,
neighboring FP32 values are about 0.002 kJ/mol apart. With a 10⁻³ Å step that
rounding alone gives force noise near 10 kJ/mol/nm. Build the
reference energy from the OpenMM stripped energy plus the NumPy FP64 AceFF
implementation in `tests/helpers/tensornet2_numpy_oracle.py`. Scan the step
size and report the plateau. The adapter has its own tighter limit because the
system-wide limit is loose enough to hide a unit or index error on the solute.

The reference energy has jumps. The 12 Å cutoff has no switch, so the energy of
a pair changes abruptly when it crosses the cutoff. A finite difference over
such a jump does not measure a force. Count the pairs that cross on every
coordinate, and choose the smallest step so that none do. The gate passes at
that step. Larger steps must agree on the coordinates without a crossing pair,
which shows the plateau.

**Gate 6** must respect the PME mesh. PME energies are exactly periodic only
for shifts by whole mesh cells. Shift the complete system by whole mesh cells
when comparing total energy, then wrap each atom. Use arbitrary shifts only for
the AceFF term.

Adding a box edge to an FP32 coordinate also rounds it and moves the atom by up
to 4 × 10⁻⁶ Å. That changes the true AceFF energy, so the check on single atoms
has two parts.

1. Use coordinates and box edges whose images are exact FP32 values. Every input
   then describes the same configuration. Energy and forces must be identical.
2. Use the real box. The AceFF energy must match the FP64 energy of the rounded
   input within 10⁻⁵ eV. Forces must match the unshifted system within
   5 × 10⁻⁴ eV/Å.

**Gate 7** runs with the PME plan that production runs bind. It covers the three
Metal neighbor lists `mlx_cell_pairs`, `mlx_cell_tiles` and `mlx_interaction32`,
and one geometry with the solute split across a box corner. Each case builds the
list 20 more times and keeps the largest force error, because MD rebuilds its
list throughout a run.

**Gate 8** uses one starting frame and 20 ps per run. Equilibrate the classical
system and then the hybrid system at 300 K in a fixed cell to produce it. The
isolated solute starts from the same solute geometry and velocities.

| Run | Purpose |
| --- | --- |
| Isolated solute with AceFF at 0.5 fs | Exposes a force error that 749 waters would hide |
| Full classical system, solute unconstrained, 0.5 fs | Baseline for water, PME and SETTLE drift |
| Hybrid at 0.5 fs | The result under test |
| Hybrid at 0.25 fs | Tests integration order |

- All values stay finite and the cutoff rule never fires.
- **Isolated solute.** The linear drift slope of the total energy is at most
  0.02 kJ/mol/ps in magnitude, or 0.4 kJ/mol over 20 ps.
- **Hybrid system.** Run the classical baseline first. Fit both slopes and
  estimate the baseline's standard error `se_classical` from blocks. The hybrid
  run passes when both conditions hold.

  ```text
  |slope_hybrid| <= max(2 * |slope_classical|, 2 * se_classical, 0.05 kJ/mol/ps)
  |slope_hybrid| <= 0.1 kJ/mol/ps
  ```

  The floor of 0.05 prevents a false failure when the baseline slope is near
  zero. The ceiling of 0.1 stops a drifting baseline from excusing the hybrid.
- **Integration order.** Halving the time step from 0.5 to 0.25 fs should divide
  the energy fluctuation by 3.0 to 4.5. Outside that range, measure the FP32
  rounding floor and report it with the result.

`project-derived` The [measured AceFF call](./validation-and-performance.md#run-aceff-20-locally)
takes about 6 ms for this molecule on an M5 Max in Low Power Mode. The 40,000
steps of one 0.5 fs run therefore need about four minutes for AceFF alone. This
estimate was made before gate 8 ran. Its results give the measured times. Run Metal
gates one at a time.

### Results for gates 1 to 4

`project-derived` on the CPU backend with uncommitted code on top of `3c6b672`
and OpenMM 8.5.1. Each cell gives the original coordinates, then the displaced
copy. Reproduce them with this command.

```bash
python3 scripts/run_ref.py -m pytest --run-reference -m reference \
  tests/test_mlmm_openmm_reference.py -s
```

| Gate | Quantity | Measured | Limit | Result |
| --- | --- | ---: | ---: | --- |
| 1 | Row counts, exclusions, constraints and rejected inputs | Exact | Exact | Pass |
| 2 | Largest bonded energy error, kJ/mol | 0.000007, 0.0013 | 0.002 | Pass |
| 2 | Lennard-Jones relative error | 1.0 × 10⁻⁶, 3.9 × 10⁻⁷ | 5 × 10⁻⁵ | Pass |
| 2 | Coulomb relative error | 5.9 × 10⁻⁶, 5.8 × 10⁻⁶ | 5 × 10⁻⁵ | Pass |
| 2 | Nonbonded relative error | 6.8 × 10⁻⁶, 6.6 × 10⁻⁶ | 5 × 10⁻⁵ | Pass |
| 2 | Force error RMS, kJ/mol/nm | 0.0023, 0.0023 | 3 | Pass |
| 2 | Force error maximum, kJ/mol/nm | 0.016, 0.013 | 12 | Pass |
| 3 | Largest bonded energy error, kJ/mol | 0.000007, 0.0005 | 0.002 | Pass |
| 3 | Coulomb relative error | 1.3 × 10⁻⁶, 4.5 × 10⁻⁶ | 5 × 10⁻⁵ | Pass |
| 3 | Nonbonded relative error | 1.6 × 10⁻⁶, 5.1 × 10⁻⁶ | 5 × 10⁻⁵ | Pass |
| 3 | Force error maximum, kJ/mol/nm | 0.016, 0.013 | 12 | Pass |
| 4 | OpenMM energy error, kJ/mol | 8 × 10⁻¹¹, 5 × 10⁻¹¹ | 0.001 | Pass |
| 4 | OpenMM solute force error, kJ/mol/nm | 1 × 10⁻¹², 7 × 10⁻¹² | 0.01 | Pass |
| 4 | MLX change in the four PME energies, kJ/mol | 0.0, 0.0 | 0.0 | Pass |
| 4 | MLX Coulomb error on the changed rows, kJ/mol | 3.3 × 10⁻⁵, 3.2 × 10⁻⁵ | 0.05 | Pass |
| 4 | MLX energy error of all removed terms, kJ/mol | 1.9 × 10⁻⁵, 5.4 × 10⁻⁴ | 0.05 | Pass |
| 4 | MLX difference of Coulomb totals, kJ/mol | 0.129, 0.038 | 0.25 | Pass |
| 4 | MLX solute force error, kJ/mol/nm | 0.006, 0.005 | 0.5 | Pass |
| 4 | Water force change in both engines, kJ/mol/nm | 0.0, 0.0 | 0.01, 0.5 | Pass |

The first run of these gates failed and exposed two numerical errors in the
existing runtime. Stripping did not cause them. Both are fixed. The first run also
showed that a difference of two Coulomb totals could not resolve the gate 4 limit.
The reviewed measurement rule above replaced it, and the limit stayed at
0.05 kJ/mol.

- **Real-space sum.** `mx.sum` adds 793,758 FP32 pair energies one after another
  on the CPU. It returned −494,350.81 kJ/mol where FP64 gives −494,346.89. The
  three real-space routes in `pme.py` now sum short rows first and return
  −494,346.84. Forces were never affected. `tests/test_pme_real_space_sum.py`
  covers this.
- **Planar torsions.** Every torsion route clamped the cosine to ±0.999999, which
  moved each angle within 0.08° of 0° or 180°. The original amide groups are
  planar to within 0.0003°, so their torsion forces were wrong by up to
  8.5 kJ/mol/nm. CMAP forces vanished in that range. The Python and Metal routes
  now use a two-argument arctangent with the same sign convention.
  `tests/test_planar_dihedrals.py` covers this.

### Results for gates 5 to 7

`project-derived` with uncommitted code on top of `3c6b672`, OpenMM 8.5.1 and the
real AceFF-2.0 weights on an M5 Max. Gates 5 and 6 use the CPU backend. Each cell
gives the original coordinates, then the displaced copy. Run the two commands one
after the other.

```bash
python3 scripts/run_ref.py -m pytest --run-data --run-reference \
  tests/test_mlmm_hybrid_gates.py -s
MLX_ENABLE_TF32=0 uv run python -m pytest --run-data --run-gpu \
  tests/test_mlmm_hybrid_gates.py -k gate_7 -s
```

| Gate | Quantity | Measured | Limit | Result |
| --- | --- | ---: | ---: | --- |
| 5 | Hybrid force error RMS, kJ/mol/nm | 0.0047, 0.0073 | 3 | Pass |
| 5 | Hybrid force error maximum, kJ/mol/nm | 0.033, 0.064 | 12 | Pass |
| 5 | Adapter force error maximum, eV/Å | 3.4 × 10⁻⁵, 6.6 × 10⁻⁵ | 5 × 10⁻⁴ | Pass |
| 5 | Adapter force on water | 0.0, 0.0 | 0.0 | Pass |
| 6 | AceFF energy change across faces, edge and corner, eV | 1.9 × 10⁻⁶, 6.3 × 10⁻⁶ | 10⁻⁵ | Pass |
| 6 | AceFF force change across faces, edge and corner, eV/Å | 1.6 × 10⁻⁴, 1.3 × 10⁻⁴ | 5 × 10⁻⁴ | Pass |
| 6 | Bonded energy change, kJ/mol | 0.0001, 0.00195 | 0.002 | Pass |
| 6 | Total energy relative change | 1.2 × 10⁻⁵, 7.5 × 10⁻⁶ | 5 × 10⁻⁵ | Pass |
| 6 | Total force change maximum, kJ/mol/nm | 0.19, 0.21 | 12 | Pass |
| 6 | Exact images of single atoms, energy and force change | 0.0, 0.0 | 0.0 | Pass |
| 6 | Rounded images of single atoms, energy error, eV | 3.9 × 10⁻⁶, 6.5 × 10⁻⁶ | 10⁻⁵ | Pass |
| 6 | Rounded images of single atoms, force change, eV/Å | 2.8 × 10⁻⁴, 3.7 × 10⁻⁴ | 5 × 10⁻⁴ | Pass |

Gate 5 covers all 66 solute coordinates and 42 water atoms, 30 of them the
nearest to the solute. The table uses a step of 10⁻⁵ Å, where no pair crosses the
cutoff. The scan shows why the crossings must be counted.

| Step, Å | Coordinates with a crossing pair, of 192 | Hybrid maximum, all coordinates | Hybrid maximum, no crossing | Adapter maximum, eV/Å |
| ---: | ---: | ---: | ---: | ---: |
| 10⁻² | 141, 152 | 6.6, 6.2 | 3.5, 1.9 | 6.1 × 10⁻³, 6.5 × 10⁻³ |
| 10⁻³ | 20, 20 | 9.1, 4.4 | 0.079, 0.060 | 8.2 × 10⁻⁵, 6.9 × 10⁻⁵ |
| 10⁻⁴ | 1, 3 | 45.3, 2.8 | 0.033, 0.064 | 3.4 × 10⁻⁵, 6.6 × 10⁻⁵ |
| 10⁻⁵ | 0, 0 | 0.033, 0.064 | 0.033, 0.064 | 3.4 × 10⁻⁵, 6.6 × 10⁻⁵ |

The value of 45.3 comes from one pair. OpenMM's own analytic forces differ from
finite differences of its own energy by the same amount at that step.

In gate 6 the bonded change of 0.00195 kJ/mol is a single FP32 step of the
displaced bond energy. The first version of the single-atom check compared the
energies of the rounded and original inputs directly and failed. The displaced
copy changed by 1.8 × 10⁻⁵ eV for shifts of one box and 4.0 × 10⁻⁵ eV for two.
FP64 gives 1.8 × 10⁻⁵ and 3.7 × 10⁻⁵ eV for the same inputs, so the change is
real and comes from rounding the input. The two-part check replaced it and no
limit changed.

The table for gate 7 gives the largest value over both geometries, the corner
case and four runs. The `mlx_interaction32` energies vary slightly between runs.

| Metal against CPU | `mlx_cell_pairs` | `mlx_interaction32` | `mlx_cell_tiles` | Limit |
| --- | ---: | ---: | ---: | ---: |
| AceFF energy, eV | 3.2 × 10⁻⁶ | 3.2 × 10⁻⁶ | 3.2 × 10⁻⁶ | 10⁻⁵ |
| AceFF forces, eV/Å | 9.2 × 10⁻⁶ | 9.2 × 10⁻⁶ | 9.2 × 10⁻⁶ | 5 × 10⁻⁴ |
| Bonded energies, kJ/mol | 0.001 | 0.001 | 0.001 | 0.002 |
| Lennard-Jones, relative | 4.9 × 10⁻⁷ | 8.6 × 10⁻⁷ | 4.9 × 10⁻⁷ | 5 × 10⁻⁵ |
| Coulomb, relative | 9.0 × 10⁻⁶ | 1.8 × 10⁻⁵ | 6.8 × 10⁻⁶ | 5 × 10⁻⁵ |
| Nonbonded, relative | 1.0 × 10⁻⁵ | 2.0 × 10⁻⁵ | 7.6 × 10⁻⁶ | 5 × 10⁻⁵ |
| Hybrid force RMS, kJ/mol/nm | 0.0019 | 0.0019 | 0.0019 | 3 |
| Hybrid force maximum, kJ/mol/nm | 0.015 | 0.017 | 0.016 | 12 |
| Wrong list rebuilds in the corner case, per run | 0 of 20 | 0 of 20 | 0 of 20 | 0 |
| Result | Pass | Pass | Pass | |

### Error found and fixed in `mlx_cell_tiles`

The first run of gate 7 failed for `mlx_cell_tiles`. With the solute split across a
box corner, 14 of 20 list rebuilds gave wrong forces, by up to 4,500 kJ/mol/nm. The
error was in the existing Metal list builder. It also occurred at `3c6b672` with
the complete classical system and without the adapter.

- **Cause.** A grid cell with exactly one atom has no pair inside it, so the
  builder gives that task zero output tiles and the same output offset as the
  next task. The candidate kernel did not check for zero and wrote one tile
  anyway. Two GPU threads then wrote the same slot. When the wrong one was last,
  the next task's first tile was lost with all its pairs. When such a cell was the
  last task, the kernel wrote past the end of its buffer.
- **Origin.** Commit `4625326` of 2026-08-14 moved the task list to Metal. The
  earlier host code removed empty tasks first.
- **Effect.** A lost pair can lie well inside the cutoff. If it was an excluded
  pair such as O-H in water, its correction no longer canceled and the force was
  wrong by thousands of kJ/mol/nm. In the 23,558-atom DHFR system, 13 to 18 of 20
  lists lost tiles whose pairs lie inside the 9 Å cutoff.
- **Scope.** Runs with `mlx_cell_tiles` were affected. Runs with
  `mlx_interaction32` build their own force schedule, so their forces were
  correct. They borrow the tile builder for pressure and virial diagnostics and
  when no PME plan is bound, and those results were exposed to the error.
  `mlx_cell_pairs` was never affected.
- **Fix.** The candidate kernel now receives the tile count of each task and skips
  tasks without tiles, as the two kernels after it already did.
- **Evidence.** After the fix, 300 rebuilds of the split alanine system gave no
  wrong force, against 112 of 300 before. All 40 DHFR lists contain exactly the
  pairs of `mlx_cell_pairs`. `tests/test_neighbor_tile_single_atom_cells.py` checks
  the kernel, a single atom in the last cell, the corner case and a random system
  of DHFR size against an independent FP64 search. It fails with the old kernel.

`historical-frozen` Benchmark records made with `mlx_cell_tiles` between that commit
and this fix need a new run before anyone relies on their energies or forces. See
[the follow-up work](#follow-up-work).

### Results for gate 8

`project-derived` from one run on 2026-12-22. Reproduce it with this command. It
needs the converted weights in `results/models/aceff_2_0/mlx-fp32`. The script
refuses to overwrite a report and exits with code 1 when a check fails.

```bash
caffeinate -i uv run --no-sync python scripts/run_mlmm_gate8_nve.py \
  --output results/mlmm-gate8/report.json
```

| Item | Value |
| --- | --- |
| Machine | MacBook Pro `Mac17,7`, Apple M5 Max, 128 GB, macOS 27.3.1 |
| Power | AC power with Low Power Mode off (`powermode` 0) before and after every stage |
| MLX | 0.31.2 with `MLX_ENABLE_TF32=0` |
| Backend | Metal with `mlx_interaction32` and a bound PME plan. No fallback occurred. The isolated solute needs no neighbor list. |
| Equilibration | Langevin at 300 K with 1 ps⁻¹ friction and 0.5 fs steps. 20 ps classical, then 10 ps hybrid. The second halves averaged 301.7 K and 301.2 K. |
| Sampling | Every 5 fs, which gives 4,001 energies per run |
| Memory | MLX peak of at most 180 MB. 10.1 MB stays allocated after each run is released. |
| Duration | 951 s for all six stages |
| Report | `results/mlmm-gate8/report.json`, not tracked by Git, SHA-256 `5fa7cc6b8fa2cfa21b03d645b86829abbce935feda8cdf766645b6e3c2e3f1fc` |

The report holds every energy series. It also holds the SHA-256 of the inputs, the
weights, the starting frame and every file that was new or changed since `3c6b672`.

| Check | Measured | Limit | Result |
| --- | ---: | ---: | --- |
| Every recorded value is finite | 4 of 4 runs | 4 of 4 runs | Pass |
| Largest solute distance, Å | 9.32 | below 12 | Pass |
| Drift slope of the isolated solute, kJ/mol/ps | +0.0041 ± 0.0005 | 0.02 | Pass |
| Drift slope of the hybrid at 0.5 fs, kJ/mol/ps | +0.0141 ± 0.0093 | 0.05 and 0.1 | Pass |
| Fluctuation at 0.5 fs divided by 0.25 fs | 1.049 | 3.0 to 4.5 | **Fail** |
| **Gate 8** | | | **`passed = false`** |

The plan counts the first two rows as one check. The solute also stayed below
9.38 Å during equilibration. The hybrid limit is the floor of
0.05, because twice the classical slope and twice its standard error are both
smaller. The next table lists all four runs. Slopes are in kJ/mol/ps with the
standard error from 20 blocks. Fluctuations are the root mean square (RMS) around
the fitted line in kJ/mol.

| Run | Slope | Fluctuation | Slope without cutoff steps | Fluctuation without cutoff steps | Cutoff steps alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolated solute, 0.5 fs | +0.0041 ± 0.0005 | 0.117 | no cutoff | no cutoff | no cutoff |
| Full classical, 0.5 fs | −0.0125 ± 0.0112 | 0.436 | −0.0191 ± 0.0030 | 0.289 | 0.337 |
| Hybrid, 0.5 fs | +0.0141 ± 0.0093 | 0.389 | −0.0002 ± 0.0020 | 0.278 | 0.268 |
| Hybrid, 0.25 fs | −0.0213 ± 0.0092 | 0.370 | −0.0059 ± 0.0030 | 0.257 | 0.288 |

| Run | Largest solute distance, Å | Largest constraint error, Å | Wall time, s | Peak memory, MB |
| --- | ---: | ---: | ---: | ---: |
| Isolated solute, 0.5 fs | 9.32 | no constraints | 171 | 71 |
| Full classical, 0.5 fs | 9.27 | 7.0 × 10⁻⁶ | 37 | 143 |
| Hybrid, 0.5 fs | 9.24 | 6.9 × 10⁻⁶ | 200 | 178 |
| Hybrid, 0.25 fs | 9.23 | 6.7 × 10⁻⁶ | 402 | 180 |

The times come from one run that also records energies. They are not a benchmark.

#### Why the fluctuation check cannot decide

Two sources of energy noise do not depend on the time step. Together they are as
large as the measured fluctuation.

- **Cutoff steps.** The 12 Å Lennard-Jones cutoff has no switch. A pair that crosses
  it changes the total energy although no force does work. The script adds up these
  steps in every frame. Their RMS is 0.268 kJ/mol at 0.5 fs and 0.288 at 0.25 fs.
- **FP32 readout.** The Coulomb energy is a sum of parts as large as
  638,000 kJ/mol. Shifting the complete system by whole mesh cells leaves the true
  energy unchanged, yet the reported energy scatters by 0.252 kJ/mol. This comes
  from 64 random shifts in each of three frames, which gave 0.239, 0.242 and 0.272.

Added in quadrature, the two give 0.37 and 0.38 kJ/mol. The measured fluctuations
are 0.389 and 0.370. The part that should shrink with the time step is smaller than
this noise and cannot be resolved.

| Correction applied to both runs | Ratio |
| --- | ---: |
| None. This is the gate value. | 1.05 |
| Cutoff steps removed | 1.08 |
| FP32 readout removed | 1.09 |
| Both removed | 2.35 |

The last ratio is not a measurement either. It moves from 1.5 to 3.8 when the
readout noise goes from 0.239 to 0.255 kJ/mol, which is within the spread of the
three frames. These corrections explain the result and never enter the verdict.

The run therefore neither confirms nor refutes second-order integration for the
hybrid system. A test that can decide needs a smooth cutoff and a less noisy energy
readout. It would be a new gate with limits set before its first run.

### Errors found and fixed in constrained dynamics

A short test of the gate 8 script failed before the formal run. The classical system
lost 1,204 kJ/mol in 0.1 ps with each of the three neighbor lists. The first error
below caused that loss. The second became visible once the first was corrected. Both
were in the existing runtime and both are fixed. The suites for gates 1 to 7 passed
again afterwards, and gates 1 to 6 reproduced the values in the tables above.

- **Missing velocity correction in `simulate_nve`.** RATTLE moves the atoms back
  onto their constraints after each drift. It must also add that displacement,
  divided by the time step, to the velocities. `simulate_nve` skipped the second
  part, so rotating molecules lost kinetic energy. One free water lost 31% of it in
  1 ps at 0.5 fs. Commit `dfb0390` of 2026-07-31 had fixed the Langevin integrator
  only. `simulate_nve` now applies the correction for every constraint type.
- **Heating in the SETTLE position step.** The Metal kernel rebuilt each water in
  absolute FP32 coordinates and subtracted positions near 30 Å to get a tiny
  displacement. The rounding error became a velocity error when divided by the time
  step. Before the fix, 749 waters without forces gained 8.7 kJ/mol/ps at 0.5 fs in
  the frictionless Langevin integrator. The Metal and CPU routes now solve for three impulses
  along the old bonds with three Newton steps in FP32. A similar set of 749 waters
  now gains 0.04 kJ/mol/ps there and loses 0.008 in `simulate_nve`. A fourth Newton
  step made no difference.
- **Changed behavior.** SETTLE no longer moves a water that crosses the boundary into
  one image. Each atom stays in its own wrapped image. Distances and energies use the
  nearest image and do not change.
- **Scope.** NVT and NPT runs have had the velocity correction since `dfb0390`. The
  committed NVE benchmarks use no constraints. One tutorial,
  `notebooks/workflows/01-md-molecular-mechanics.ipynb`, runs constrained NVE and
  stores no output, so its energy plot changes on the next run.
- **Evidence.** `tests/test_rigid_water_dynamics.py` compares both routes with an FP64
  solution and with frictionless Langevin dynamics. It also checks boundary
  crossings and bounds the heating of free waters. Five of its tests fail when the
  velocity correction is removed.

### Follow-up work

Neither item changes a gate result. Each needs its own review.

1. **SHAKE for X-H groups.** The SHAKE solver still subtracts absolute FP32
   positions, so it heats in the same way. In a 28.7 Å box, 749 free XH₃ groups
   gained 57 kJ/mol/ps at 0.25 fs and 0.2 at 2 fs. In a 62.2 Å box they gained 17 at
   0.5 fs. This plan never uses SHAKE because the solute has no constraints. The fix
   is the same impulse solve, together with passing the drift to the solver before
   it is rounded. The second part matters most in large boxes.
2. **Benchmarks made with `mlx_cell_tiles`.** Rerun the records made after `4625326`,
   starting with the
   [adaptive scatter report](./benchmarks/md-left-grouped-neighbor-scatter-m5max.md)
   and the 47,116-atom JAC case, which still selects that list. Pressure and virial
   results from `mlx_interaction32` runs in that period used the same builder and
   need the same check.

## AceFF-2-RESP-1

In this step the solute's charges follow its geometry. AceFF-2-RESP-1 supplies the
internal energy and one charge for each atom, fitted to the restrained electrostatic
potential (RESP). `mlx_atomistic.mlmm.AceFFRespSoluteForceTerm` then corrects the
Coulomb energy between solute and water for these charges. The water does not change
the charges, so the solute is not polarized.

**Status:** gates R0 to R7 pass.

**Opened by waiver.** The rule for this step was that all eight gates pass. Gate 8 has
the verdict `passed = false`, and that verdict stays on record. The project owner
reviewed the evidence on 2026-12-22 and waived the one failed check, the fluctuation
ratio. The waiver covers the start of this step and nothing else. It does not show
second-order integration for the hybrid system.

### Get the RESP-1 weights

`source` [Acellera/AceFF-2-RESP-1](https://huggingface.co/Acellera/AceFF-2-RESP-1/tree/a817481a271f45ac7c9aa1848a8eae067aceb95a)
provides the checkpoint under Apache 2.0. The converter checks its size of 6,316,859
bytes and its SHA-256 before it reads any tensor. Use a new output directory.

```bash
model=results/models/aceff_2_resp_1
hf download Acellera/AceFF-2-RESP-1 aceff-2-resp-1.ckpt \
  --revision a817481a271f45ac7c9aa1848a8eae067aceb95a \
  --local-dir "$model/original"
uv run --locked python scripts/convert_aceff2_weights.py --model aceff-2-resp-1 \
  --ckpt "$model/original/aceff-2-resp-1.ckpt" --output "$model/mlx-fp32"
```

The checkpoint calls itself `tensornet2`, but its equations differ from AceFF-2.0. The
converted package therefore uses the name `tensornet2_resp`, and the runtime rejects
either set of weights with the other equations.

| Part | AceFF-2.0 | AceFF-2-RESP-1 |
| --- | --- | --- |
| Message width | 128 in both layers | 64, then 32 |
| Charge channels | 16 latent channels | 1, fitted to RESP charges |
| Charge head | Reads three norms and replaces the charges in each layer | Reads one norm and adds a change in each layer |
| Coulomb energy | Weighted mean over all steps | Final charges only |
| Ziegler-Biersack-Littmark (ZBL) repulsion | None | Always added, ends at 2.646 Å |

The released code adds the ZBL energy in Hartree to an energy in eV without a
conversion. The model was trained that way, so the port keeps it.

### Charge coupling

```text
E  = E_MM_stripped + E_RESP1(R) + dE
dE = direct + reciprocal,   d_i = q_i - q_i_MM

direct     = k_e * sum over solute i, water j of d_i * q_j * erfc(alpha * r_ij) / r_ij
reciprocal = (4 pi k_e / V) * sum over k != 0 of exp(-k^2 / (4 alpha^2)) / k^2
             * Re[conj(sum_i d_i exp(i k r_i)) * sum_j q_j exp(i k r_j)]
```

PME keeps the fixed classical charges `q_i_MM`. `dE` is the complete periodic Coulomb
energy between the charge differences `d_i` and the water. Lennard-Jones terms do not
change. The interaction of the solute with its own periodic images keeps the classical
charges.

The `arm` argument selects the charges. All arms use the same weights, so a difference
between them is an effect of the charges alone.

| Arm | Charges `q_i` | Forces from `dE` |
| --- | --- | --- |
| `"control"` | Classical, so `dE` is zero | None |
| `"static"` | RESP-1 charges averaged over conformers and equivalent atoms, then frozen | Pair forces on solute and water |
| `"dynamic"` | RESP-1 charges at the current geometry | Pair forces, and the charge response `-(dq/dR)^T (dE/dq)` on the solute |

**Why the reciprocal part is included.** `source` The
[upstream study](https://arxiv.org/abs/2608.13355) adds only the direct part and
assumes that the rest is negligible. Gate R4 measured the rest. It changes by up to
1.4 kJ/mol between frames, above the limit of 1 kJ/mol set before the run. The
direct part alone also depends on `alpha`, which should be a purely numerical setting.
The sum of both parts does not. `include_reciprocal=False` keeps the published formula
for comparison.

Build the term from an artifact made with `strip_solute_internal_terms`, and use it with
the force terms of that artifact. The static arm also needs `static_charges`, which
`conformer_averaged_charges` computes.

```python
from mlx_atomistic.mlip_weights import load_mlip_safetensors_package
from mlx_atomistic.mlmm import AceFFRespSoluteForceTerm
from mlx_atomistic.tensornet2 import TensorNet2Config, TensorNet2Weights

package = load_mlip_safetensors_package("results/models/aceff_2_resp_1/mlx-fp32")
config = TensorNet2Config.from_mapping(package.config)
weights = TensorNet2Weights.from_state_dict(package.weights, config)
term = AceFFRespSoluteForceTerm.from_artifact(stripped, weights, config, arm="dynamic")
energy, forces, parts = term.energy_forces_with_components(positions, cell)
```

`parts["embedding"]` is `dE`. The default reciprocal cutoff of 2.0 Å⁻¹ is enough for
`alpha` up to 0.28 Å⁻¹. The term rejects a larger `alpha` and names the cutoff that it
needs. The [adapter contract](#adapter-contract) and its limits apply here too. The solute
must be neutral, the cell orthorhombic and the volume fixed.

### Results for gates R0 to R7

`current-verified` at `07b4c64` with MLX 0.33.0 on an Apple M5 Max. The reports of gates
R5 to R7 were written just before that commit. The SHA-256 of every source file that they
record matches it. Every limit was set before the run that it judges.

| Gate | Check | Backend | Largest error or result | Limit |
| --- | --- | --- | --- | --- |
| R0. Checkpoint | Pinned source, all settings, each of the 83 tensors used once | CPU | Exact | Exact |
| R1. Model | Five molecules against a separate FP64 implementation | CPU | 1.5 × 10⁻⁶ eV, 1.0 × 10⁻⁵ eV/Å, 9 × 10⁻⁷ e | 10⁻⁴, 5 × 10⁻⁴, 10⁻⁵ |
| | Wiggle150 errors against the published 2.67 (mean) and 3.41 (root mean square) kcal/mol | CPU | 2.672 and 3.414 | ± 0.01 |
| R2. Charges | Sum equals the total charge | CPU | 3 × 10⁻⁷ e | 10⁻⁵ |
| R3. Derivative | Forces against finite differences of an FP64 energy, on the solute and 42 water atoms | CPU | 8.4 × 10⁻⁵ eV/Å | 5 × 10⁻⁴ |
| R4. Coupling | `dE` against FP64 Ewald energies from OpenMM | CPU | 8.6 × 10⁻⁵ kJ/mol | 10⁻⁴ |
| R5. Metal | Total forces against the CPU, three arms and three neighbor lists | Metal | 0.017 kJ/mol/nm | 12 |
| | The R4 comparison on Metal | Metal | 3.1 × 10⁻⁵ kJ/mol | 10⁻⁴ |
| R6. Dynamics | Ratio of work errors at two strides | Metal | 3.92 | 3.0 to 4.5 |
| | Drift of two 5 ps NVE runs without cutoff steps | Metal | 0.030 kJ/mol/ps | 0.1 |
| R7. Three arms | `dE` against FP64 on 20 of 200 frames | Metal | 1.0 × 10⁻⁴ kJ/mol | 5 × 10⁻³ |

Several gates also contain a mistake that must fail. Gate R3 rejects forces without the
charge response, which miss by 0.16 eV/Å. Gate R1 rejects a reordered embedding layer,
swapped edge charges and a missing or converted ZBL term.

`project-derived` The R4 values in the table come from ten frames, and so does the R4
comparison on Metal. The scripts for these frames stay with the reports in
`results/aceff2-resp1-plan/`, which Git does not track. The tracked test runs the same
comparison on two geometries.

```bash
# R0 to R3. The Wiggle150 check is skipped unless its data file is present.
uv run --locked python -m pytest --run-data \
  tests/test_mlip_weights.py tests/test_tensornet2_resp.py tests/test_mlmm_resp.py
# R4
python3 scripts/run_ref.py -m pytest --run-data --run-reference \
  tests/test_mlmm_resp.py -k gate_r4
# R5
MLX_ENABLE_TF32=0 uv run --locked python -m pytest --run-data --run-gpu \
  tests/test_tensornet2_resp.py tests/test_mlmm_resp.py -k gate_r5
# R6 and R7. R6 starts from the frame that gate 8 saved, and R7 reads the frames of R6.
uv run --locked python scripts/run_resp1_gates.py r6 --output-dir results/resp1-gates \
  --start-frame results/mlmm-gate8/report-start-frame.npz
uv run --locked python scripts/run_resp1_gates.py r7 --output-dir results/resp1-gates
```

### Short dynamics in gate R6

Gate 8 could not decide whether the time-step error has the right order. Gate R6 asks a
narrower question that rounding and cutoff steps cannot hide. Along 1 ps of the dynamic
arm it compares the change of the learned energy with the work of the learned force. For
a correct force, doubling the stride multiplies the error by 4.

| Force | Error at a stride of 0.5 fs, kJ/mol | Error at a stride of 1 fs, kJ/mol | Ratio |
| --- | ---: | ---: | ---: |
| As used in dynamics | 0.111 | 0.434 | **3.92** |
| Without the charge response, first 0.25 ps | 2.51 | 2.56 | 1.02, rejected |

The test has a resolution limit. A charge response that is 1% too small fails, and one
that is 0.5% too small passes.

| Arm | Drift without cutoff steps, kJ/mol/ps | Raw drift, not judged | Time per step |
| --- | ---: | ---: | ---: |
| Control | +0.021 ± 0.006 | −0.208 ± 0.040 | 7.4 ms |
| Dynamic | +0.030 ± 0.008 | +0.071 ± 0.063 | 8.4 ms |

An earlier run of the same protocol gave a ratio of 3.99 and drifts of +0.032 for the
control and +0.007 for the dynamic arm. The order changed, so the drifts do not rank the
arms.

The times are for the 2,269-atom system on AC power in Low Power Mode with
`mlx_interaction32`. They come from validation runs and are not a benchmark. The
reciprocal part adds 0.3 to 0.7 ms to a force call of 6 to 7 ms.

### Differences between the arms in gate R7

All arms were evaluated on the same 200 frames, 100 from each NVE run. `dE` is a mean with
its block standard error in kJ/mol. Forces are root mean squares over the solute in
kJ/mol/Å.

| Quantity | Frames of the control run | Frames of the dynamic run |
| --- | ---: | ---: |
| `dE`, static arm | 1.38 ± 0.29 | 0.86 ± 0.32 |
| `dE`, dynamic arm | 5.66 ± 0.26 | 2.04 ± 0.44 |
| Reciprocal part of `dE`, dynamic arm | 1.00 ± 0.08 | 0.49 ± 0.15 |
| Largest range of one atomic charge, e | 0.28 | 0.31 |
| Force change, static minus control | 1.6 | 1.9 |
| Charge-response force, dynamic arm | 14.4 | 15.9 |

The charge response is the main effect. It is eight to nine times the force change of the
static arm and reaches 107 kJ/mol/Å (1.1 eV/Å) on one coordinate.

### What these gates do not show

- **Accuracy.** The gates show that the model and the coupling are implemented correctly.
  They do not compare solvation or conformer energies with experiment or quantum
  chemistry. On the strained conformers of Wiggle150, RESP-1 has a larger mean error than
  AceFF-2.0, 2.67 against 1.76 kcal/mol.
- **Populations.** The two runs last 5 ps and start from one frame that was equilibrated
  with the dynamic arm. The values of gate R7 describe these frames only.
- **Polarization.** `source` The upstream study also adds a polarization term with an energy
  penalty and applies Thole damping to it. No arm includes it. It would be a separate arm
  with its own gates.

## Order of work

Each step waits for review of the one before it.

1. Copy the two input files into `tests/fixtures/amber/` with their source and
   license recorded. `vendors/` is not tracked, so tests cannot depend on it.
2. Write the stripping transform and its tests. Pass gates 1 to 4. No model
   weights are needed.
3. Write the adapter and its tests. Pass gates 5 to 7. Routine tests use
   synthetic weights and the real checkpoint runs behind `--run-data`.
4. Write the validation script. Pass gate 8 and save its report under
   `results/`.
5. Update the roadmap and validation ledger with the measured results.

Steps 1 to 3 and step 5 are done. Step 4 ran gate 8 in full and saved its report,
but the gate did not pass. The owner's waiver opened AceFF-2-RESP-1, which has its own
gates.

## Out of scope

Constant pressure, virials, link atoms, charged solutes, `Na` and `K`,
polarization, free energies, sampling claims and performance claims are outside
this plan. `AceFF-2-OMOL` is not needed for a neutral solute in pure water.
