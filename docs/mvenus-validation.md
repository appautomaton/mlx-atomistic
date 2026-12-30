# mVenus validation protocol

This protocol separates numerical agreement on a fixed structure from a
prediction of delayed fluorescence at a withheld light intensity.

The [integration test](../tests/test_mvenus_photophysics_pipeline.py)
checks the workflow on synthetic inputs. It uses formaldehyde for the
electronic calculation and tests chromophore extraction separately.
The same simulator supplies both calibration and withheld data. A passing
test establishes internal consistency only. A prediction for mVenus or a
variant requires independent measurements.

## Define the input

`source` The [Q0 structure](../tests/fixtures/qc/mvenus_q0_7pnn.json)
uses 29 atoms of CR2 A66 from [7PNN](https://doi.org/10.2210/pdb7PNN/pdb)
and two link hydrogens. The deposited model includes a phenolic hydrogen.
Removing it, choosing a charge of −1 and keeping the geometry unrelaxed
are modeling decisions. The caps produce an amine and an aldehyde at
the boundary. Use this vacuum system for comparing codes. Its excited
states need not represent the protein.

`project-derived` Compare the same 136-electron singlet in both codes with
spherical def2-SVP and def2-SVP-JKFIT. Check the atom order, positions, basis
functions and nuclear repulsion before comparing SCF results. The
[fixture instructions](../tests/fixtures/qc/README.md#mvenus_q0_7pnnjson)
separate the input check, an explicit solve, reuse and evidence verification.
Use all electrons for RHF. Reserve the 19 frozen core orbitals for later
correlated or excited-state comparisons. Never combine the vacuum record
with MM charges from another geometry.

The [PySCF reference tests](../tests/test_qc_excited_states.py) compare
ADC(2) excitation energies on small molecules including water and
formaldehyde. Before interpreting a chromophore shift, match the geometry,
point charges, orbital and auxiliary bases, frozen core, spin and state
character in an independent calculation. A passing vacuum RHF check leaves
that comparison open.

## Check the prepared pocket

Inspect the same atom selection before and after relaxation. Use the
in-memory `PreparedSystem` for each stage. The radius is a diagnostic choice,
not a binding criterion. Retain any experimentally supported bound ions.

```python
import numpy as np
from mlx_atomistic.prep import audit_pocket_environment

anchors = np.flatnonzero(
    (prepared.chain_ids == "A")
    & (prepared.residue_ids == 66)
    & (prepared.residue_names == "CR2")
)
report = audit_pocket_environment(prepared, anchors, radius_angstrom=8.0)
contacts = [ion for ion in report["ions"] if ion["near_pocket"]]
```

`historical-frozen` In the 39,710-atom prepared input (SHA-256 prefixes
`c510217284e6` for metadata and `6156ba76fdc6` for arrays), Na⁺ indices
39649 and 39664 were 5.20 and 2.99 Å from the nearest CR2 atoms, respectively.
Indices are zero-based, and the 29 anchors include hydrogen. Within 8 Å of
each ion there were 107 and 92 receptor heavy atoms. The largest count for
any other ion was 39. These are pre-production coordinates. The original
placement log is unavailable, so the initial sites and spectral effect
remain unresolved.

New native solvations record the seed, solute translation, replaced water
candidate, initial ion coordinates and the distance limits applied at
placement. The nearest input atom may belong to a retained water or ion.
The candidate index refers to the filtered solvent pool, not a crystal water
ID. The `ionic_strength_m` input is a target. Check the actual ion counts,
including counterions. Compare water oxygen locations with the aligned crystal
structure. Inspect explicit polar hydrogens and confirm the protonation
model independently. Record the actual salts and concentrations before
assigning a buffer label.

## Historical calculations

`historical-frozen` The exploratory 7PNN runs on an MD snapshot used a
capped 31-atom quantum region, the `def2-SVP` orbital basis and 19 frozen orbitals. The local `photophysics_e2e_summary.json`
snapshot (SHA-256 prefix `31044d2e232b`) combines earlier results with
partial full-box checkpoints. Use these single-geometry diagnostics to
design checks. They do not establish ensemble predictions.

| Check | Recorded result | Interpretation |
| --- | --- | --- |
| Vertical RI-ADC(2) absorption | The first excited singlet (S1) was 513.8 nm with 3,823 charges in the protein and a 16 Å hydration shell. The full-box selection gave 529.5 nm with 39,648 nonzero MM charges and net MM charge `+1.000003 e`. | The difference is about +15.7 nm or −71 meV (`project-derived`). Both values are absorption energies. The second does not establish emission at 528 nm. Recheck the shift with identical inputs apart from the charge selection. |
| State matching | Absolute CIS–ADC(2) singles overlaps were 0.943 for S1, 0.944 for T1 and 0.080 for T2 in the full-box checkpoint. | T2 is unresolved. Low overlap alone cannot identify a root swap. Exclude its spin–orbit coupling (SOC) from rate estimates until the assignment is secure. |
| Open-shell reference | The earlier UHF triplet gave `<S²> = 3.0825` versus 2 for a pure triplet. The UMP2 ground-to-triplet gap was 5.705 eV. | Exclude this reference and its UMP2 gap from quantitative predictions. Suspend UADC(2) on this reference until step 2 passes. The cause of the gap remains open. |

## 1. Distinguish the optical measurements

Combine optical and molecular results for `mVenus` only after state identity,
structural pairing and charge selection pass.

`source`
[Peng et al. (2021), Fig. 3c and the mVenus results](https://pmc.ncbi.nlm.nih.gov/articles/PMC8767457/)
report a roughly 0.5 ms component in parent mVenus and a
delayed-fluorescence decay rate that varies with 830 nm secondary intensity.
For mVenus/H148S, the text gives about 100 ms for a second modulation
component and [Figure S5](https://doi.org/10.1021/acs.jpcb.1c00649.s001)
gives about 50 ms. Use the additional component as a qualitative check.
The two-component fit in Figure S4 and the simulations in Figure 7 concern
EYFP/H148S. Table 1 lists optical recovery products for T → S0 and D → S0
but omits the T → S1 product in Equation 1. Identify any value assumed or
fitted for that branch. The former 25 µs test value was an assumption.

`project-derived` Keep the default S0, S1, T1, Tn model and its continuous
illumination behavior. Reuse the population solver across constant segments.
Add independent nonemissive Tn → S0 recovery and an optional dark state D.
The paper's D is distinct from Tn. Before replacing Tn by effective return
rates, compare gated counts with the explicit model at the intended pulse
widths and intensities. Count each exit once.

| Observable | Acceptance check |
| --- | --- |
| Continuous-wave (CW) enhancement | Compare steady emission under both beams with primary-only illumination. A separate nonemissive return to the ground state must be able to increase CW fluorescence with zero delayed photons. |
| Synchronously amplified fluorescence image recovery (SAFIRe) | With the primary on, find the periodic state reachable from the preparation. Check cycle closure and the complex first harmonic against a first-order response at `ω = 2πf`. Report the mean F0, depth `2 abs(F1) / F0` for positive F0, and phase relative to the drive. Zero amplitude has no phase. |
| Optically activated delayed fluorescence (OADF) | Prepare with the pump pulse, switch it off and integrate delayed photons in the detector gate. Subtract matched pump-only and secondary-only traces and add back the dark blank. Check the photon counter against an exponential with a decay shorter than the sampling interval. |

Integrate the detected emission rate over each gate with an augmented
matrix exponential. Fit the resolved pump-off decay at each secondary
intensity. A blank with no delayed photons supplies no decay time. Never
fill a missing measurement with a population or the slowest eigenvalue.
Fit the pump-on frequency response separately.

Use `fit_oadf_intensity_series` on a single resolved mode in the low-flux
regime. Fit rates before inverting the zero-intensity intercept and its
confidence bounds. The slope constrains
the product of absorption cross section and depletion yield. It cannot
separate absorption from branching. Keep calibration and test traces apart.
Test protonation, isomerization and charge separation against independent
observations before assigning a molecular identity to the slow component.

## 2. Establish the T1 reference and track states

Compare Fock matrices and energies against an independent double-precision
reference at the same geometry, basis, charge field and starting density. Then compare
high-spin occupations and orbital stability, spin density, natural
occupations and correlation denominators on matched small fixtures.
Use restricted open-shell Hartree–Fock (ROHF) as a control with a compatible
response method. Recheck state character and energies against an independent
reference. Keep the [limitations of open-shell ADC](https://doi.org/10.1063/5.0207684)
in view. Spin scaling alone cannot repair the state vectors.

Match transition densities or amplitudes in a common orbital basis across
methods and geometries. Require one-to-one assignments or track a nearly
degenerate subspace jointly. Preserve the mapping on restart and apply it
to gradients and SOC. For near-infrared absorption, compute `T1 → Tn`
moments on relaxed or sampled T1 geometries. A ground-to-T1 gap cannot
supply this transition. Report whether a bright root lies strictly above
700 nm and separately predict the response at fixed experimental laser
wavelengths, including 830 nm.

## 3. Check S1 relaxation and the quantum region

`source`
[Lee et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11971446/#Tab1)
reports 515/532 nm excitation/emission for mVenus. FPbase lists 515/527 nm
for [mVenus](https://www.fpbase.org/protein/mvenus/) and 515/528 nm for
[Venus](https://www.fpbase.org/protein/venus/). Match construct, buffer,
temperature, pH, oxygenation, illumination and detection before comparing
results. An excitation scan alone cannot validate an absorption spectrum.

`project-derived` The nominal 515 to 528 nm separation is 59.3 meV.
Use RI-CIS relaxation followed by an RI-ADC(2) vertical emission energy
as an intermediate check, graded by
[`evaluate_ensemble_stokes_shift`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py).
Compare with better S1 geometries or correlated derivatives along bond-length
alternation, ring torsions and key hydrogen bonds. Hold the vertical
energy method fixed. The proposed geometry budget requires the absolute
change in predicted Stokes shift to be **less than 15 meV** on each paired
validation case. Report uncertainty and tighten the budget for smaller
mutant effects. If paired `S1` relaxation exceeds the `15 meV` `RI-CIS`
Stokes budget, switch to the `RI-TDA` hybrid and range-separated
excited-state analytical gradients before scaling up. They have not run on
`mVenus` yet.

`source` Use [7PNN](https://www.rcsb.org/structure/7PNN) chain A author
numbering. Conventional GFP Tyr203, His148, Glu222, Ser205 and Arg96 map
to Tyr202, His147, Glu221, Ser204 and Arg95, respectively.
[6VIO](https://www.rcsb.org/structure/6VIO) is EYFP/H148S at 3.60 Å.
Use it for structural comparison. Build mVenus/H148S from the same 1.43 Å
7PNN parent as the control. Repack and relax local side chains. Record
missing residues, caps, both CR2 linkages, protonation and solvent composition.
Identify any departure from the experimental phosphate-buffered saline.
Compare nested quantum regions on identical frames.

| Region | Composition and purpose |
| --- | --- |
| Q0 | CR2 A66 with two link hydrogens. Retain it for regression. |
| Q1 | Add the Tyr202 ring, His147, Arg95, Glu221 and the water site occupied by HOH434 in the crystal. Track water exchange across frames. |
| Q2 | Add Ser204, Gln93 and other waters or groups selected by occupancy and electronic response. For proton transfer, include the complete participating chain from the outset. |

Check boundary charges, protonation and force projection for each region.
For a finite field, apply imaging and boundary charge shifts and exclude
quantum atoms before calling `select_embedding_shell`. Record the imaging
convention, distance rule, selected atom indices and net charge. By default,
any atom within the cutoff brings in its complete group. Pass `contact_mask`
to let only the marked atoms do so, such as the water oxygens. The complete
group is kept in both cases. These two rules and a molecular centroid cutoff
can select different waters even at the same radius.
Vary environment size and polarization separately. A finite box of point
charges does not reproduce periodic electrostatics by construction. Compare
spectra, state ordering and mutant shifts against a larger quantum region
or [responsive embedding](https://doi.org/10.1021/acs.jctc.5b00650).

For a charge-selection comparison at one fixed geometry, build the vacuum
integrals once. Derive both fields from the original vacuum object and solve
the electronic state separately in each field.

```python
vacuum = qc.build_ri_integrals(system, basis, aux_basis=aux_basis)
states = []
for field in (shell_field, full_box_field):
    embedded = vacuum.with_point_charges(system, basis, field)
    ground = qc.run_rks(embedded, basis, grid, functional="pbe0")
    if not ground.converged:
        raise RuntimeError("Embedding comparison requires a converged reference")
    roots = qc.run_ri_tda(
        ground, embedded, system=system, basis=basis, aux_basis=aux_basis, grid=grid
    )
    if not roots.converged:
        raise RuntimeError("The excitation solver did not converge")
    states.append((ground, roots))
```

Here `basis` is the orbital `BasisSet`. The example uses PBE0 to show data
reuse. Match state character before comparing energies. Rebuild the vacuum
integrals after moving any QM atom, changing the quantum region or changing
either basis. The historical ADC(2) values above require a separate
comparison with that method.

### Check the charge before and after shell selection

Use `prep.extract_nested_qm_regions` to inspect each partition before
solving it. The example uses a tolerance of 10⁻⁶ elementary charges (e).
Choose a limit appropriate to the precision of the supplied charges.

```python
from mlx_atomistic import prep

regions = prep.extract_nested_qm_regions(
    positions_angstrom, elements, atom_names, residue_keys, residue_names,
    mm_charges, bonds, region_specs,
    cutoff_angstrom=16.0,
    max_full_model_charge_delta=1e-6,
)
for region in regions:
    print(region.name, region.full_model_charge, region.selected_model_charge)
```

`total_frame_charge` sums the supplied MM charges. Extraction has no
record of earlier edits. The classical `charge_conservation_residual`
adds removed partial charges and discarded host charges back to the
remaining MM pool before comparing it with that input sum. It can be
zero even when the model charge changes.

| Quantity in e | Meaning |
| --- | --- |
| `qm_charge_delta` | Integer QM charge minus the partial charges removed from the QM atoms. |
| `full_model_charge` | QM charge plus the entire MM pool after boundary treatment, before cutoff. |
| `full_model_charge_delta` | Full model charge minus the supplied frame charge. |
| `selected_model_charge` | QM charge plus the MM groups retained for the finite calculation. |
| `selection_charge_delta` | Selected shell charge minus the full MM pool charge. |

For example, replacing +0.0282 e of partial charges with a neutral QM
fragment changes the full charge by −0.0282 e under `shift`. With
`zero_host`, subtract the discarded host charges as well. The two
changes can cancel. If your model calls for a charge transfer, move
the same amount from the active atoms to retained atoms before
extraction to preserve the supplied frame sum. The extractor never
balances a QM replacement automatically.

One `mm_charges` array serves every region in a call. If two regions need
different transfers, extract each one separately from its own balanced copy
of the original charges and keep the frame sum unchanged in both. Separate
calls do not compare regions, so verify that the QM atoms are nested and the
positions are identical. MM atoms common to both regions can then carry
different charges, and any comparison includes that change.

The limit is off by default. When supplied, it bounds the absolute
`full_model_charge_delta` of every region. Equality passes, including
at zero. Omitting a charged group can still change the selected total.
`charge_tolerance` applies only when inferring an omitted QM charge.

### Check the closest charge to the boundary

A point charge very close to a QM atom or link hydrogen can distort the
electron density. Ask the extracted region for its closest approaches
before starting an electronic solve. The distance limit below is an
example. Choose one that you have tested for your basis and boundary.

```python
limit_angstrom = 1.2
for region in regions:
    nearest = region.nearest_active_charges()
    link = nearest.link_atom
    if link is not None and link.distance_angstrom < limit_angstrom:
        raise ValueError(
            f"{region.name}: the link for bond {link.cut_bond} is "
            f"{link.distance_angstrom:.3f} Å from MM atom {link.mm_frame_index} "
            f"with charge {link.charge:+.4f} e"
        )
```

`nearest.qm_atom` gives the same report for the real QM atoms and names the
atom in `qm_atom_index`. A category is `None` when it has no eligible
pair, for example when the region cuts no bond. All indices refer to the
original frame.

The search covers the charges that the finite calculation will use, after
host treatment and group selection. It skips zeroed hosts and other exact
zeros. A group dropped by the cutoff is not reported, even if it lies closer
to a link or to a larger QM region than the selected groups. That can
happen with `anchor_mode="core"`, where the cutoff is measured from the
first region. Periodic images are not generated.

Very small charges still count. A redistribution that almost cancels can
leave a residue near rounding error, so read the charge together with the
distance. The query changes no charge and applies no limit of its own.

### Follow one state when the quantum region grows

Increasing the QM region can introduce new low-lying states. The second
root of the smaller region might be the fourth root of the larger one.
Choose the transition on the first region and follow its character.
Compare excitation energies in eV. Ground-state totals for different
atom counts have different reference energies.

Use the same aligned frame, verify the real atom indices are strictly
nested and check both boundaries as above. To isolate a region change,
keep orbital and fitting basis families and grid settings fixed. The
matcher does not enforce those choices across regions. A change in
basis alone can shift the energy of a well-matched state.

For each region, obtain
the orbital basis, the restricted Kohn–Sham result and its paired
`run_ri_tda` result. Keep these three objects together. Release the
integral factors once their last calculation finishes. The following
analysis uses the solved states and builds at most one cross-basis
overlap matrix.

```python
from mlx_atomistic import qc

smaller = (basis0, rks0, tda0)
larger = (basis1, rks1, tda1)
match = qc.match_local_tda_state(smaller, larger, state_index=2)
print(match.target_state_index, 1000 * match.excitation_energy_shift_ev)  # meV
print(match.physical_overlap, match.forward_retention, match.reverse_retention)
```

Both state indices start at one. The shift is larger minus smaller in
this example. For another expansion, use the matched index as the next
reference. Check the first and last regions directly as well if a
cumulative change matters.

The match requires a unique best partner in **both** directions. A
nearly lost projection can look perfect after normalization. Inspect
the raw overlap, squared retentions and the margin over both solved
and possible omitted states. A `StateTrackingError` withholds the shift.
If the selected root is at the top of a truncated window, solve for
an upper neighbor before retrying. Do not substitute a different root.

Each TDA result needs its original orbitals. Older results without a
reference fingerprint cannot be checked by this helper. The default
1 meV neighbor screen is smaller than the roughly 2.7 meV iterative
search tolerance on the FP32 route. Refine close cases in FP64 before
interpreting small differences. A match alone
does not verify frame alignment, SCF stability, the chemical partition
or numerical convergence. Check those separately. Choose a tolerance
for the observable before comparing successive changes.

## 4. Select the ensemble solver before a blind test

Compare a range-separated hybrid (`CAM-B3LYP`) and a global hybrid
(`PBE0` or `B3LYP`) in the
Tamm-Dancoff approximation against correlated reference calculations on the
same `mVenus` geometries (`project-derived`, unexecuted). Check state
character and oscillator strengths. Check the `RI-TDA` gradients against finite
differences on tracked `mVenus` states.

[`model_eval.py`](../src/mlx_atomistic/qc/model_eval.py) evaluates a model
for a specific observable. A ground-state force comparison cannot validate
triplet transitions or couplings. Keep a quantum fallback for unvalidated
states and use external reference engines only for comparison.

Use separate ground, emitting and triplet ensembles via
[`ensemble_spectroscopy.py`](../src/mlx_atomistic/qc/ensemble_spectroscopy.py).
Select by error in observables and mutant differences, state identity,
convergence failures, wall time and memory. Use independent replicas,
decorrelated frames and block uncertainty estimates. Preserve sampling
weights when clustering.

## 5. Freeze the prediction protocol

Use `compute_isc_channel_rates` for
matched channels with a common initial state and bath parameters. Pair each
SOC with the signed final-minus-initial energy difference for the same states
and sum the rates. A vertical gap is only exploratory input to a model requiring
adiabatic energies. Test reverse intersystem crossing against competing
relaxation channels. Label assumed or fitted rates, sweep their uncertainty,
discriminate competing dark-state hypotheses by BIC, and keep calibration data
separate using [`prediction_protocol.py`](../src/mlx_atomistic/qc/prediction_protocol.py).
Freeze the SHA-256 source and geometry hashes, state mapping, charge selection,
method, parameters, measurement protocol and error budgets before revealing
held-out variant or illumination data. Invalidate the comparison when an input
changes. The known H148S response is a positive control.

`current-verified` The fingerprint covers every field of `ProtocolInputs`,
including the MM positions and charges, QM charge and spin, complete rate model,
calibration data and all holdout settings. A test changes each field in turn. The
held-out observation is the only new input after the freeze. Protocols frozen
before these fields were added cannot be verified. Freeze them again before the
held-out data are known.

`source` The geometry, method, rates and software revision are recorded as
declared. The prediction protocol does not independently verify that a
calculation used them. SAFIRe, Stokes-shift and dark-state comparisons
do not go through the frozen evaluation.
