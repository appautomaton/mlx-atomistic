# Quantum Chemistry Test Fixtures

## `h2o_sto3g_ri.npz`

Committed float64 integral and reference-energy fixture for a single water
molecule in STO-3G with the `def2-svp-ri` auxiliary basis (`n_ao = 7`,
`n_aux = 46`, `n_electrons = 10`, uncompressed size 12.8 KB).

- **Evidence status**: `historical-frozen` (source-bound PySCF `2.15.1` outputs)
- **Geometry (Angstrom)**:
  - `O  0.000  0.000  0.000`
  - `H  0.000 -0.757  0.587`
  - `H  0.000  0.757  0.587`
- **Stored arrays**:
  - `source_engine` (`"pyscf"`), `source_version` (`"2.15.1"`)
  - `atomic_numbers`, `positions_bohr`
  - `overlap`, `kinetic`, `nuclear`, `b_tensor` (all float64)
  - `ref_e_nuc`, `ref_e_rhf`, `ref_e_mp2_corr`, `ref_e_mp2_os`, `ref_e_mp2_ss`
  - `ref_e_mp2_fc_corr`, `ref_e_mp2_fc_os`, `ref_e_mp2_fc_ss`, `ref_n_frozen_fc`

### Regeneration Recipe

Run from the repository root through the configured reference environment:

```bash
python3 scripts/run_ref.py -c '
import numpy as np, pyscf
from pyscf import df, gto, mp, scf
from mlx_atomistic.qc import build_ri_b_tensor

atoms = [("O", (0.0, 0.0, 0.0)), ("H", (0.0, -0.757, 0.587)), ("H", (0.0, 0.757, 0.587))]
mol = gto.M(atom=atoms, basis="sto-3g", unit="Angstrom", verbose=0)
mf = scf.RHF(mol).density_fit(auxbasis="def2-svp-ri")
mf.conv_tol = 1e-13
mf.conv_tol_grad = 1e-10
mf.kernel()
mp_ae = mp.MP2(mf).density_fit(auxbasis="def2-svp-ri")
mp_ae.kernel()
mp_fc = mp.MP2(mf).density_fit(auxbasis="def2-svp-ri").set_frozen()
mp_fc.kernel()
aux = df.addons.make_auxmol(mol, auxbasis="def2-svp-ri")
b = build_ri_b_tensor(
    aux.intor("int2c2e"),
    df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1").transpose(2, 0, 1),
)
np.savez(
    "tests/fixtures/qc/h2o_sto3g_ri.npz",
    source_engine="pyscf",
    source_version=pyscf.__version__,
    atomic_numbers=np.array([mol.atom_charge(i) for i in range(mol.natm)], dtype=np.int64),
    positions_bohr=mol.atom_coords(unit="Bohr"),
    overlap=mol.intor("int1e_ovlp"),
    kinetic=mol.intor("int1e_kin"),
    nuclear=mol.intor("int1e_nuc"),
    b_tensor=b,
    ref_e_nuc=float(mol.energy_nuc()),
    ref_e_rhf=float(mf.e_tot),
    ref_e_mp2_corr=float(mp_ae.e_corr),
    ref_e_mp2_os=float(mp_ae.e_corr_os),
    ref_e_mp2_ss=float(mp_ae.e_corr_ss),
    ref_e_mp2_fc_corr=float(mp_fc.e_corr),
    ref_e_mp2_fc_os=float(mp_fc.e_corr_os),
    ref_e_mp2_fc_ss=float(mp_fc.e_corr_ss),
    ref_n_frozen_fc=int(mp_fc.frozen),
)
'
```

## `mvenus_q0_7pnn.json`

Structure record of the mVenus chromophore region Q0: residue `CR2` A66 of PDB
entry [7PNN](https://doi.org/10.2210/pdb7PNN/pdb) (Y. Bloch and S. N. Savvides)
with one link hydrogen at each peptide cut (31 atoms, charge -1, singlet, 136
electrons). It holds inputs only and no reference energy. PDB data files are
[CC0 1.0](https://www.wwpdb.org/about/usage-policies).

- **Coordinates**: `source`. The 29 atoms are deposited positions in their
  original order, with serial numbers and names. The cleaned input of the MD
  preparation has the same coordinates under slightly different names. The
  hydrogens come from the refined model at ideal bond lengths, so they are not
  measured positions.
- **Link hydrogens**: `project-derived`. They replace `LEU` A65 `C` and `LEU`
  A67 `N`, on the cut bond at 1.01 Angstrom from nitrogen and 1.09 Angstrom from
  carbon, the rule of `extract_nested_qm_regions`. `strip_covalent_active_region`
  scales the bond instead and gives other positions.
- **Boundary groups**: the caps leave `CA1-NH2` and `CA3-CHO` where the protein
  has two amides. That is fine for comparing codes. Excited states of this amine
  and aldehyde would not belong to the protein.
- **Phenolate**: `project-derived` hypothesis. The deposited model has a phenol
  (C-O 1.363 Angstrom). Its hydrogen is removed and nothing is relaxed, so the
  geometry serves to compare codes and not to predict spectra or forces.
- **Environment**: none. The MM charges of the MD system go with its minimized
  coordinates, and earlier Q0 energies came from an MD snapshot. Neither matches
  this geometry.
- **Frozen core**: 19 orbitals, for later correlated or excited-state
  comparisons. The all-electron RHF energy does not use them.

Compare the setup with PySCF: counts, charge and spin, atom order and positions,
every basis function, and the nuclear repulsion.

```bash
uv run python scripts/prepare_mvenus_q0_reference.py compare
```

Adding `--solve` runs density-fitted RHF/def2-SVP with `def2-svp-jkfit` in both
codes. The three-index tensor of Q0 takes 1.4 GB and this package holds several
copies, so allow about 6 GB (estimated from a 27-atom fragment). That run has not
been done yet. The solver route is tested on water. Total energies must agree
within 1e-8 Hartree and occupied orbital energies within 1e-6. Neither code
checks whether its SCF solution is stable.

Keep the result of a solved comparison, check it later, or run only this package
against PySCF energies that were stored before:

```bash
uv run python scripts/prepare_mvenus_q0_reference.py compare --solve --output evidence.json
uv run python scripts/prepare_mvenus_q0_reference.py verify evidence.json
uv run python scripts/prepare_mvenus_q0_reference.py compare --solve \
  --reuse evidence.json --output newer.json
```

The file holds the structure, the energies of both codes, convergence, versions,
settings, and signed and absolute differences in Hartree (`mlx_atomistic` minus
PySCF). `verify` refuses incomplete or edited files and files for another
structure, method, setting or version of the code in `mlx_atomistic/qc`. PySCF
energies stay reusable while the atoms, charge, spin, basis sets and PySCF
settings are the same, also after a code change. Exit code 1 means that the codes
disagree, and 2 that something was refused. The checksum finds accidental edits
only, and a new NumPy or SciPy version does not make a file stale.

Regenerate the record from the two source files, whose SHA-256 the script checks.
They are local inputs of the primary checkout, so pass full paths from a managed
worktree. The opt-in `--run-data` test finds them through
`MLX_ATOMISTIC_MVENUS_INPUTS`.

```bash
uv run python scripts/prepare_mvenus_q0_reference.py prepare \
  --deposited results/mvenus/inputs/7PNN.pdb \
  --clean results/mvenus/inputs/7PNN_clean_anionic.pdb \
  --output tests/fixtures/qc/mvenus_q0_7pnn.json
```

## `water_rhf_comparison.json`

Evidence file of the same comparison for a water molecule, with energies from
PySCF 2.15.1. The default tests reuse these PySCF energies to check this package
without PySCF. The `mlx_atomistic` values are those of the day it was written, so
`verify --structure` with the file itself calls it stale after any change of the
quantum chemistry code. The `--run-reference` tests repeat the PySCF run.
