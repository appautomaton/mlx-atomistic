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
