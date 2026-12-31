# DPA-4.5 reference values

Energies, forces and virials from the official implementation in FP64 on the CPU. The files hold
inputs and results only. They contain no weights.

| File | Network | SHA-256 |
| --- | --- | --- |
| `plus.json` | DPA-4.5-Plus, checkpoint SHA-256 inside the file | `ca9f13fd9c4e7cdd72d724c132f03648e6a2d6afefafaa95de1a7000273f459c` |
| `synthetic.json` | random weights of `tests/helpers/dpa4_synthetic.py`, weight digest inside the file | `42e4806c6671d40b1bb17449553a12c15c06763125006b9c3e6cdf1c2ab9a1d4` |

- Source: [deepmd-kit](https://github.com/deepmodeling/deepmd-kit) at
  `ff78ea25652927d55a888ba6c433073aba02a125`, LGPL-3.0. The package was built from this commit
  without TensorFlow and without the compiled PyTorch operators.
- Environment: Python 3.13.18, PyTorch 2.15.0, NumPy 2.6.0, ASE 3.30.0.
- Both files were recorded once, on 31 December 2026. A second run gave identical bytes on the
  same machine. This project does not install PyTorch, so it keeps no script that makes them.
- Energies are in eV, forces in eV/Angstrom, and virials in eV. The virial is minus the energy
  derivative for a strain. Its first index belongs to the displacement and its second index to
  the gradient. Upstream stores the transposed matrix.
- The parameters are the FP32 values of the checkpoint, evaluated in FP64.

| Case | Structure | Task in `plus.json` | Charge, multiplicity |
| --- | --- | --- | --- |
| `acetamide` | distorted molecule, 9 atoms | OMol25 | 0, 1 |
| `formate` | distorted anion, 4 atoms | OMol25 | -1, 1 |
| `triplet_oxygen` | O2 | OMol25 | 0, 3 |
| `mgo` | strained and distorted cubic cell, 8 atoms | Omat24 | 0, 1 |
| `mgo_oc22` | the same cell | OC22 | 0, 1 |
| `si_primitive` | distorted primitive cell, 2 atoms | Omat24 | 0, 1 |

`synthetic.json` has no `mgo_oc22`. Its tasks are named `molecules` and `crystals`.
