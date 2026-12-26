# MADBench-2 bulk test data

`source` Cesare Malosso et al., [High-quality, high-information datasets
for universal atomistic machine learning](https://doi.org/10.24435/materialscloud:6c-v6),
Materials Cloud, 18 December 2026. The data are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors
reserve MADBench-2 for evaluation. Do not train on these records.

`bulk.extxyz` contains six unmodified records from
[`mad-2.0-r2scan-madbench.xyz.gz`](https://archive.materialscloud.org/records/v2cas-xh553)
in the order below. The only changes are selection and ordering.
The compressed archive has SHA-256
`f04fa298fa7ca4ac4f9cf784789578cf54a558fd9b27ce0ba9e74692a0af181f`.

For each of `matpes` and `omat24`, take the first three fully periodic cells
with 2 to 8 atoms and stress, sorted by the SHA-256 of the UTF-8 string
`mlx-atomistic/MADBench-2/{subset}/{frame_id}` without a trailing newline.
The zero-based source positions are 665, 969, 460, 2888, 2172 and 2933.

The two atomization energies in eV use the same bulk r²SCAN calculation.
`atomization_energy` subtracts non-spin-polarized isolated atoms.
`atomization_energy_sp` subtracts the spin-polarized atoms from the source
record's `r2scan-free-atom-energies.json`. Their difference isolates the
reference conversion from the model's prediction error. Positions and
lattice vectors are in Å, forces in eV/Å and stresses in eV/Å³.
