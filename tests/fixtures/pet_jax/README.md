# PET reference values

Upstream energies, forces, and stresses for `pet-mad-xs-v1.6.0`, used by the PET gates.

| File | Upstream path | SHA-256 |
| --- | --- | --- |
| `test_mini.xyz` | `tests/assets/test_mini.xyz` | `36686c1098b907c1bbef3129fda1e385ad2bdcde943c9949f49820d0d0ec2732` |
| `test_mini_pet-mad-xs-v1.6.npz` | `tests/assets/predictions/test_mini_pet-mad-xs-v1.6.npz` | `29296b794c0b1c7cf5feba14625f307c647c8bdb662c365b48499a01aae9f7b4` |
| `LICENSE` | `LICENSE` | `39036da02e0d1e1079c99f56af56a4d06e82c73c92210525627fc446e2b5030d` |

- Source: `lab-cosmo/pet-jax`, commit `6056947ac89b4d578e311fa766c48a281ad0b4ce`, MIT license.
- The upstream script `tests/generate_references.py` made the values with `metatrain` in FP64.
  The files are unchanged copies.
- 12 structures with 284 atoms. Energies are in eV, forces in eV/Angstrom, and stresses in
  eV/Angstrom^3. The stress of a structure that is not periodic along all axes is a zero
  placeholder.
