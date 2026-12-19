import numpy as np

from mlx_atomistic.units import (
    BOLTZMANN_CONSTANT_KJ_MOL_K,
    COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
    DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    LJ_REDUCED_UNITS,
    LennardJonesReducedUnits,
    MDUnitSystem,
)


def test_default_lj_reduced_units_are_dimensionless():
    assert LJ_REDUCED_UNITS.length == 1.0
    assert LJ_REDUCED_UNITS.energy == 1.0
    assert LJ_REDUCED_UNITS.mass == 1.0
    assert LJ_REDUCED_UNITS.time == 1.0
    assert LJ_REDUCED_UNITS.force == 1.0
    assert LJ_REDUCED_UNITS.velocity == 1.0
    assert LJ_REDUCED_UNITS.temperature == 1.0


def test_lj_reduced_unit_conversions_round_trip():
    units = LennardJonesReducedUnits(sigma=3.4, epsilon=0.997, mass=39.948, boltzmann=1.0)

    assert units.to_reduced_length(6.8) == 2.0
    assert units.from_reduced_length(2.0) == 6.8
    assert units.to_reduced_energy(1.994) == 2.0
    assert units.from_reduced_energy(2.0) == 1.994
    assert units.to_reduced_temperature(1.994) == 2.0
    assert units.from_reduced_temperature(2.0) == 1.994
    np.testing.assert_allclose(units.time, 3.4 * np.sqrt(39.948 / 0.997))


def test_production_unit_constants_are_physical():
    units = MDUnitSystem()

    np.testing.assert_allclose(units.coulomb_constant, COULOMB_CONSTANT_KJ_MOL_ANGSTROM)
    np.testing.assert_allclose(
        COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        10.0 * 138.93545764438198,
    )
    np.testing.assert_allclose(units.boltzmann_constant, BOLTZMANN_CONSTANT_KJ_MOL_K)
    np.testing.assert_allclose(
        units.kinetic_energy_scale,
        DALTON_ANGSTROM2_PER_PS2_TO_KJ_PER_MOL,
    )
    np.testing.assert_allclose(units.force_to_acceleration_scale, 100.0)


def test_nanometer_unit_system_defaults_coulomb_constant_and_pressure_scale():
    import pytest

    from mlx_atomistic.prep.runner import _pressure_atm_to_internal
    from mlx_atomistic.units import (
        ATM_TO_KJ_PER_MOL_ANGSTROM3,
        ATM_TO_KJ_PER_MOL_NM3,
        COULOMB_CONSTANT_KJ_MOL_NM,
    )

    for coord_unit in ("nanometer", "nm"):
        units = MDUnitSystem.from_metadata(
            {
                "coordinates": coord_unit,
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
            }
        )
        np.testing.assert_allclose(units.coulomb_constant, COULOMB_CONSTANT_KJ_MOL_NM)
        np.testing.assert_allclose(units.coordinate_scale_to_angstrom, 10.0)
        np.testing.assert_allclose(units.kinetic_energy_scale, 1.0)
        np.testing.assert_allclose(units.force_to_acceleration_scale, 1.0)
        np.testing.assert_allclose(
            _pressure_atm_to_internal(2.0, units),
            2.0 * ATM_TO_KJ_PER_MOL_ANGSTROM3 * 1000.0,
        )
        np.testing.assert_allclose(
            _pressure_atm_to_internal(2.0, units),
            2.0 * ATM_TO_KJ_PER_MOL_NM3,
        )

    with pytest.raises(ValueError, match="angstrom units, not nanometer"):
        MDUnitSystem.from_metadata(
            {
                "coordinates": "nanometer",
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
                "coulomb_constant": COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            }
        )

    with pytest.raises(ValueError, match="nanometer units, not angstrom"):
        MDUnitSystem.from_metadata(
            {
                "coordinates": "angstrom",
                "mass": "dalton",
                "charge": "elementary_charge",
                "energy": "kilojoule_per_mole",
                "time": "picosecond",
                "temperature": "kelvin",
                "coulomb_constant": COULOMB_CONSTANT_KJ_MOL_NM,
            }
        )

    angstrom_units = MDUnitSystem()
    np.testing.assert_allclose(
        _pressure_atm_to_internal(1.5, angstrom_units),
        1.5 * ATM_TO_KJ_PER_MOL_ANGSTROM3,
    )


def test_pressure_targets_distinguish_standard_atmospheres_from_bars():
    from mlx_atomistic.prep.runner import _pressure_atm_to_internal
    from mlx_atomistic.units import BAR_TO_KJ_PER_MOL_ANGSTROM3

    avogadro = 6.02214076e23
    bar = 100_000 * 1e-30 * avogadro / 1000
    np.testing.assert_allclose(BAR_TO_KJ_PER_MOL_ANGSTROM3, bar, rtol=1e-14)
    for length, cubic_meters in (("angstrom", 1e-30), ("nm", 1e-27)):
        units = MDUnitSystem(coordinates=length)
        atm = 101_325 * cubic_meters * avogadro / 1000
        np.testing.assert_allclose(_pressure_atm_to_internal(1.0, units), atm, rtol=1e-14)
        np.testing.assert_allclose(
            _pressure_atm_to_internal(100_000 / 101_325, units),
            100_000 * cubic_meters * avogadro / 1000,
            rtol=1e-14,
        )
