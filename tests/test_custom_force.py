"""Tests for CustomForcePotential expression evaluation and force correctness."""

from math import pi

import numpy as np
import pytest

from mlx_atomistic.custom_force import (
    CustomForcePotential,
    evaluate_expression,
    parse_expression,
)
from mlx_atomistic.forcefields import (
    CustomForcePotential as ExportedCustomForcePotential,
)
from mlx_atomistic.forcefields import (
    HarmonicAnglePotential,
    HarmonicBondPotential,
)


def _finite_difference_forces(term, positions, *, epsilon=1e-4):
    positions = np.array(positions, dtype=np.float32)
    forces = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for axis in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, axis] += epsilon
            minus[atom, axis] -= epsilon
            e_plus = float(np.array(term.energy_forces(plus)[0]))
            e_minus = float(np.array(term.energy_forces(minus)[0]))
            forces[atom, axis] = -(e_plus - e_minus) / (2.0 * epsilon)
    return forces


def _assert_forces_match_fd(term, positions, *, atol=2e-3):
    _, forces = term.energy_forces(positions)
    fd_forces = _finite_difference_forces(term, positions)
    np.testing.assert_allclose(np.array(forces), fd_forces, atol=atol)


class TestExpressionParser:
    def test_simple_arithmetic(self):
        node = parse_expression("1.0 + 2.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(3.0, abs=1e-5)

    def test_multiply(self):
        node = parse_expression("3.0 * 2.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(6.0, abs=1e-5)

    def test_division(self):
        node = parse_expression("6.0 / 2.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(3.0, abs=1e-5)

    def test_power(self):
        node = parse_expression("2.0 ** 3.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(8.0, abs=1e-5)

    def test_variable(self):
        node = parse_expression("r")
        import mlx.core as mx

        result = evaluate_expression(node, {"r": mx.array(2.5, dtype=mx.float32)})
        assert float(result) == pytest.approx(2.5, abs=1e-5)

    def test_function_sin(self):
        node = parse_expression("sin(0.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(0.0, abs=1e-5)

    def test_function_cos(self):
        node = parse_expression("cos(0.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(1.0, abs=1e-5)

    def test_function_exp(self):
        node = parse_expression("exp(0.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(1.0, abs=1e-5)

    def test_function_log(self):
        node = parse_expression("log(1.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(0.0, abs=1e-5)

    def test_function_sqrt(self):
        node = parse_expression("sqrt(4.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(2.0, abs=1e-5)

    def test_function_abs(self):
        node = parse_expression("abs(-3.0)")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(3.0, abs=1e-5)

    def test_parentheses(self):
        node = parse_expression("(2.0 + 3.0) * 4.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(20.0, abs=1e-5)

    def test_negation(self):
        node = parse_expression("-1.0 + 3.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(2.0, abs=1e-5)

    def test_complex_expression(self):
        node = parse_expression("0.5 * k * (r - r0) ** 2")
        import mlx.core as mx

        env = {
            "k": mx.array([2.0, 3.0], dtype=mx.float32),
            "r": mx.array([1.5, 2.0], dtype=mx.float32),
            "r0": mx.array([1.0, 1.0], dtype=mx.float32),
        }
        result = evaluate_expression(node, env)
        expected = np.array(
            [0.5 * 2.0 * (1.5 - 1.0) ** 2, 0.5 * 3.0 * (2.0 - 1.0) ** 2],
            dtype=np.float32,
        )
        np.testing.assert_allclose(np.array(result), expected, atol=1e-5)

    def test_pi_constant(self):
        node = parse_expression("pi")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(pi, abs=1e-5)

    def test_operator_precedence(self):
        node = parse_expression("2.0 + 3.0 * 4.0")
        result = evaluate_expression(node, {})
        assert float(result) == pytest.approx(14.0, abs=1e-5)

    def test_undefined_variable_raises(self):
        node = parse_expression("undefined_var")
        with pytest.raises(ValueError, match="undefined variable"):
            evaluate_expression(node, {})

    def test_unsupported_token_raises(self):
        with pytest.raises(ValueError):
            parse_expression("@")


class TestCustomForceBondLike:
    def test_bond_like_expression_matches_harmonic_bond_energy(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [5.0], "r0": [1.0]},
            term_type="bond",
        )
        reference = HarmonicBondPotential([(0, 1)], k=5.0, length=1.0)
        e_custom, _ = custom.energy_forces(positions)
        e_ref, _ = reference.energy_forces(positions)
        assert float(np.array(e_custom)) == pytest.approx(
            float(np.array(e_ref)), abs=1e-4
        )

    def test_bond_like_forces_match_finite_difference(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.1, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [5.0], "r0": [1.0]},
            term_type="bond",
        )
        _assert_forces_match_fd(custom, positions)

    def test_bond_like_with_sin_expression_forces(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.3, 0.1]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="k * (1.0 - cos(r - r0))",
            parameters={"k": [3.0], "r0": [1.0]},
            term_type="bond",
        )
        _assert_forces_match_fd(custom, positions, atol=5e-3)

    def test_multiple_bonds(self):
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.1, 0.1, 0.0]], dtype=np.float32
        )
        custom = CustomForcePotential(
            indices=[(0, 1), (1, 2)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [4.0, 6.0], "r0": [1.0, 1.2]},
            term_type="bond",
        )
        _assert_forces_match_fd(custom, positions)

    def test_empty_indices_returns_zero(self):
        positions = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=np.empty((0, 2), dtype=np.int32),
            expression="0.5 * k * (r - r0) ** 2",
            parameters={},
            term_type="bond",
        )
        energy, forces = custom.energy_forces(positions)
        assert float(np.array(energy)) == pytest.approx(0.0, abs=1e-6)

    def test_morse_like_bond_expression(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.3, 0.2, 0.1]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="D * (1.0 - exp(-a * (r - r0))) ** 2",
            parameters={"D": [10.0], "a": [1.5], "r0": [1.0]},
            global_parameters={},
            term_type="bond",
        )
        _assert_forces_match_fd(custom, positions, atol=3e-2)

    def test_global_parameters_in_expression(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"r0": [1.0]},
            global_parameters={"k": 5.0},
            term_type="bond",
        )
        _assert_forces_match_fd(custom, positions)

    def test_lj_like_pair_expression(self):
        positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="4.0 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)",
            parameters={"epsilon": [0.1], "sigma": [1.0]},
            term_type="pair",
        )
        _assert_forces_match_fd(custom, positions, atol=5e-3)


class TestCustomForceAngleLike:
    def test_angle_like_expression_matches_harmonic_angle_energy(self):
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.2, 0.9, 0.0]], dtype=np.float32
        )
        custom = CustomForcePotential(
            indices=[(0, 1, 2)],
            expression="0.5 * k * (theta - theta0) ** 2",
            parameters={"k": [2.0], "theta0": [pi / 2.0]},
            term_type="angle",
        )
        reference = HarmonicAnglePotential([(0, 1, 2)], k=2.0, angle=pi / 2.0)
        e_custom, _ = custom.energy_forces(positions)
        e_ref, _ = reference.energy_forces(positions)
        assert float(np.array(e_custom)) == pytest.approx(
            float(np.array(e_ref)), abs=1e-3
        )

    def test_angle_like_forces_match_finite_difference(self):
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.2, 0.9, 0.0]], dtype=np.float32
        )
        custom = CustomForcePotential(
            indices=[(0, 1, 2)],
            expression="0.5 * k * (theta - theta0) ** 2",
            parameters={"k": [2.0], "theta0": [pi / 2.0]},
            term_type="angle",
        )
        _assert_forces_match_fd(custom, positions, atol=5e-3)

    def test_angle_with_cos_expression(self):
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 0.8, 0.1]], dtype=np.float32
        )
        custom = CustomForcePotential(
            indices=[(0, 1, 2)],
            expression="k * (1.0 + cos(theta - theta0))",
            parameters={"k": [1.5], "theta0": [pi]},
            term_type="angle",
        )
        _assert_forces_match_fd(custom, positions, atol=5e-3)


class TestCustomForceExport:
    def test_exported_from_package(self):
        assert ExportedCustomForcePotential is CustomForcePotential

    def test_exported_from_init(self):
        from mlx_atomistic import CustomForcePotential as InitCustom

        assert InitCustom is CustomForcePotential


class TestCustomForceValidation:
    def test_invalid_term_type_raises(self):
        with pytest.raises(ValueError, match="term_type"):
            CustomForcePotential(
                indices=[(0, 1)],
                expression="0.5 * k * (r - r0) ** 2",
                parameters={"k": [1.0], "r0": [1.0]},
                term_type="invalid",
            )

    def test_wrong_width_indices_raises(self):
        with pytest.raises(ValueError):
            CustomForcePotential(
                indices=[(0, 1, 2)],
                expression="0.5 * k * (r - r0) ** 2",
                parameters={"k": [1.0], "r0": [1.0]},
                term_type="bond",
            )

    def test_parameter_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            CustomForcePotential(
                indices=[(0, 1)],
                expression="0.5 * k * (r - r0) ** 2",
                parameters={"k": [1.0, 2.0], "r0": [1.0]},
                term_type="bond",
            )

    def test_forces_with_cell_minimum_image(self):
        from mlx_atomistic.core import Cell

        cell = Cell.orthorhombic([6.0, 6.0, 6.0])
        positions = np.array([[0.0, 0.0, 0.0], [5.5, 0.0, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [4.0], "r0": [1.0]},
            term_type="bond",
        )
        energy, forces = custom.energy_forces(positions, cell=cell)
        r_min_image = 0.5
        expected_energy = 0.5 * 4.0 * (r_min_image - 1.0) ** 2
        assert float(np.array(energy)) == pytest.approx(expected_energy, abs=1e-3)


class TestCustomForceNonbondedLike:
    def test_coulomb_like_pair(self):
        positions = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="c * q1 * q2 / r",
            parameters={"c": [1389.35], "q1": [1.0], "q2": [-1.0]},
            term_type="pair",
        )
        energy, forces = custom.energy_forces(positions)
        expected_energy = -1389.35 / 3.0
        expected_fx = 1389.35 / 9.0
        assert float(np.array(energy)) == pytest.approx(expected_energy, rel=1e-6)
        np.testing.assert_allclose(
            np.array(forces),
            np.array([[expected_fx, 0.0, 0.0], [-expected_fx, 0.0, 0.0]], dtype=np.float32),
            rtol=1e-6,
            atol=1e-4,
        )

    def test_soft_core_like_expression(self):
        positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.2, 0.1]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="epsilon * (sigma ** 6) / (r ** 6 + alpha * sigma ** 6)",
            parameters={"epsilon": [0.5], "sigma": [1.0], "alpha": [0.5]},
            term_type="pair",
        )
        _assert_forces_match_fd(custom, positions, atol=5e-3)


class TestCustomForceAutograd:
    def test_autograd_matches_exact_harmonic_bond_and_angle_forces(self):
        positions = np.array(
            [[0.0, 0.0, 0.0], [1.2, 0.15, -0.05], [1.3, 1.05, 0.2]],
            dtype=np.float32,
        )
        bond_custom = CustomForcePotential(
            indices=[(0, 1), (1, 2)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [5.0, 8.0], "r0": [1.0, 1.1]},
            term_type="bond",
        )
        bond_ref = HarmonicBondPotential([(0, 1), (1, 2)], k=[5.0, 8.0], length=[1.0, 1.1])
        e_c, f_c = bond_custom.energy_forces(positions)
        e_r, f_r = bond_ref.energy_forces(positions)
        np.testing.assert_allclose(np.array(e_c), np.array(e_r), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.array(f_c), np.array(f_r), rtol=1e-5, atol=1e-5)

        angle_custom = CustomForcePotential(
            indices=[(0, 1, 2)],
            expression="0.5 * k * (theta - theta0) ** 2",
            parameters={"k": [3.5], "theta0": [pi / 2.0]},
            term_type="angle",
        )
        angle_ref = HarmonicAnglePotential([(0, 1, 2)], k=[3.5], angle=[pi / 2.0])
        ae_c, af_c = angle_custom.energy_forces(positions)
        ae_r, af_r = angle_ref.energy_forces(positions)
        np.testing.assert_allclose(np.array(ae_c), np.array(ae_r), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.array(af_c), np.array(af_r), rtol=1e-5, atol=1e-5)

    def test_autograd_handles_anisotropic_displacement_components(self):
        positions = np.array([[0.1, 0.2, 0.3], [1.1, 0.7, -0.2]], dtype=np.float32)
        custom = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * (kx * rx ** 2 + ky * ry ** 2 + kz * rz ** 2)",
            parameters={"kx": [2.0], "ky": [4.0], "kz": [6.0]},
            term_type="bond",
        )
        energy, forces = custom.energy_forces(positions)
        disp = positions[0] - positions[1]
        expected_energy = 0.5 * (2.0 * disp[0] ** 2 + 4.0 * disp[1] ** 2 + 6.0 * disp[2] ** 2)
        expected_f0 = -np.array([2.0 * disp[0], 4.0 * disp[1], 6.0 * disp[2]], dtype=np.float32)
        np.testing.assert_allclose(float(np.array(energy)), expected_energy, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            np.array(forces),
            np.stack([expected_f0, -expected_f0], axis=0),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_autograd_active_slice_leaves_spectator_atoms_zero(self):
        rng = np.random.default_rng(11)
        positions = rng.uniform(0.0, 10.0, size=(2000, 3)).astype(np.float32)
        positions[10] = [1.0, 1.0, 1.0]
        positions[1500] = [2.4, 1.0, 1.0]
        custom = CustomForcePotential(
            indices=[(10, 1500)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [10.0], "r0": [1.0]},
            term_type="bond",
        )
        energy, forces = custom.energy_forces(positions)
        forces_np = np.array(forces)
        assert float(np.array(energy)) == pytest.approx(0.5 * 10.0 * 0.4 * 0.4, abs=1e-5)
        np.testing.assert_allclose(forces_np[10], [4.0, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(forces_np[1500], [-4.0, 0.0, 0.0], atol=1e-5)
        mask = np.ones(2000, dtype=bool)
        mask[[10, 1500]] = False
        np.testing.assert_array_equal(forces_np[mask], 0.0)

    def test_finite_difference_fallback_and_parameter_grad(self):
        import mlx.core as mx

        positions = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]], dtype=np.float32)
        auto_term = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [5.0], "r0": [1.0]},
            term_type="bond",
            use_autograd=True,
        )
        fd_term = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * k * (r - r0) ** 2",
            parameters={"k": [5.0], "r0": [1.0]},
            term_type="bond",
            use_autograd=False,
        )
        _, f_auto = auto_term.energy_forces(positions)
        _, f_fd = fd_term.energy_forces(positions)
        np.testing.assert_allclose(np.array(f_auto), np.array(f_fd), atol=2e-3)

        def param_loss(k):
            term = CustomForcePotential(
                indices=[(0, 1)],
                expression="0.5 * k * (r - r0) ** 2",
                parameters={"k": k, "r0": [1.0]},
                term_type="bond",
            )
            return term.potential_energy(positions)

        grad_k = mx.grad(param_loss)(mx.array([5.0], dtype=mx.float32))
        np.testing.assert_allclose(np.asarray(grad_k), [0.5 * 0.25 * 0.25], atol=1e-5)

    def test_unary_minus_power_precedence_analytical(self):
        import mlx.core as mx

        env = {"r": mx.array(2.5, dtype=mx.float32)}
        assert float(evaluate_expression(parse_expression("-r**2"), env)) == pytest.approx(
            -6.25, abs=1e-6
        )
        assert float(evaluate_expression(parse_expression("+r**2"), env)) == pytest.approx(
            6.25, abs=1e-6
        )
        assert float(evaluate_expression(parse_expression("(-r)**2"), env)) == pytest.approx(
            6.25, abs=1e-6
        )
        assert float(evaluate_expression(parse_expression("2**-3"), {})) == pytest.approx(
            0.125, abs=1e-7
        )
        assert float(evaluate_expression(parse_expression("2**+3"), {})) == pytest.approx(
            8.0, abs=1e-6
        )
        assert float(evaluate_expression(parse_expression("2**-3**2"), {})) == pytest.approx(
            2.0 ** (-9), abs=1e-7
        )
        assert float(evaluate_expression(parse_expression("-2**-3"), {})) == pytest.approx(
            -0.125, abs=1e-7
        )
        assert float(evaluate_expression(parse_expression("2**3**2"), {})) == pytest.approx(
            512.0, abs=1e-5
        )

        # Analytical value and derivative check for exp(-(r - 1.0)**2) at r = 1.5.
        positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32)
        expected_e = float(np.exp(-0.25))
        term = CustomForcePotential(
            indices=[(0, 1)],
            expression="exp(-(r - 1.0)**2)",
            term_type="bond",
        )
        energy, forces = term.energy_forces(positions)
        assert float(np.array(energy)) == pytest.approx(expected_e, rel=1e-6, abs=1e-6)
        np.testing.assert_allclose(
            np.array(forces),
            np.array([[-expected_e, 0.0, 0.0], [expected_e, 0.0, 0.0]], dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )

    @pytest.mark.parametrize(
        ("expr", "expected"),
        [
            ("1e-5", 1e-5),
            ("2.5E+3", 2500.0),
            ("1e4", 10000.0),
            (".5e-2", 0.005),
            ("1.e-3", 0.001),
            ("1.5e-2 + 2.5e-2", 0.04),
        ],
    )
    def test_scientific_notation_tokens(self, expr, expected):
        value = float(evaluate_expression(parse_expression(expr), {}))
        assert value == pytest.approx(expected, rel=1e-6, abs=1e-10)

    def test_standalone_e_identifier_and_malformed_exponents(self):
        import mlx.core as mx

        env = {"e": mx.array(np.e, dtype=mx.float32)}
        assert float(evaluate_expression(parse_expression("2*e - 1"), env)) == pytest.approx(
            2.0 * np.e - 1.0, rel=1e-6
        )
        assert float(evaluate_expression(parse_expression("e + 1"), env)) == pytest.approx(
            np.e + 1.0, rel=1e-6
        )
        for bad in ("1e", "1e+", "1e-", "2.5E", ".5e-", "1.e", "."):
            with pytest.raises(ValueError):
                parse_expression(bad)

    @pytest.mark.parametrize("term_type", ["bond", "pair"])
    @pytest.mark.parametrize(
        ("expression", "params"),
        [
            (
                "0.5 * (kx * rx ** 2 + ky * ry ** 2 + kz * rz ** 2)",
                {"kx": [2.0], "ky": [4.0], "kz": [6.0]},
            ),
            (
                "rx * exp(-r ** 2) + 0.5 * ry / r + 0.25 * kz * rz ** 2",
                {"kz": [3.0]},
            ),
        ],
    )
    def test_cartesian_forces_without_autograd_match_autograd(
        self, term_type, expression, params
    ):
        positions = np.array([[0.1, 0.2, 0.3], [1.2, 0.7, -0.25]], dtype=np.float32)
        auto_term = CustomForcePotential(
            indices=[(0, 1)],
            expression=expression,
            parameters=params,
            term_type=term_type,
            use_autograd=True,
        )
        fd_term = CustomForcePotential(
            indices=[(0, 1)],
            expression=expression,
            parameters=params,
            term_type=term_type,
            use_autograd=False,
        )
        e_auto, f_auto = auto_term.energy_forces(positions)
        e_fd, f_fd = fd_term.energy_forces(positions)
        assert float(np.array(e_fd)) == pytest.approx(float(np.array(e_auto)), abs=1e-6)
        np.testing.assert_allclose(np.array(f_fd), np.array(f_auto), rtol=2e-3, atol=2e-3)

    def test_fd_forces_preserve_shadowed_vars_and_pbc(self):
        from mlx_atomistic.core import Cell

        positions = np.array([[0.1, 0.2, 0.3], [1.2, 0.7, -0.25]], dtype=np.float32)
        cases = [
            ("rx * rz", {}, {"rz": 2.0}),
            ("r * rx", {"r": [5.0]}, {}),
            ("2.0 * r", {}, {"r": 3.0}),
        ]
        for expression, params, globals_ in cases:
            auto_term = CustomForcePotential(
                indices=[(0, 1)],
                expression=expression,
                parameters=params,
                global_parameters=globals_,
                term_type="bond",
                use_autograd=True,
            )
            fd_term = CustomForcePotential(
                indices=[(0, 1)],
                expression=expression,
                parameters=params,
                global_parameters=globals_,
                term_type="bond",
                use_autograd=False,
            )
            e_auto, f_auto = auto_term.energy_forces(positions)
            e_fd, f_fd = fd_term.energy_forces(positions)
            assert float(np.array(e_fd)) == pytest.approx(float(np.array(e_auto)), abs=1e-6)
            np.testing.assert_allclose(np.array(f_fd), np.array(f_auto), rtol=2e-3, atol=2e-3)

        cell = Cell.orthorhombic([6.0, 6.0, 6.0])
        pbc_positions = np.array([[0.1, 0.2, 0.3], [5.8, 0.5, 5.9]], dtype=np.float32)
        pbc_auto = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * rx ** 2 + ry * r + 0.25 * rz ** 2",
            term_type="pair",
            use_autograd=True,
        )
        pbc_fd = CustomForcePotential(
            indices=[(0, 1)],
            expression="0.5 * rx ** 2 + ry * r + 0.25 * rz ** 2",
            term_type="pair",
            use_autograd=False,
        )
        e_pbc_auto, f_pbc_auto = pbc_auto.energy_forces(pbc_positions, cell=cell)
        e_pbc_fd, f_pbc_fd = pbc_fd.energy_forces(pbc_positions, cell=cell)
        assert float(np.array(e_pbc_fd)) == pytest.approx(float(np.array(e_pbc_auto)), abs=1e-6)
        np.testing.assert_allclose(
            np.array(f_pbc_fd), np.array(f_pbc_auto), rtol=2e-3, atol=2e-3
        )
