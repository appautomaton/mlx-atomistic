"""Tests for split-term ligand-scoped alchemical PME and Beutler soft-core LJ."""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

from mlx_atomistic.core import Cell
from mlx_atomistic.enhanced_sampling.alchemical import (
    AlchemicalLigandPotential,
    AlchemicalState,
    build_alchemical_force_terms,
)
from mlx_atomistic.force_evaluation import (
    _energy_forces_by_term,
    _energy_forces_from_terms,
    _named_force_terms,
)
from mlx_atomistic.force_runtime import _PreparedForcePipeline
from mlx_atomistic.forcefields import (
    HarmonicBondPotential,
    NonbondedPotential,
    SoftCoreNonbondedPotential,
)
from mlx_atomistic.md import (
    analytic_configurational_virial_tensor,
    finite_difference_configurational_virial_oracle,
)
from mlx_atomistic.neighbors import NeighborListManager
from mlx_atomistic.nonbonded import molecularly_strained_positions
from mlx_atomistic.pme import PMEConfig
from mlx_atomistic.topology import Topology
from mlx_atomistic.units import COULOMB_CONSTANT_KJ_MOL_ANGSTROM

_BEUTLER_CNB_EXPR = (
    "4*lam*sqrt(eps1*eps2)*("
    "1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)^2"
    " - 1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)"
    ")"
)
_BEUTLER_CNB_ANN_EXPR = (
    "max(isL1,isL2)*4*lam*sqrt(eps1*eps2)*("
    "1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)^2"
    " - 1/((r/(0.5*(sig1+sig2)))^6 + alpha*(1-lam)^2)"
    ")"
)
_BEUTLER_BOND_EXPR = (
    "4*lam*eps*("
    "1/((r/sig)^6 + alpha*(1-lam)^2)^2"
    " - 1/((r/sig)^6 + alpha*(1-lam)^2)"
    ")"
)


def _make_solvated_ligand_fixture(
    *,
    charged_ligand: bool = False,
    use_dispersion_correction: bool = True,
    lj_shift: bool = False,
    switch_distance: float | None = None,
    use_explicit_exceptions: bool = True,
    n_waters: int = 10,
) -> dict[str, object]:
    """Build a deterministic 8-atom solute in TIP3P water inside a 20 A periodic box.

    The 8-atom ligand is a slightly puckered 6-membered ring (atoms 0..5) with
    two para substituents (atom 6 bonded to 0, atom 7 bonded to 3). It has 1-2
    and 1-3 exclusions, 1-4 exceptions, and three 1-5+ non-excluded pairs
    ((3, 6), (0, 7), (6, 7)).
    """

    box_length = 20.0
    cutoff = 8.0
    cell = Cell([box_length, box_length, box_length])
    pme_config = PMEConfig(
        mesh_shape=(40, 40, 40),
        alpha=0.35,
        real_cutoff=cutoff,
        assignment_order=5,
    )

    center = np.asarray([10.0, 10.0, 10.0], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring_r = 1.40
    lig_coords = []
    for k, ang in enumerate(angles):
        z_pucker = 0.08 * (1.0 if k % 2 == 0 else -1.0)
        lig_coords.append(
            center + np.asarray([ring_r * np.cos(ang), ring_r * np.sin(ang), z_pucker])
        )
    lig_coords.append(center + np.asarray([ring_r + 1.45, 0.12, 0.18]))
    lig_coords.append(center + np.asarray([-(ring_r + 1.45), -0.15, -0.22]))

    lig_sigma = [3.40, 3.35, 3.38, 3.42, 3.36, 3.39, 3.15, 3.22]
    lig_eps = [0.36, 0.34, 0.35, 0.38, 0.33, 0.37, 0.45, 0.42]
    if charged_ligand:
        # Net charge = +1.0 e on the ligand.
        lig_charges = [0.30, -0.10, 0.15, 0.25, -0.12, 0.08, 0.24, 0.20]
    else:
        # Net charge = 0.0 e on the ligand.
        lig_charges = [0.22, -0.18, 0.14, -0.20, 0.16, -0.12, -0.24, 0.22]

    lig_bonds = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),
        (0, 6),
        (3, 7),
    ]
    lig_13 = [
        (0, 2),
        (1, 3),
        (2, 4),
        (3, 5),
        (0, 4),
        (1, 5),
        (1, 6),
        (5, 6),
        (2, 7),
        (4, 7),
    ]
    lig_14 = [
        (0, 3),
        (1, 4),
        (2, 5),
        (2, 6),
        (4, 6),
        (1, 7),
        (5, 7),
    ]

    coords = list(lig_coords)
    sigmas = list(lig_sigma)
    epsilons = list(lig_eps)
    charges = list(lig_charges)
    bonds = list(lig_bonds)
    exclusions = list(lig_bonds) + list(lig_13)
    molecule_ids = [0] * 8
    masses = [12.011] * 6 + [14.007, 15.999]

    # Place waters deterministically on a 3D lattice away from the solute center.
    grid_vals = [2.2, 6.2, 13.8, 17.8]
    water_sites: list[np.ndarray] = []
    for gx in grid_vals:
        for gy in grid_vals:
            for gz in grid_vals:
                pt = np.asarray([gx, gy, gz], dtype=np.float64)
                if np.linalg.norm(pt - center) > 5.0:
                    water_sites.append(pt)
    rng = np.random.default_rng(2026)
    selected_sites = water_sites[:n_waters]
    oh_len = 0.9572
    hoh_half = np.deg2rad(104.52 * 0.5)

    next_mol = 1
    for site_idx, origin in enumerate(selected_sites):
        jitter = rng.uniform(-0.35, 0.35, size=3)
        o_pos = origin + jitter
        phi = 0.43 * site_idx
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        h1_rel = np.asarray([oh_len * np.sin(hoh_half), oh_len * np.cos(hoh_half), 0.0])
        h2_rel = np.asarray([-oh_len * np.sin(hoh_half), oh_len * np.cos(hoh_half), 0.0])
        rot = np.asarray([[c_phi, -s_phi, 0.0], [s_phi, c_phi, 0.0], [0.0, 0.0, 1.0]])
        h1_pos = o_pos + rot @ h1_rel
        h2_pos = o_pos + rot @ h2_rel

        o_idx = len(coords)
        h1_idx = o_idx + 1
        h2_idx = o_idx + 2
        coords.extend([o_pos, h1_pos, h2_pos])
        sigmas.extend([3.15061, 1.0, 1.0])
        epsilons.extend([0.6364, 0.0, 0.0])
        charges.extend([-0.834, 0.417, 0.417])
        bonds.extend([(o_idx, h1_idx), (o_idx, h2_idx)])
        exclusions.extend([(o_idx, h1_idx), (o_idx, h2_idx), (h1_idx, h2_idx)])
        molecule_ids.extend([next_mol, next_mol, next_mol])
        masses.extend([15.999, 1.008, 1.008])
        next_mol += 1

    if charged_ligand:
        # Neutralizing Cl- counterion in the environment.
        cl_pos = np.asarray([2.0, 10.0, 18.0], dtype=np.float64)
        coords.append(cl_pos)
        sigmas.append(4.40)
        epsilons.append(0.4184)
        charges.append(-1.0)
        molecule_ids.append(next_mol)
        masses.append(35.45)

    n_atoms = len(coords)
    positions_np = np.asarray(coords, dtype=np.float32)
    sigma_np = np.asarray(sigmas, dtype=np.float32)
    eps_np = np.asarray(epsilons, dtype=np.float32)
    charges_np = np.asarray(charges, dtype=np.float32)

    lj_14_scale = 0.5
    coul_14_scale = 1.0 / 1.2
    if use_explicit_exceptions:
        exc_pairs = list(lig_14)
        exc_q = [coul_14_scale * float(charges_np[i]) * float(charges_np[j]) for i, j in lig_14]
        exc_sig = [0.5 * (float(sigma_np[i]) + float(sigma_np[j])) for i, j in lig_14]
        exc_eps = [
            lj_14_scale * float(np.sqrt(float(eps_np[i]) * float(eps_np[j]))) for i, j in lig_14
        ]
        topology = Topology.from_sequences(
            n_atoms=n_atoms,
            bonds=bonds,
            exclusions=exclusions,
            nonbonded_exception_pairs=exc_pairs,
        )
        nonbonded = NonbondedPotential(
            sigma=sigma_np,
            epsilon=eps_np,
            charges=charges_np,
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=cutoff,
            lj_shift=lj_shift,
            switch_distance=switch_distance,
            electrostatics="pme",
            pme_config=pme_config,
            topology=topology,
            exception_pairs=exc_pairs,
            exception_charge_products=exc_q,
            exception_sigma=exc_sig,
            exception_epsilon=exc_eps,
            use_dispersion_correction=use_dispersion_correction,
        )
    else:
        topology = Topology.from_sequences(
            n_atoms=n_atoms,
            bonds=bonds,
            exclusions=exclusions,
            one_four_pairs=lig_14,
        )
        nonbonded = NonbondedPotential(
            sigma=sigma_np,
            epsilon=eps_np,
            charges=charges_np,
            coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
            cutoff=cutoff,
            lj_shift=lj_shift,
            switch_distance=switch_distance,
            electrostatics="pme",
            pme_config=pme_config,
            topology=topology,
            lj_one_four_scale=lj_14_scale,
            coulomb_one_four_scale=coul_14_scale,
            use_dispersion_correction=use_dispersion_correction,
        )

    return {
        "positions": mx.array(positions_np, dtype=mx.float32),
        "positions_np": positions_np,
        "sigma_np": sigma_np,
        "eps_np": eps_np,
        "charges_np": charges_np,
        "cell": cell,
        "pme_config": pme_config,
        "cutoff": cutoff,
        "nonbonded": nonbonded,
        "topology": topology,
        "alchemical_atoms": tuple(range(8)),
        "exclusions": exclusions,
        "lig_14": lig_14,
        "lj_14_scale": lj_14_scale,
        "coul_14_scale": coul_14_scale,
        "molecule_ids": np.asarray(molecule_ids, dtype=np.int32),
        "masses": mx.array(np.asarray(masses, dtype=np.float32), dtype=mx.float32),
    }


def _eval_terms(terms, positions: mx.array, cell: Cell) -> tuple[float, np.ndarray]:
    energy, forces, _ = _energy_forces_by_term(
        positions,
        _named_force_terms(terms),
        cell=cell,
        pairs=None,
    )
    mx.eval(energy, forces)
    return float(np.asarray(energy)), np.asarray(forces, dtype=np.float64)


def _central_fd_forces(
    eval_energy_fn,
    positions_np: np.ndarray,
    atom_indices: list[int],
    step: float = 2.0e-3,
) -> np.ndarray:
    fd = np.zeros((len(atom_indices), 3), dtype=np.float64)
    for row, atom in enumerate(atom_indices):
        for axis in range(3):
            pos_plus = positions_np.copy()
            pos_minus = positions_np.copy()
            pos_plus[atom, axis] += step
            pos_minus[atom, axis] -= step
            e_plus = eval_energy_fn(mx.array(pos_plus, dtype=mx.float32))
            e_minus = eval_energy_fn(mx.array(pos_minus, dtype=mx.float32))
            fd[row, axis] = -(e_plus - e_minus) / (2.0 * step)
    return fd


def test_alchemical_state_validation():
    default_state = AlchemicalState()
    assert default_state.lambda_electrostatics == 1.0
    assert default_state.lambda_lj == 1.0
    assert default_state.lambda_restraints == 1.0
    assert type(default_state.lambda_lj) is float

    zero_state = AlchemicalState(0, 0, 0)
    assert zero_state == AlchemicalState(0.0, 0.0, 0.0)
    assert type(zero_state.lambda_electrostatics) is float

    for field_name in ("lambda_electrostatics", "lambda_lj", "lambda_restraints"):
        for bad in (True, False, np.bool_(True), float("nan"), float("inf"), -0.01, 1.01, "0.5"):
            with pytest.raises(ValueError):
                AlchemicalState(**{field_name: bad})


def test_build_alchemical_force_terms_validation_and_ordering():
    fx = _make_solvated_ligand_fixture(n_waters=4)
    nb = fx["nonbonded"]
    state = AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.75)

    bond_before = HarmonicBondPotential(
        bonds=[(0, 1)],
        k=[100.0],
        length=[1.4],
        name="bond_before",
    )
    bond_after = HarmonicBondPotential(
        bonds=[(1, 2)],
        k=[100.0],
        length=[1.4],
        name="bond_after",
    )

    rewritten = build_alchemical_force_terms(
        [bond_before, nb, bond_after],
        alchemical_atoms=[3, 1, 0],
        state=state,
    )
    assert len(rewritten) == 4
    assert rewritten[0] is bond_before
    assert isinstance(rewritten[1], NonbondedPotential)
    assert isinstance(rewritten[2], AlchemicalLigandPotential)
    assert rewritten[3] is bond_after
    assert rewritten[2].alchemical_atoms == (0, 1, 3)

    # Single term input works and returns a list.
    single = build_alchemical_force_terms(nb, alchemical_atoms=[0], state=state)
    assert isinstance(single, list)
    assert len(single) == 2

    # All atoms in alchemical_atoms (|E| == 0) is cleanly supported.
    n_atoms = int(fx["positions_np"].shape[0])
    all_lig = build_alchemical_force_terms(nb, alchemical_atoms=range(n_atoms), state=state)
    e_all, f_all = _eval_terms(all_lig, fx["positions"], fx["cell"])
    assert np.isfinite(e_all) and np.all(np.isfinite(f_all))

    # Validation errors on force_terms.
    with pytest.raises(ValueError, match="must not be empty"):
        build_alchemical_force_terms([], alchemical_atoms=[0], state=state)
    with pytest.raises(ValueError, match="must contain a NonbondedPotential"):
        build_alchemical_force_terms([bond_before], alchemical_atoms=[0], state=state)
    with pytest.raises(ValueError, match="exactly one NonbondedPotential"):
        build_alchemical_force_terms([nb, nb], alchemical_atoms=[0], state=state)

    cutoff_nb = NonbondedPotential(
        sigma=[3.0, 3.0],
        epsilon=[0.2, 0.2],
        charges=[0.1, -0.1],
        cutoff=5.0,
        electrostatics="cutoff",
    )
    with pytest.raises(ValueError, match="electrostatics='pme'"):
        build_alchemical_force_terms([cutoff_nb], alchemical_atoms=[0], state=state)

    softcore_wrapped = SoftCoreNonbondedPotential(cutoff_nb, lambda_lj=0.5)
    with pytest.raises(ValueError, match="must contain a NonbondedPotential"):
        build_alchemical_force_terms([softcore_wrapped], alchemical_atoms=[0], state=state)

    nbfix_nb = replace(
        nb,
        nbfix_pairs=[(0, 1)],
        nbfix_sigma=[3.2],
        nbfix_epsilon=[0.3],
        use_dispersion_correction=False,
    )
    with pytest.raises(ValueError, match="NBFIX"):
        build_alchemical_force_terms([nbfix_nb], alchemical_atoms=[0], state=state)

    # Invalid alchemical_atoms.
    for bad_atoms in (
        [],
        [True],
        [0, 0],
        [-1],
        [n_atoms],
        [0.5],
        np.asarray([True, False]),
        np.asarray([[0, 1]], dtype=np.int32),
    ):
        with pytest.raises(ValueError):
            build_alchemical_force_terms([nb], alchemical_atoms=bad_atoms, state=state)
    with pytest.raises(TypeError):
        build_alchemical_force_terms([nb], alchemical_atoms="0", state=state)

    # Invalid state, alpha, and boolean flags.
    with pytest.raises(TypeError):
        build_alchemical_force_terms([nb], alchemical_atoms=[0], state=(0.5, 0.5))  # type: ignore[arg-type]
    for bad_alpha in (True, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            build_alchemical_force_terms(
                [nb],
                alchemical_atoms=[0],
                state=state,
                softcore_alpha=bad_alpha,
            )
    with pytest.raises(TypeError):
        build_alchemical_force_terms(
            [nb],
            alchemical_atoms=[0],
            state=state,
            annihilate_electrostatics=1,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        build_alchemical_force_terms(
            [nb],
            alchemical_atoms=[0],
            state=state,
            annihilate_sterics=0,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("use_dispersion", "lj_shift", "switch_distance", "use_explicit_exceptions"),
    [
        (True, False, None, True),
        (False, True, None, True),
        (False, False, 6.5, True),
        (False, True, 6.5, True),
        (True, False, None, False),
    ],
)
@pytest.mark.parametrize("annihilate", [False, True])
def test_endpoint_identity_matches_unmodified_pme_nonbonded(
    use_dispersion: bool,
    lj_shift: bool,
    switch_distance: float | None,
    use_explicit_exceptions: bool,
    annihilate: bool,
):
    fx = _make_solvated_ligand_fixture(
        use_dispersion_correction=use_dispersion,
        lj_shift=lj_shift,
        switch_distance=switch_distance,
        use_explicit_exceptions=use_explicit_exceptions,
    )
    base_nb = fx["nonbonded"]
    positions = fx["positions"]
    cell = fx["cell"]

    ref_e, ref_f = _eval_terms([base_nb], positions, cell)
    alch_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(1.0, 1.0),
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    alch_e, alch_f = _eval_terms(alch_terms, positions, cell)

    # Also verify _energy_forces_from_terms matches forces identically.
    _, direct_f = _energy_forces_from_terms(
        positions,
        tuple(alch_terms),
        cell=cell,
        pairs=None,
    )
    mx.eval(direct_f)
    np.testing.assert_allclose(np.asarray(direct_f, dtype=np.float64), alch_f, atol=1.0e-4)

    assert abs(alch_e - ref_e) <= 5.0e-4
    assert float(np.max(np.abs(alch_f - ref_f))) <= 5.0e-3

    # Verify diagonal analytic virial parity (both atomic and molecular).
    manager = NeighborListManager(cell, cutoff=fx["cutoff"], skin=0.0, backend="mlx_cell_pairs")
    pairs = manager.update(positions).diagnostic_pairs
    for mol_ids in (None, fx["molecule_ids"]):
        ref_w = analytic_configurational_virial_tensor(
            positions,
            mx.array(ref_f, dtype=mx.float32),
            (base_nb,),
            cell=cell,
            pairs=pairs,
            masses=fx["masses"],
            molecule_ids=mol_ids,
        )
        alch_w = analytic_configurational_virial_tensor(
            positions,
            mx.array(alch_f, dtype=mx.float32),
            tuple(alch_terms),
            cell=cell,
            pairs=pairs,
            masses=fx["masses"],
            molecule_ids=mol_ids,
        )
        mx.eval(ref_w, alch_w)
        max_dw = float(np.max(np.abs(np.asarray(alch_w) - np.asarray(ref_w))))
        assert max_dw <= 5.0e-3


def test_prepared_force_pipeline_retains_structured_ownership():
    fx = _make_solvated_ligand_fixture(use_dispersion_correction=True)
    base_nb = fx["nonbonded"]
    positions = fx["positions"]
    cell = fx["cell"]

    alch_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )
    mod_nb, alch_term = alch_terms
    assert isinstance(mod_nb, NonbondedPotential)
    assert isinstance(alch_term, AlchemicalLigandPotential)

    # Static pipeline metadata contract for structured_owned == True.
    assert alch_term.uses_neighbor_list is False
    assert alch_term._neighbor_tile_diagnostic_policy == "ignore"
    assert getattr(alch_term, "cutoff", None) is None
    assert alch_term.supports_compile is True
    assert alch_term.supports_virial is True

    pipeline = _PreparedForcePipeline.prepare(tuple(alch_terms), cell=cell)
    tile_policies = tuple(
        getattr(term, "_neighbor_tile_diagnostic_policy", None) for term in pipeline.force_terms
    )
    assert tile_policies == ("consume", "ignore")

    # Verify with a real NeighborTiles neighbor list that binding and force
    # evaluation match dense evaluation cleanly.
    tile_manager = NeighborListManager(
        cell,
        cutoff=fx["cutoff"],
        skin=0.5,
        backend="mlx_cell_tiles",
    )
    tile_nl = tile_manager.update(positions)
    bound = pipeline.bind(tile_nl)
    pipeline_forces = np.asarray(bound.forces(positions), dtype=np.float64)
    _, dense_forces = _eval_terms(alch_terms, positions, cell)
    np.testing.assert_allclose(pipeline_forces, dense_forces, atol=5.0e-3, rtol=0.0)

    # Verify that when modified_nonbonded accepts a structured binding (as on
    # Metal mlx_interaction32), AlchemicalLigandPotential never triggers
    # diagnostic_pairs materialization.
    class _FakeInteraction32NeighborList:
        def __init__(self, schedule):
            self._schedule = schedule
            self.diagnostic_pairs_accessed = False

        def force_candidates(self, *, prefer_tiles: bool = True):
            del prefer_tiles
            return self._schedule

        @property
        def diagnostic_pairs(self):
            self.diagnostic_pairs_accessed = True
            raise AssertionError("diagnostic_pairs must not be accessed when structured_owned")

    from mlx_atomistic.interaction_engine import _DeviceFusedHalfSchedule32

    fake_schedule = object.__new__(_DeviceFusedHalfSchedule32)
    object.__setattr__(fake_schedule, "generation", None)
    fake_nl = _FakeInteraction32NeighborList(fake_schedule)
    sentinel_binding = object()

    class _StructuredAcceptingNonbonded:
        _neighbor_tile_diagnostic_policy = "consume"
        cutoff = fx["cutoff"]

        def _prepare_interaction32_force_binding(self, cell_arg, pair_interactions, interaction32):
            del cell_arg, interaction32
            assert pair_interactions is None
            return sentinel_binding

    structured_pipeline = _PreparedForcePipeline.prepare(
        (_StructuredAcceptingNonbonded(), alch_term),
        cell=cell,
    )
    structured_bound = structured_pipeline.bind(fake_nl)  # type: ignore[arg-type]
    assert structured_bound.interactions is None
    assert structured_bound.term_bindings == (sentinel_binding, NotImplemented)
    assert fake_nl.diagnostic_pairs_accessed is False


@pytest.mark.parametrize(
    ("lj_shift", "switch_distance"),
    [
        (False, None),
        (True, None),
        (False, 6.5),
    ],
)
def test_zero_distance_overlap_is_finite_and_matches_analytic_beutler(
    lj_shift: bool,
    switch_distance: float | None,
):
    fx = _make_solvated_ligand_fixture(
        use_dispersion_correction=(not lj_shift and switch_distance is None),
        lj_shift=lj_shift,
        switch_distance=switch_distance,
        n_waters=6,
    )
    base_nb = fx["nonbonded"]
    cell = fx["cell"]
    alpha = 0.5
    lam_lj = 0.5
    state = AlchemicalState(lambda_electrostatics=0.0, lambda_lj=lam_lj)

    # Place water 0 oxygen (atom 8) directly on top of ligand atom 0 (r = 0.0 A).
    overlap_pos = fx["positions_np"].copy()
    overlap_pos[8] = overlap_pos[0]
    positions = mx.array(overlap_pos, dtype=mx.float32)

    alch_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=state,
        softcore_alpha=alpha,
    )
    mod_nb, alch_term = alch_terms
    assert isinstance(alch_term, AlchemicalLigandPotential)

    total_e, total_f = _eval_terms(alch_terms, positions, cell)
    e_alch, f_alch, w_alch = alch_term.energy_forces_virial(positions, cell)
    mx.eval(e_alch, f_alch, w_alch)

    assert np.isfinite(total_e)
    assert np.all(np.isfinite(total_f))
    assert np.isfinite(float(np.asarray(e_alch)))
    assert np.all(np.isfinite(np.asarray(f_alch)))
    assert np.all(np.isfinite(np.asarray(w_alch)))

    # Verify exact analytic Beutler energy on a minimal 2-atom overlap fixture.
    sig0, sig1 = 3.4, 3.15
    eps0, eps1 = 0.36, 0.64
    two_atom_nb = NonbondedPotential(
        sigma=[sig0, sig1],
        epsilon=[eps0, eps1],
        charges=[0.4, -0.4],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=8.0,
        lj_shift=lj_shift,
        switch_distance=switch_distance,
        electrostatics="pme",
        pme_config=fx["pme_config"],
        use_dispersion_correction=False,
    )
    two_terms = build_alchemical_force_terms(
        [two_atom_nb],
        alchemical_atoms=[0],
        state=state,
        softcore_alpha=alpha,
    )
    two_pos = mx.array(np.asarray([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]], dtype=np.float32))
    e_two, f_two, w_two = two_terms[1].energy_forces_virial(two_pos, cell)
    mx.eval(e_two, f_two, w_two)

    eps_ij = np.sqrt(eps0 * eps1)
    sig_ij = 0.5 * (sig0 + sig1)
    x0 = alpha * (1.0 - lam_lj) ** 2
    expected_e = 4.0 * lam_lj * eps_ij * (1.0 / (x0 * x0) - 1.0 / x0)
    if lj_shift:
        x_cut = (8.0 / sig_ij) ** 6 + x0
        expected_e -= 4.0 * lam_lj * eps_ij * (1.0 / (x_cut * x_cut) - 1.0 / x_cut)
    assert float(np.asarray(e_two)) == pytest.approx(expected_e, rel=1.0e-5, abs=1.0e-5)
    np.testing.assert_allclose(np.asarray(f_two), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(w_two), 0.0, atol=1.0e-6)

    # Also ensure modified_nonbonded is finite with zero force at r = 0.0.
    e_mod, f_mod = mod_nb.energy_forces(positions, cell)
    mx.eval(e_mod, f_mod)
    assert np.isfinite(float(np.asarray(e_mod)))
    assert np.all(np.isfinite(np.asarray(f_mod)))


@pytest.mark.parametrize(
    ("lam_elec", "lam_lj"),
    [
        (0.5, 1.0),
        (0.0, 0.5),
        (0.5, 0.5),
    ],
)
@pytest.mark.parametrize("annihilate", [False, True])
def test_central_fd_forces_and_cell_strain_virial_parity(
    lam_elec: float,
    lam_lj: float,
    annihilate: bool,
):
    fx = _make_solvated_ligand_fixture(
        use_dispersion_correction=True,
        lj_shift=False,
        switch_distance=None,
        n_waters=8,
    )
    base_nb = fx["nonbonded"]
    positions = fx["positions"]
    positions_np = fx["positions_np"]
    cell = fx["cell"]
    state = AlchemicalState(lambda_electrostatics=lam_elec, lambda_lj=lam_lj)

    alch_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=state,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    alch_term = alch_terms[1]
    assert isinstance(alch_term, AlchemicalLigandPotential)

    # 1. Central FD force check on AlchemicalLigandPotential alone.
    _, analytic_alch_f, atomic_virial = alch_term.energy_forces_virial(positions, cell)
    mx.eval(analytic_alch_f, atomic_virial)
    probe_atoms = [0, 3, 6, 7, 8, 11]
    fd_alch_f = _central_fd_forces(
        lambda pos: float(np.asarray(alch_term.potential_energy(pos, cell))),
        positions_np,
        probe_atoms,
        step=2.0e-3,
    )
    np.testing.assert_allclose(
        np.asarray(analytic_alch_f, dtype=np.float64)[probe_atoms],
        fd_alch_f,
        rtol=2.0e-3,
        atol=5.0e-2,
    )

    # 2. Central FD force check on the full split-term system.
    _, analytic_total_f = _eval_terms(alch_terms, positions, cell)
    fd_total_f = _central_fd_forces(
        lambda pos: _eval_terms(alch_terms, pos, cell)[0],
        positions_np,
        [0, 6, 8],
        step=1.0e-2,
    )
    np.testing.assert_allclose(
        analytic_total_f[[0, 6, 8]],
        fd_total_f,
        rtol=5.0e-3,
        atol=1.5e-1,
    )

    # 3. Full (3, 3) atomic cell-strain FD check (diagonals AND off-diagonals)
    # on AlchemicalLigandPotential.energy_forces_virial.
    strain_eps = 1.0e-3
    base_matrix = np.asarray(cell.matrix, dtype=np.float64)
    fd_atomic_w = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = strain_eps
            # Strain x_a -> x_a + eps * x_b corresponds to row-vector transform
            # r' = r @ (I + delta)^T and cell' = cell @ (I + delta)^T.
            m_plus = (np.eye(3) + delta).T
            m_minus = (np.eye(3) - delta).T
            pos_plus = mx.array((positions_np.astype(np.float64) @ m_plus).astype(np.float32))
            pos_minus = mx.array((positions_np.astype(np.float64) @ m_minus).astype(np.float32))
            cell_plus = Cell((base_matrix @ m_plus).astype(np.float32))
            cell_minus = Cell((base_matrix @ m_minus).astype(np.float32))
            e_plus = float(np.asarray(alch_term.potential_energy(pos_plus, cell_plus)))
            e_minus = float(np.asarray(alch_term.potential_energy(pos_minus, cell_minus)))
            fd_atomic_w[a, b] = -(e_plus - e_minus) / (2.0 * strain_eps)

    np.testing.assert_allclose(
        np.asarray(atomic_virial, dtype=np.float64),
        fd_atomic_w,
        rtol=5.0e-3,
        atol=3.0e-2,
    )

    # 4. Molecular diagonal cell-strain FD check on analytic_virial_tensor.
    mol_w = alch_term.analytic_virial_tensor(
        positions,
        cell=cell,
        masses=fx["masses"],
        molecule_ids=fx["molecule_ids"],
    )
    mx.eval(mol_w)
    fd_mol_diag = np.zeros((3,), dtype=np.float64)
    base_lengths = np.asarray(cell.lengths, dtype=np.float64)
    for axis in range(3):
        f_plus = np.ones((3,), dtype=np.float64)
        f_minus = np.ones((3,), dtype=np.float64)
        f_plus[axis] += strain_eps
        f_minus[axis] -= strain_eps
        c_plus = Cell((base_lengths * f_plus).astype(np.float32))
        c_minus = Cell((base_lengths * f_minus).astype(np.float32))
        p_plus = molecularly_strained_positions(
            positions,
            source_cell=cell,
            target_cell=c_plus,
            masses=fx["masses"],
            molecule_ids=fx["molecule_ids"],
        )
        p_minus = molecularly_strained_positions(
            positions,
            source_cell=cell,
            target_cell=c_minus,
            masses=fx["masses"],
            molecule_ids=fx["molecule_ids"],
        )
        e_plus = float(np.asarray(alch_term.potential_energy(p_plus, c_plus)))
        e_minus = float(np.asarray(alch_term.potential_energy(p_minus, c_minus)))
        fd_mol_diag[axis] = -(e_plus - e_minus) / (2.0 * strain_eps)

    np.testing.assert_allclose(
        np.diag(np.asarray(mol_w, dtype=np.float64)),
        fd_mol_diag,
        rtol=5.0e-3,
        atol=3.0e-2,
    )


def test_switching_and_charged_ligand_fd_forces_and_virial():
    # Switch + shift force and virial check.
    fx_sw = _make_solvated_ligand_fixture(
        use_dispersion_correction=False,
        lj_shift=True,
        switch_distance=5.0,
        n_waters=12,
    )
    alch_sw = build_alchemical_force_terms(
        [fx_sw["nonbonded"]],
        alchemical_atoms=fx_sw["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )[1]
    assert isinstance(alch_sw, AlchemicalLigandPotential)
    _, f_sw, w_sw = alch_sw.energy_forces_virial(fx_sw["positions"], fx_sw["cell"])
    mx.eval(f_sw, w_sw)
    fd_sw = _central_fd_forces(
        lambda pos: float(np.asarray(alch_sw.potential_energy(pos, fx_sw["cell"]))),
        fx_sw["positions_np"],
        [0, 6, 8, 14],
        step=2.0e-3,
    )
    np.testing.assert_allclose(
        np.asarray(f_sw, dtype=np.float64)[[0, 6, 8, 14]],
        fd_sw,
        rtol=2.0e-3,
        atol=5.0e-2,
    )

    # Charged ligand triggers uniform_neutralizing_plasma automatically at lam_elec < 1.
    fx_q = _make_solvated_ligand_fixture(
        charged_ligand=True,
        use_dispersion_correction=True,
        n_waters=8,
    )
    base_q = fx_q["nonbonded"]
    assert base_q.pme_config.background_policy == "reject_non_neutral"
    bound_q = base_q.bind_pme_plan(fx_q["cell"])
    terms_q = build_alchemical_force_terms(
        [bound_q],
        alchemical_atoms=fx_q["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )
    mod_q = terms_q[0]
    assert isinstance(mod_q, NonbondedPotential)
    assert mod_q.pme_config is not None
    assert mod_q.pme_config.background_policy == "uniform_neutralizing_plasma"
    assert mod_q.pme_plan is not None
    assert mod_q.pme_plan.config.background_policy == "uniform_neutralizing_plasma"

    _, f_q = _eval_terms(terms_q, fx_q["positions"], fx_q["cell"])
    fd_q = _central_fd_forces(
        lambda pos: _eval_terms(terms_q, pos, fx_q["cell"])[0],
        fx_q["positions_np"],
        [0, 7, 8],
        step=1.0e-2,
    )
    np.testing.assert_allclose(f_q[[0, 7, 8]], fd_q, rtol=5.0e-3, atol=1.5e-1)


def test_covalent_boundary_le_exception_endpoint_and_fd():
    """Verify L-E 1-4 exceptions match unmodified endpoint and central FD forces."""

    fx = _make_solvated_ligand_fixture(use_dispersion_correction=True, n_waters=4)
    # Treat atoms (0, 1, 2, 6) as the alchemical subset so ring 1-4 exceptions
    # cross the L-E boundary.
    sub_lig = (0, 1, 2, 6)
    base_nb = fx["nonbonded"]
    positions = fx["positions"]
    cell = fx["cell"]

    ref_e, ref_f = _eval_terms([base_nb], positions, cell)
    end_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=sub_lig,
        state=AlchemicalState(1.0, 1.0),
    )
    end_e, end_f = _eval_terms(end_terms, positions, cell)
    assert abs(end_e - ref_e) <= 5.0e-4
    assert float(np.max(np.abs(end_f - ref_f))) <= 5.0e-3

    mid_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=sub_lig,
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )
    alch_mid = mid_terms[1]
    assert isinstance(alch_mid, AlchemicalLigandPotential)
    _, f_mid, _ = alch_mid.energy_forces_virial(positions, cell)
    mx.eval(f_mid)
    fd_mid = _central_fd_forces(
        lambda pos: float(np.asarray(alch_mid.potential_energy(pos, cell))),
        fx["positions_np"],
        [0, 3, 6, 7],
        step=2.0e-3,
    )
    np.testing.assert_allclose(
        np.asarray(f_mid, dtype=np.float64)[[0, 3, 6, 7]],
        fd_mid,
        rtol=2.0e-3,
        atol=5.0e-2,
    )


def test_mx_compile_alchemical_energy_forces_and_virial():
    fx = _make_solvated_ligand_fixture(use_dispersion_correction=True, n_waters=10)
    cell = fx["cell"]
    positions = fx["positions"]
    alch_term = build_alchemical_force_terms(
        [fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )[1]
    assert isinstance(alch_term, AlchemicalLigandPotential)

    compiled_ef = mx.compile(lambda pos: alch_term.energy_forces(pos, cell))
    compiled_efv = mx.compile(lambda pos: alch_term.energy_forces_virial(pos, cell))

    for shift in (0.0, 0.05):
        pos_test = positions + mx.array(shift, dtype=mx.float32)
        e_eager, f_eager, w_eager = alch_term.energy_forces_virial(pos_test, cell)
        e_c1, f_c1 = compiled_ef(pos_test)
        e_c2, f_c2, w_c2 = compiled_efv(pos_test)
        mx.eval(e_eager, f_eager, w_eager, e_c1, f_c1, e_c2, f_c2, w_c2)

        np.testing.assert_allclose(np.asarray(e_c1), np.asarray(e_eager), atol=1.0e-5)
        np.testing.assert_allclose(np.asarray(f_c1), np.asarray(f_eager), atol=1.0e-5)
        np.testing.assert_allclose(np.asarray(e_c2), np.asarray(e_eager), atol=1.0e-5)
        np.testing.assert_allclose(np.asarray(f_c2), np.asarray(f_eager), atol=1.0e-5)
        np.testing.assert_allclose(np.asarray(w_c2), np.asarray(w_eager), atol=1.0e-5)

    # Non-periodic direct compile check (cell=None, use_dispersion_correction=False).
    fx_nodisp = _make_solvated_ligand_fixture(use_dispersion_correction=False, n_waters=6)
    alch_nodisp = build_alchemical_force_terms(
        [fx_nodisp["nonbonded"]],
        alchemical_atoms=fx_nodisp["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )[1]
    compiled_direct = mx.compile(alch_nodisp.energy_forces)
    e_np_eager, f_np_eager = alch_nodisp.energy_forces(fx_nodisp["positions"])
    e_np_comp, f_np_comp = compiled_direct(fx_nodisp["positions"])
    mx.eval(e_np_eager, f_np_eager, e_np_comp, f_np_comp)
    np.testing.assert_allclose(np.asarray(e_np_comp), np.asarray(e_np_eager), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(f_np_comp), np.asarray(f_np_eager), atol=1.0e-5)


@pytest.mark.parametrize("annihilate", [False, True])
@pytest.mark.parametrize("pair_distance", [7.999, 8.001])
def test_lj_cutoff_finite_strain_virial_correction_two_atom(
    annihilate: bool,
    pair_distance: float,
):
    """Verify unshifted LJ cutoff-crossing impulse in 2-atom atomic box."""

    cell = Cell.cubic(20.0)
    cutoff = 8.0
    pme_cfg = PMEConfig(
        mesh_shape=(32, 32, 32),
        alpha=0.35,
        real_cutoff=cutoff,
        assignment_order=5,
    )
    positions = mx.array(
        [[5.0, 5.0, 5.0], [5.0 + pair_distance, 5.0, 5.0]],
        dtype=mx.float32,
    )
    base_nb = NonbondedPotential(
        sigma=[3.4, 3.4],
        epsilon=[0.5, 0.5],
        charges=[0.0, 0.0],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        switch_distance=None,
        electrostatics="pme",
        pme_config=pme_cfg,
        use_dispersion_correction=False,
    )
    pairs = (
        NeighborListManager(cell, cutoff=cutoff, skin=0.0, backend="mlx_cell_pairs")
        .update(positions)
        .diagnostic_pairs
    )
    _, ref_forces = base_nb.energy_forces(positions, cell, pairs)
    w_base = analytic_configurational_virial_tensor(
        positions,
        ref_forces,
        (base_nb,),
        cell=cell,
        pairs=pairs,
    )
    mx.eval(w_base)
    assert abs(float(np.asarray(w_base)[0, 0])) > 1.0

    for state in (AlchemicalState(1.0, 1.0), AlchemicalState(0.0, 0.5)):
        alch_terms = build_alchemical_force_terms(
            [base_nb],
            alchemical_atoms=[0],
            state=state,
            annihilate_electrostatics=annihilate,
            annihilate_sterics=annihilate,
        )
        w_alch = analytic_configurational_virial_tensor(
            positions,
            ref_forces,
            tuple(alch_terms),
            cell=cell,
            pairs=pairs,
        )
        w_oracle = finite_difference_configurational_virial_oracle(
            positions,
            ref_forces,
            tuple(alch_terms),
            cell=cell,
            pairs=pairs,
        )
        mx.eval(w_alch, w_oracle)
        if state == AlchemicalState(1.0, 1.0):
            np.testing.assert_allclose(
                np.asarray(w_alch, dtype=np.float64),
                np.asarray(w_base, dtype=np.float64),
                atol=1.0e-4,
                rtol=0.0,
            )
        np.testing.assert_allclose(
            np.asarray(w_alch, dtype=np.float64),
            np.asarray(w_oracle, dtype=np.float64),
            atol=1.0e-4,
            rtol=0.0,
        )


@pytest.mark.parametrize("annihilate", [False, True])
def test_lj_cutoff_finite_strain_virial_molecular_and_ll_crossing(annihilate: bool):
    """Verify LJ cutoff finite-strain correction for rigid molecules and L-L pairs."""

    cell = Cell.cubic(20.0)
    cutoff = 8.0
    pme_cfg = PMEConfig(
        mesh_shape=(32, 32, 32),
        alpha=0.35,
        real_cutoff=cutoff,
        assignment_order=5,
    )

    # 1. Two rigid 2-atom molecules with an inter-molecular L-E pair at r = 7.999 A.
    mol_pos = mx.array(
        [
            [4.0, 5.0, 5.0],
            [5.4, 5.0, 5.0],
            [13.399, 5.0, 5.0],
            [14.8, 5.0, 5.0],
        ],
        dtype=mx.float32,
    )
    mol_topology = Topology.from_sequences(
        n_atoms=4,
        bonds=[(0, 1), (2, 3)],
        exclusions=[(0, 1), (2, 3)],
    )
    mol_nb = NonbondedPotential(
        sigma=[3.4, 3.4, 3.4, 3.4],
        epsilon=[0.5, 0.5, 0.5, 0.5],
        charges=[0.0, 0.0, 0.0, 0.0],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        switch_distance=None,
        electrostatics="pme",
        pme_config=pme_cfg,
        topology=mol_topology,
        use_dispersion_correction=False,
    )
    mol_pairs = (
        NeighborListManager(cell, cutoff=cutoff, skin=0.0, backend="mlx_cell_pairs")
        .update(mol_pos)
        .diagnostic_pairs
    )
    mol_ids = np.asarray([0, 0, 1, 1], dtype=np.int32)
    mol_masses = mx.array([12.0, 16.0, 14.0, 15.0], dtype=mx.float32)
    _, mol_forces = mol_nb.energy_forces(mol_pos, cell, mol_pairs)
    w_mol_base = analytic_configurational_virial_tensor(
        mol_pos,
        mol_forces,
        (mol_nb,),
        cell=cell,
        pairs=mol_pairs,
        masses=mol_masses,
        molecule_ids=mol_ids,
    )
    mx.eval(w_mol_base)
    assert abs(float(np.asarray(w_mol_base)[0, 0])) > 1.0

    for state in (AlchemicalState(1.0, 1.0), AlchemicalState(0.0, 0.5)):
        mol_alch = build_alchemical_force_terms(
            [mol_nb],
            alchemical_atoms=[0, 1],
            state=state,
            annihilate_electrostatics=annihilate,
            annihilate_sterics=annihilate,
        )
        w_alch = analytic_configurational_virial_tensor(
            mol_pos,
            mol_forces,
            tuple(mol_alch),
            cell=cell,
            pairs=mol_pairs,
            masses=mol_masses,
            molecule_ids=mol_ids,
        )
        w_oracle = finite_difference_configurational_virial_oracle(
            mol_pos,
            mol_forces,
            tuple(mol_alch),
            cell=cell,
            pairs=mol_pairs,
            masses=mol_masses,
            molecule_ids=mol_ids,
        )
        mx.eval(w_alch, w_oracle)
        if state == AlchemicalState(1.0, 1.0):
            np.testing.assert_allclose(
                np.asarray(w_alch, dtype=np.float64),
                np.asarray(w_mol_base, dtype=np.float64),
                atol=1.0e-4,
                rtol=0.0,
            )
        np.testing.assert_allclose(
            np.asarray(w_alch, dtype=np.float64),
            np.asarray(w_oracle, dtype=np.float64),
            atol=1.0e-4,
            rtol=0.0,
        )

    # 2. 3-atom system with L-L crossing along x (r = 7.999) and L-E crossing along y (r = 7.999).
    tri_pos = mx.array(
        [
            [2.0, 2.0, 5.0],
            [9.999, 2.0, 5.0],
            [2.0, 9.999, 5.0],
        ],
        dtype=mx.float32,
    )
    tri_nb = NonbondedPotential(
        sigma=[3.4, 3.4, 3.4],
        epsilon=[0.5, 0.5, 0.5],
        charges=[0.0, 0.0, 0.0],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=cutoff,
        lj_shift=False,
        switch_distance=None,
        electrostatics="pme",
        pme_config=pme_cfg,
        use_dispersion_correction=False,
    )
    tri_pairs = (
        NeighborListManager(cell, cutoff=cutoff, skin=0.0, backend="mlx_cell_pairs")
        .update(tri_pos)
        .diagnostic_pairs
    )
    _, tri_forces = tri_nb.energy_forces(tri_pos, cell, tri_pairs)
    tri_alch = build_alchemical_force_terms(
        [tri_nb],
        alchemical_atoms=[0, 1],
        state=AlchemicalState(0.0, 0.5),
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    w_tri_alch = analytic_configurational_virial_tensor(
        tri_pos,
        tri_forces,
        tuple(tri_alch),
        cell=cell,
        pairs=tri_pairs,
    )
    w_tri_oracle = finite_difference_configurational_virial_oracle(
        tri_pos,
        tri_forces,
        tuple(tri_alch),
        cell=cell,
        pairs=tri_pairs,
    )
    mx.eval(w_tri_alch, w_tri_oracle)
    np.testing.assert_allclose(
        np.asarray(w_tri_alch, dtype=np.float64),
        np.asarray(w_tri_oracle, dtype=np.float64),
        atol=1.0e-4,
        rtol=0.0,
    )
    # In decouple mode, L-L stays at lambda=1 so |W[0,0]| is roughly 2x |W[1,1]|.
    # In annihilate mode, both L-L and L-E are at lambda=0.5 so W[0,0] == W[1,1].
    w_diag = np.diag(np.asarray(w_tri_alch, dtype=np.float64))
    if annihilate:
        assert abs(w_diag[0] - w_diag[1]) <= 1.0e-4
    else:
        assert abs(w_diag[0]) > 1.5 * abs(w_diag[1])


@pytest.mark.parametrize("use_dispersion", [False, True])
def test_decouple_zero_minus_environment_equals_vacuum_ligand(use_dispersion: bool):
    """Verify decoupled (0, 0) state splits cleanly into environment plus vacuum ligand."""

    fx = _make_solvated_ligand_fixture(
        use_dispersion_correction=use_dispersion,
        n_waters=10,
    )
    base_nb = fx["nonbonded"]
    positions = fx["positions"]
    positions_np = fx["positions_np"]
    cell = fx["cell"]
    n_lig = len(fx["alchemical_atoms"])
    n_atoms = int(positions_np.shape[0])
    n_env = n_atoms - n_lig

    decoupled_terms = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(0.0, 0.0),
        annihilate_electrostatics=False,
        annihilate_sterics=False,
    )
    e_decouple, f_decouple = _eval_terms(decoupled_terms, positions, cell)

    # Independent pure-environment PME NonbondedPotential.
    env_exclusions = [
        (i - n_lig, j - n_lig)
        for i, j in fx["exclusions"]
        if i >= n_lig and j >= n_lig
    ]
    env_topology = Topology.from_sequences(
        n_atoms=n_env,
        exclusions=env_exclusions,
    )
    env_nb = NonbondedPotential(
        sigma=fx["sigma_np"][n_lig:],
        epsilon=fx["eps_np"][n_lig:],
        charges=fx["charges_np"][n_lig:],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=fx["cutoff"],
        lj_shift=False,
        electrostatics="pme",
        pme_config=fx["pme_config"],
        topology=env_topology,
        use_dispersion_correction=use_dispersion,
    )
    env_positions = mx.array(positions_np[n_lig:], dtype=mx.float32)
    e_env, f_env = _eval_terms([env_nb], env_positions, cell)

    # Independent isolated gas-phase (vacuum) ligand NonbondedPotential.
    lig_exclusions = [
        (i, j) for i, j in fx["exclusions"] if i < n_lig and j < n_lig
    ]
    lig_14 = list(fx["lig_14"])
    lig_exc_q = [
        float(fx["coul_14_scale"]) * float(fx["charges_np"][i]) * float(fx["charges_np"][j])
        for i, j in lig_14
    ]
    lig_exc_sig = [
        0.5 * (float(fx["sigma_np"][i]) + float(fx["sigma_np"][j]))
        for i, j in lig_14
    ]
    lig_exc_eps = [
        float(fx["lj_14_scale"])
        * float(np.sqrt(float(fx["eps_np"][i]) * float(fx["eps_np"][j])))
        for i, j in lig_14
    ]
    lig_topology = Topology.from_sequences(
        n_atoms=n_lig,
        exclusions=lig_exclusions,
        nonbonded_exception_pairs=lig_14,
    )
    vac_lig_nb = NonbondedPotential(
        sigma=fx["sigma_np"][:n_lig],
        epsilon=fx["eps_np"][:n_lig],
        charges=fx["charges_np"][:n_lig],
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=None,
        electrostatics="cutoff",
        topology=lig_topology,
        exception_pairs=lig_14,
        exception_charge_products=lig_exc_q,
        exception_sigma=lig_exc_sig,
        exception_epsilon=lig_exc_eps,
        use_dispersion_correction=False,
    )
    lig_positions = mx.array(positions_np[:n_lig], dtype=mx.float32)
    e_vac_mx, f_vac_mx = vac_lig_nb.energy_forces(lig_positions, cell=None)
    mx.eval(e_vac_mx, f_vac_mx)
    e_vac = float(np.asarray(e_vac_mx))
    f_vac = np.asarray(f_vac_mx, dtype=np.float64)

    alch_term = decoupled_terms[1]
    assert isinstance(alch_term, AlchemicalLigandPotential)
    # Compare against modified_nonbonded directly so identical N_total PME
    # reduction order cancels before checking cross-size N_total vs N_env.
    e_mod, _ = _eval_terms([decoupled_terms[0]], positions, cell)
    disp_ll = (
        alch_term.dispersion_coefficient / float(np.asarray(cell.volume))
        if use_dispersion
        else 0.0
    )
    assert abs((e_decouple - e_mod) - (e_vac + disp_ll)) <= 1.0e-4
    if not use_dispersion:
        # Cross-size N_total vs N_env FP32 PME reduction order can differ by
        # ~1-2 ULP (~2e-3 kJ/mol) across platforms such as x86_64 AVX/PocketFFT.
        assert abs((e_decouple - e_env) - e_vac) <= 5.0e-3

    # Ligand forces equal vacuum ligand forces and environment receives zero coupling force.
    np.testing.assert_allclose(f_decouple[:n_lig], f_vac, atol=1.0e-4, rtol=0.0)
    np.testing.assert_allclose(f_decouple[n_lig:], f_env, atol=1.0e-3, rtol=0.0)


def test_build_alchemical_force_terms_does_not_mutate_base_and_guards_f32_charge_sum():
    """Verify base NonbondedPotential is never mutated and float32 sum drift upgrades plasma."""

    fx = _make_solvated_ligand_fixture(
        charged_ligand=True,
        use_dispersion_correction=True,
        n_waters=6,
    )
    base_nb = fx["nonbonded"].bind_pme_plan(fx["cell"])
    assert base_nb.pme_config is not None
    assert base_nb.pme_plan is not None
    assert base_nb.pme_config.background_policy == "reject_non_neutral"

    snap_sigma = np.asarray(base_nb.sigma).tobytes()
    snap_eps = np.asarray(base_nb.epsilon).tobytes()
    snap_charges = np.asarray(base_nb.charges).tobytes()
    snap_exc_pairs = np.asarray(base_nb.exception_pairs).tobytes()
    snap_exc_q = np.asarray(base_nb.exception_charge_products).tobytes()
    snap_exc_sig = np.asarray(base_nb.exception_sigma).tobytes()
    snap_exc_eps = np.asarray(base_nb.exception_epsilon).tobytes()
    orig_pme_config = base_nb.pme_config
    orig_pme_plan = base_nb.pme_plan

    rewritten = build_alchemical_force_terms(
        [base_nb],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )
    mod_nb = rewritten[0]
    assert isinstance(mod_nb, NonbondedPotential)
    assert mod_nb.pme_config is not None
    assert mod_nb.pme_config.background_policy == "uniform_neutralizing_plasma"
    assert mod_nb.pme_plan is not None
    assert mod_nb.pme_plan is not orig_pme_plan

    assert np.asarray(base_nb.sigma).tobytes() == snap_sigma
    assert np.asarray(base_nb.epsilon).tobytes() == snap_eps
    assert np.asarray(base_nb.charges).tobytes() == snap_charges
    assert np.asarray(base_nb.exception_pairs).tobytes() == snap_exc_pairs
    assert np.asarray(base_nb.exception_charge_products).tobytes() == snap_exc_q
    assert np.asarray(base_nb.exception_sigma).tobytes() == snap_exc_sig
    assert np.asarray(base_nb.exception_epsilon).tobytes() == snap_exc_eps
    assert base_nb.pme_config == orig_pme_config
    assert base_nb.pme_config.background_policy == "reject_non_neutral"
    assert base_nb.pme_plan is orig_pme_plan

    # Guard float32 summation drift near charge_tolerance.
    # Exact dyadic charges sum to 0.0 in float64, while float32 accumulation
    # swallows 2^-20 into 16.0 and leaves a -4 * 2^-20 residual exceeding 1e-6.
    tiny_q = np.float32(2.0**-20)
    drift_charges = np.asarray(
        [16.0, tiny_q, tiny_q, tiny_q, tiny_q, -16.0, -4.0 * tiny_q],
        dtype=np.float32,
    )
    sum_f64 = abs(float(np.sum(drift_charges.astype(np.float64), dtype=np.float64)))
    sum_f32_np = abs(float(np.sum(drift_charges, dtype=np.float32)))
    sum_f32_mx = abs(float(np.asarray(mx.sum(mx.array(drift_charges, dtype=mx.float32)))))
    assert sum_f64 == 0.0
    assert max(sum_f32_np, sum_f32_mx) > 1.0e-6
    n_drift = int(drift_charges.shape[0])
    drift_cell = Cell.cubic(20.0)
    drift_pos = mx.array(
        [[2.0 + 2.5 * idx, 5.0, 5.0] for idx in range(n_drift)],
        dtype=mx.float32,
    )
    drift_nb = NonbondedPotential(
        sigma=np.full(n_drift, 3.0, dtype=np.float32),
        epsilon=np.zeros(n_drift, dtype=np.float32),
        charges=drift_charges,
        coulomb_constant=COULOMB_CONSTANT_KJ_MOL_ANGSTROM,
        cutoff=8.0,
        electrostatics="pme",
        pme_config=PMEConfig(
            mesh_shape=(24, 24, 24),
            alpha=0.35,
            real_cutoff=8.0,
            assignment_order=4,
            charge_tolerance=1.0e-6,
            background_policy="reject_non_neutral",
        ),
        use_dispersion_correction=False,
    )
    drift_terms = build_alchemical_force_terms(
        [drift_nb],
        alchemical_atoms=[0, 5],
        state=AlchemicalState(lambda_electrostatics=1.0, lambda_lj=1.0),
    )
    assert drift_terms[0].pme_config.background_policy == "uniform_neutralizing_plasma"
    e_drift, f_drift = _eval_terms(drift_terms, drift_pos, drift_cell)
    assert np.isfinite(e_drift) and np.all(np.isfinite(f_drift))


def test_triclinic_energy_forces_virial_matches_full_strain_fd():
    """Verify AlchemicalLigandPotential.energy_forces_virial on a triclinic cell."""

    fx = _make_solvated_ligand_fixture(
        use_dispersion_correction=True,
        lj_shift=False,
        switch_distance=None,
        n_waters=8,
    )
    triclinic_cell = Cell.triclinic(
        [
            [20.0, 0.0, 0.0],
            [3.5, 19.2, 0.0],
            [1.8, -2.4, 18.8],
        ]
    )
    assert not triclinic_cell.is_orthorhombic

    alch_term = build_alchemical_force_terms(
        [fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        state=AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5),
    )[1]
    assert isinstance(alch_term, AlchemicalLigandPotential)

    positions = fx["positions"]
    positions_np = fx["positions_np"]
    _, _, w_tri = alch_term.energy_forces_virial(positions, triclinic_cell)
    mx.eval(w_tri)
    w_tri_np = np.asarray(w_tri, dtype=np.float64)

    # Full 3x3 affine cell-strain finite differences.
    strain_eps = 1.0e-3
    base_matrix = np.asarray(triclinic_cell.matrix, dtype=np.float64)
    fd_w = np.zeros((3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[a, b] = strain_eps
            m_plus = (np.eye(3) + delta).T
            m_minus = (np.eye(3) - delta).T
            pos_plus = mx.array((positions_np.astype(np.float64) @ m_plus).astype(np.float32))
            pos_minus = mx.array((positions_np.astype(np.float64) @ m_minus).astype(np.float32))
            cell_plus = Cell.triclinic((base_matrix @ m_plus).astype(np.float32))
            cell_minus = Cell.triclinic((base_matrix @ m_minus).astype(np.float32))
            e_plus = float(np.asarray(alch_term.potential_energy(pos_plus, cell_plus)))
            e_minus = float(np.asarray(alch_term.potential_energy(pos_minus, cell_minus)))
            fd_w[a, b] = -(e_plus - e_minus) / (2.0 * strain_eps)

    np.testing.assert_allclose(w_tri_np, fd_w, rtol=5.0e-3, atol=3.0e-2)
    off_diag = w_tri_np - np.diag(np.diag(w_tri_np))
    assert float(np.max(np.abs(off_diag))) > 1.0

    with pytest.raises(ValueError, match="orthorhombic"):
        alch_term.analytic_virial_tensor(positions, cell=triclinic_cell)


@pytest.mark.parametrize("annihilate", [False, True])
def test_charged_ligand_analytic_virial_matches_fd_oracle_with_plasma(annihilate: bool):
    """Verify combined analytic virial captures uniform neutralizing plasma 1/V term."""

    fx = _make_solvated_ligand_fixture(
        charged_ligand=True,
        use_dispersion_correction=True,
        lj_shift=False,
        switch_distance=None,
        n_waters=8,
    )
    cell = fx["cell"]
    positions = fx["positions"]
    state = AlchemicalState(lambda_electrostatics=0.5, lambda_lj=0.5)
    alch_terms = build_alchemical_force_terms(
        [fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        state=state,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    mod_nb = alch_terms[0]
    assert isinstance(mod_nb, NonbondedPotential)
    assert mod_nb.pme_config is not None
    assert mod_nb.pme_config.background_policy == "uniform_neutralizing_plasma"

    net_q = float(np.sum(np.asarray(mod_nb.charges, dtype=np.float64)))
    assert abs(net_q - (-0.5)) <= 1.0e-5
    # Verify plasma 1/V virial contribution is non-negligible.
    plasma_virial = (
        -np.pi
        * COULOMB_CONSTANT_KJ_MOL_ANGSTROM
        * (net_q * net_q)
        / (2.0 * (fx["pme_config"].alpha ** 2) * float(np.asarray(cell.volume)))
    )
    assert abs(plasma_virial) > 0.5

    pairs = (
        NeighborListManager(cell, cutoff=fx["cutoff"], skin=0.0, backend="mlx_cell_pairs")
        .update(positions)
        .diagnostic_pairs
    )
    _, total_forces = _eval_terms(alch_terms, positions, cell)
    forces_mx = mx.array(total_forces, dtype=mx.float32)

    for mol_ids in (None, fx["molecule_ids"]):
        w_analytic = analytic_configurational_virial_tensor(
            positions,
            forces_mx,
            tuple(alch_terms),
            cell=cell,
            pairs=pairs,
            masses=fx["masses"],
            molecule_ids=mol_ids,
        )
        w_oracle = finite_difference_configurational_virial_oracle(
            positions,
            forces_mx,
            tuple(alch_terms),
            cell=cell,
            pairs=pairs,
            masses=fx["masses"],
            molecule_ids=mol_ids,
        )
        mx.eval(w_analytic, w_oracle)
        np.testing.assert_allclose(
            np.diag(np.asarray(w_analytic, dtype=np.float64)),
            np.diag(np.asarray(w_oracle, dtype=np.float64)),
            rtol=5.0e-3,
            atol=2.5e-1,
        )


def _evaluate_openmm_alchemical_reference(
    fx: dict[str, object],
    *,
    lam_elec: float,
    lam_lj: float,
    softcore_alpha: float,
    annihilate: bool,
) -> tuple[float, np.ndarray]:
    """Evaluate the exact OpenMM Reference alchemical PME + Beutler LJ system."""

    mm = pytest.importorskip("openmm")
    unit = pytest.importorskip("openmm.unit")

    positions_nm = fx["positions_np"].astype(np.float64) * 0.1
    sigma_nm = fx["sigma_np"].astype(np.float64) * 0.1
    eps_kj = fx["eps_np"].astype(np.float64)
    charges = fx["charges_np"].astype(np.float64)
    n_atoms = len(charges)
    lig_set = set(fx["alchemical_atoms"])
    env_set = set(range(n_atoms)) - lig_set
    cutoff_nm = float(fx["cutoff"]) * 0.1
    pme_cfg: PMEConfig = fx["pme_config"]
    box_nm = np.asarray(fx["cell"].lengths, dtype=np.float64) * 0.1

    exclusions = {(min(i, j), max(i, j)) for i, j in fx["exclusions"]}
    lig_14 = {(min(i, j), max(i, j)) for i, j in fx["lig_14"]}
    lj_14_scale = float(fx["lj_14_scale"])
    coul_14_scale = float(fx["coul_14_scale"])

    system = mm.System()
    for mass in np.asarray(fx["masses"], dtype=np.float64):
        system.addParticle(float(mass) * unit.dalton)
    box_vecs = (
        mm.Vec3(float(box_nm[0]), 0.0, 0.0),
        mm.Vec3(0.0, float(box_nm[1]), 0.0),
        mm.Vec3(0.0, 0.0, float(box_nm[2])),
    )
    system.setDefaultPeriodicBoxVectors(*box_vecs)

    # 1. Base PME NonbondedForce with ligand epsilon zeroed and ligand charges scaled.
    nb_base = mm.NonbondedForce()
    nb_base.setNonbondedMethod(mm.NonbondedForce.PME)
    nb_base.setCutoffDistance(cutoff_nm)
    nb_base.setPMEParameters(float(pme_cfg.alpha) * 10.0, *pme_cfg.mesh_shape)
    nb_base.setUseDispersionCorrection(True)
    for idx in range(n_atoms):
        if idx in lig_set:
            nb_base.addParticle(lam_elec * float(charges[idx]), float(sigma_nm[idx]), 0.0)
        else:
            nb_base.addParticle(float(charges[idx]), float(sigma_nm[idx]), float(eps_kj[idx]))

    for i, j in sorted(exclusions):
        nb_base.addException(i, j, 0.0, 0.1, 0.0)

    for i, j in sorted(lig_14):
        q14 = coul_14_scale * float(charges[i]) * float(charges[j])
        if annihilate:
            q14 *= lam_elec * lam_elec
        nb_base.addException(i, j, q14, 0.1, 0.0)

    if not annihilate:
        # Decoupling keeps 1-5+ intra-ligand Coulomb at full strength via exceptions.
        lig_sorted = sorted(lig_set)
        for p_idx, i in enumerate(lig_sorted):
            for j in lig_sorted[p_idx + 1 :]:
                if (i, j) in exclusions or (i, j) in lig_14:
                    continue
                nb_base.addException(i, j, float(charges[i]) * float(charges[j]), 0.1, 0.0)
    system.addForce(nb_base)

    # 2. Sterics for L-E (and L-L).
    if not annihilate:
        # Unscaled intra-ligand LJ + NBF L-L dispersion tail.
        nb_ll = mm.NonbondedForce()
        nb_ll.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
        nb_ll.setCutoffDistance(cutoff_nm)
        nb_ll.setUseDispersionCorrection(True)
        for idx in range(n_atoms):
            eps_val = float(eps_kj[idx]) if idx in lig_set else 0.0
            nb_ll.addParticle(0.0, float(sigma_nm[idx]), eps_val)
        for i, j in sorted(exclusions):
            nb_ll.addException(i, j, 0.0, 0.1, 0.0)
        for i, j in sorted(lig_14):
            s14 = 0.5 * (float(sigma_nm[i]) + float(sigma_nm[j]))
            e14 = lj_14_scale * float(np.sqrt(float(eps_kj[i]) * float(eps_kj[j])))
            nb_ll.addException(i, j, 0.0, s14, e14)
        system.addForce(nb_ll)

        # Beutler soft-core LJ on (L, E) with long-range correction.
        cnb_le = mm.CustomNonbondedForce(_BEUTLER_CNB_EXPR)
        cnb_le.addGlobalParameter("lam", lam_lj)
        cnb_le.addGlobalParameter("alpha", softcore_alpha)
        cnb_le.addPerParticleParameter("sig")
        cnb_le.addPerParticleParameter("eps")
        cnb_le.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        cnb_le.setCutoffDistance(cutoff_nm)
        cnb_le.setUseLongRangeCorrection(True)
        for idx in range(n_atoms):
            cnb_le.addParticle([float(sigma_nm[idx]), float(eps_kj[idx])])
        for i, j in sorted(exclusions | lig_14):
            cnb_le.addExclusion(i, j)
        cnb_le.addInteractionGroup(lig_set, env_set)
        system.addForce(cnb_le)
    else:
        # Annihilation: unified Beutler soft-core LJ on L-E and regular L-L
        # (including diagonal self-pairs in the long-range correction to match
        # NonbondedForce's N*(N+1)/2 dispersion convention).
        cnb_all = mm.CustomNonbondedForce(_BEUTLER_CNB_ANN_EXPR)
        cnb_all.addGlobalParameter("lam", lam_lj)
        cnb_all.addGlobalParameter("alpha", softcore_alpha)
        cnb_all.addPerParticleParameter("sig")
        cnb_all.addPerParticleParameter("eps")
        cnb_all.addPerParticleParameter("isL")
        cnb_all.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
        cnb_all.setCutoffDistance(cutoff_nm)
        cnb_all.setUseLongRangeCorrection(True)
        for idx in range(n_atoms):
            cnb_all.addParticle(
                [float(sigma_nm[idx]), float(eps_kj[idx]), 1.0 if idx in lig_set else 0.0]
            )
        for i, j in sorted(exclusions | lig_14):
            cnb_all.addExclusion(i, j)
        system.addForce(cnb_all)

        # Beutler soft-core LJ on L-L 1-4 exceptions.
        bond_14 = mm.CustomBondForce(_BEUTLER_BOND_EXPR)
        bond_14.addGlobalParameter("lam", lam_lj)
        bond_14.addGlobalParameter("alpha", softcore_alpha)
        bond_14.addPerBondParameter("sig")
        bond_14.addPerBondParameter("eps")
        for i, j in sorted(lig_14):
            s14 = 0.5 * (float(sigma_nm[i]) + float(sigma_nm[j]))
            e14 = lj_14_scale * float(np.sqrt(float(eps_kj[i]) * float(eps_kj[j])))
            bond_14.addBond(i, j, [s14, e14])
        system.addForce(bond_14)

    context = mm.Context(
        system,
        mm.VerletIntegrator(0.001 * unit.picosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    context.setPeriodicBoxVectors(*box_vecs)
    context.setPositions(positions_nm * unit.nanometer)
    state = context.getState(getEnergy=True, getForces=True)
    energy_kj = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    forces_kj_ang = (
        np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            dtype=np.float64,
        )
        * 0.1
    )
    return energy_kj, forces_kj_ang


@pytest.mark.reference
@pytest.mark.parametrize("annihilate", [False, True])
@pytest.mark.parametrize(
    ("lam_elec", "lam_lj"),
    [
        (1.0, 1.0),
        (0.5, 1.0),
        (0.0, 1.0),
        (0.0, 0.5),
        (0.0, 0.0),
    ],
)
def test_openmm_reference_parity_neutral_solvated_ligand(
    annihilate: bool,
    lam_elec: float,
    lam_lj: float,
):
    fx = _make_solvated_ligand_fixture(
        charged_ligand=False,
        use_dispersion_correction=True,
        lj_shift=False,
        switch_distance=None,
        n_waters=12,
    )
    state = AlchemicalState(lambda_electrostatics=lam_elec, lambda_lj=lam_lj)
    alch_terms = build_alchemical_force_terms(
        [fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        state=state,
        softcore_alpha=0.5,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    mlx_e, mlx_f = _eval_terms(alch_terms, fx["positions"], fx["cell"])
    omm_e, omm_f = _evaluate_openmm_alchemical_reference(
        fx,
        lam_elec=lam_elec,
        lam_lj=lam_lj,
        softcore_alpha=0.5,
        annihilate=annihilate,
    )

    assert abs(mlx_e - omm_e) <= 2.0e-3
    assert float(np.max(np.abs(mlx_f - omm_f))) <= 2.0e-2


@pytest.mark.reference
@pytest.mark.parametrize("annihilate", [False, True])
@pytest.mark.parametrize("lam_elec", [0.5, 0.0])
def test_openmm_reference_parity_charged_ligand_neutralizing_plasma(
    annihilate: bool,
    lam_elec: float,
):
    fx = _make_solvated_ligand_fixture(
        charged_ligand=True,
        use_dispersion_correction=True,
        lj_shift=False,
        switch_distance=None,
        n_waters=8,
    )
    state = AlchemicalState(lambda_electrostatics=lam_elec, lambda_lj=1.0)
    alch_terms = build_alchemical_force_terms(
        [fx["nonbonded"]],
        alchemical_atoms=fx["alchemical_atoms"],
        state=state,
        softcore_alpha=0.5,
        annihilate_electrostatics=annihilate,
        annihilate_sterics=annihilate,
    )
    assert alch_terms[0].pme_config.background_policy == "uniform_neutralizing_plasma"

    mlx_e, mlx_f = _eval_terms(alch_terms, fx["positions"], fx["cell"])
    omm_e, omm_f = _evaluate_openmm_alchemical_reference(
        fx,
        lam_elec=lam_elec,
        lam_lj=1.0,
        softcore_alpha=0.5,
        annihilate=annihilate,
    )

    assert abs(mlx_e - omm_e) <= 2.0e-3
    assert float(np.max(np.abs(mlx_f - omm_f))) <= 2.0e-2
