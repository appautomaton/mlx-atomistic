"""Torch-free BioEmu-2 feature builder, A3M parser, PDB writer, and geometry checks.

This module builds verified polymer and MSA inputs for running BioEmu-2 on any
canonical single-chain protein sequence in MLX without Torch. The seven
Chignolin residue templates match ``microsoft/bioemu2`` commit
``c87387a640c2a63d4a187f24c55e93552429903e``
(``src/bioemu2/assets/polymer_templates.pt``, SHA-256
``7cbef0f5625f3c17536c6324d9ded431b8de365522d8b5f18f4e1fe7f3ceb5b8``) and RCSB
wwPDB CCD ideal coordinates centered with ``OXT`` before stripping ``OXT``.
The remaining thirteen canonical amino acids use centered Engh and Huber ideal
heavy-atom templates in the same Boltz/BioEmu-2 33-token vocabulary.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

CHIGNOLIN_SEQUENCE = "GYDPETGTWG"
CHIGNOLIN_NUM_TOKENS = 10
CHIGNOLIN_NUM_ATOMS = 76
CHIGNOLIN_PADDED_ATOMS = 96
POLYMER_TEMPLATES_UPSTREAM_COMMIT = "c87387a640c2a63d4a187f24c55e93552429903e"
POLYMER_TEMPLATES_UPSTREAM_SHA256 = (
    "7cbef0f5625f3c17536c6324d9ded431b8de365522d8b5f18f4e1fe7f3ceb5b8"
)
METHOD_MODE_IDS: Mapping[str, int] = MappingProxyType({"structure": 7, "equilibrium": 4})
NUM_MSA_TOKENS = 33
NUM_CONTACT_CLASSES = 5
MSA_GAP_TOKEN_ID = 1
MSA_UNK_TOKEN_ID = 22
CANONICAL_AMINO_ACIDS: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)

_ELEMENT_SYMBOLS: Mapping[int, str] = MappingProxyType(
    {
        6: "C",
        7: "N",
        8: "O",
        15: "P",
        16: "S",
    }
)

_MAINCHAIN_BOND_WINDOWS: Mapping[tuple[str, str], tuple[float, float]] = MappingProxyType(
    {
        ("N", "CA"): (1.25, 1.70),
        ("CA", "C"): (1.35, 1.70),
        ("C", "O"): (0.95, 1.50),
    }
)
_PEPTIDE_BOND_WINDOW: tuple[float, float] = (1.05, 1.65)
_SIDECHAIN_BOND_WINDOWS: Mapping[tuple[str, str], tuple[float, float]] = MappingProxyType(
    {
        ("C", "C"): (1.10, 1.80),
        ("C", "N"): (1.10, 1.70),
        ("C", "O"): (1.00, 1.60),
        ("C", "S"): (1.45, 2.15),
    }
)
_SIDECHAIN_BONDS: Mapping[str, tuple[tuple[str, str], ...]] = MappingProxyType(
    {
        "GLY": (),
        "ALA": (("CA", "CB"),),
        "VAL": (
            ("CA", "CB"),
            ("CB", "CG1"),
            ("CB", "CG2"),
        ),
        "LEU": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD1"),
            ("CG", "CD2"),
        ),
        "ILE": (
            ("CA", "CB"),
            ("CB", "CG1"),
            ("CB", "CG2"),
            ("CG1", "CD1"),
        ),
        "SER": (
            ("CA", "CB"),
            ("CB", "OG"),
        ),
        "THR": (
            ("CA", "CB"),
            ("CB", "OG1"),
            ("CB", "CG2"),
        ),
        "CYS": (
            ("CA", "CB"),
            ("CB", "SG"),
        ),
        "MET": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "SD"),
            ("SD", "CE"),
        ),
        "PRO": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "N"),
        ),
        "ASP": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "OD1"),
            ("CG", "OD2"),
        ),
        "ASN": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "OD1"),
            ("CG", "ND2"),
        ),
        "GLU": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "OE1"),
            ("CD", "OE2"),
        ),
        "GLN": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "OE1"),
            ("CD", "NE2"),
        ),
        "LYS": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "CE"),
            ("CE", "NZ"),
        ),
        "ARG": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD"),
            ("CD", "NE"),
            ("NE", "CZ"),
            ("CZ", "NH1"),
            ("CZ", "NH2"),
        ),
        "HIS": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "ND1"),
            ("ND1", "CE1"),
            ("CE1", "NE2"),
            ("NE2", "CD2"),
            ("CD2", "CG"),
        ),
        "PHE": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD1"),
            ("CG", "CD2"),
            ("CD1", "CE1"),
            ("CD2", "CE2"),
            ("CE1", "CZ"),
            ("CE2", "CZ"),
        ),
        "TYR": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD1"),
            ("CG", "CD2"),
            ("CD1", "CE1"),
            ("CD2", "CE2"),
            ("CE1", "CZ"),
            ("CE2", "CZ"),
            ("CZ", "OH"),
        ),
        "TRP": (
            ("CA", "CB"),
            ("CB", "CG"),
            ("CG", "CD1"),
            ("CG", "CD2"),
            ("CD1", "NE1"),
            ("NE1", "CE2"),
            ("CD2", "CE2"),
            ("CD2", "CE3"),
            ("CE2", "CZ2"),
            ("CE3", "CZ3"),
            ("CZ2", "CH2"),
            ("CZ3", "CH2"),
        ),
    }
)


@dataclass(frozen=True)
class ResidueTemplate:
    """Verified heavy-atom template for a standard amino acid residue.

    Attributes:
        res_name: Three-letter wwPDB residue name.
        token_id: BioEmu-2 polymer token identifier.
        atom_names: Ordered heavy-atom names after stripping ``OXT``.
        elements: Atomic numbers corresponding to ``atom_names``.
        coords: Ideal heavy-atom coordinates of shape ``(num_atoms, 3)`` in
            angstroms, centered with ``OXT`` before stripping ``OXT``.
    """

    res_name: str
    token_id: int
    atom_names: tuple[str, ...]
    elements: tuple[int, ...]
    coords: tuple[tuple[float, float, float], ...]


CHIGNOLIN_RESIDUE_TEMPLATES: Mapping[str, ResidueTemplate] = MappingProxyType(
    {
        "GLY": ResidueTemplate(
            res_name="GLY",
            token_id=9,
            atom_names=("N", "CA", "C", "O"),
            elements=(7, 6, 6, 8),
            coords=(
                (1.9174000024795532, 0.09380000084638596, -0.023600000888109207),
                (0.7473999857902527, -0.795199990272522, 0.002400000113993883),
                (-0.5116000175476074, 0.03280000016093254, 0.005400000140070915),
                (-0.4426000118255615, 1.238800048828125, -0.012600000016391277),
            ),
        ),
        "TYR": ResidueTemplate(
            res_name="TYR",
            token_id=20,
            atom_names=(
                "N",
                "CA",
                "C",
                "O",
                "CB",
                "CG",
                "CD1",
                "CD2",
                "CE1",
                "CE2",
                "CZ",
                "OH",
            ),
            elements=(7, 6, 6, 8, 6, 6, 6, 6, 6, 6, 6, 8),
            coords=(
                (1.3270000219345093, 0.9633076786994934, 1.5116153955459595),
                (-0.010999999940395355, 0.44030770659446716, 1.8176153898239136),
                (-0.09600000083446503, 0.1053076907992363, 3.2846152782440186),
                (0.8930000066757202, -0.24269230663776398, 3.882615327835083),
                (-0.2669999897480011, -0.8196923136711121, 0.9906153678894043),
                (-0.18199999630451202, -0.4846923053264618, -0.4753846228122711),
                (1.0290000438690186, -0.5776923298835754, -1.1353845596313477),
                (-1.3170000314712524, -0.09069230407476425, -1.1603846549987793),
                (1.1100000143051147, -0.2706923186779022, -2.479384660720825),
                (-1.2400000095367432, 0.2213076949119568, -2.503384590148926),
                (-0.02500000037252903, 0.12930768728256226, -3.168384552001953),
                (0.050999999046325684, 0.43130770325660706, -4.490384578704834),
            ),
        ),
        "ASP": ResidueTemplate(
            res_name="ASP",
            token_id=5,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
            elements=(7, 6, 6, 8, 6, 6, 8, 8),
            coords=(
                (-0.3186666667461395, 1.684333324432373, 0.0685555562376976),
                (-0.4716666638851166, 0.2823333442211151, -0.3414444327354431),
                (-1.8696666955947876, -0.1836666613817215, -0.026444444432854652),
                (-2.5356667041778564, 0.4113333225250244, 0.7885555624961853),
                (0.5373333096504211, -0.5836666822433472, 0.41555556654930115),
                (1.9363332986831665, -0.19866666197776794, 0.006555555388331413),
                (2.1073334217071533, 0.6773333549499512, -0.8074444532394409),
                (2.990333318710327, -0.8296666741371155, 0.5455555319786072),
            ),
        ),
        "PRO": ResidueTemplate(
            res_name="PRO",
            token_id=16,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD"),
            elements=(7, 6, 6, 8, 6, 6, 6),
            coords=(
                (-0.7597500085830688, 1.109874963760376, 0.25824999809265137),
                (0.0572500005364418, -0.10512500256299973, 0.5132499933242798),
                (1.4642499685287476, 0.09287499636411667, 0.00925000011920929),
                (1.7062499523162842, 0.9818750023841858, -0.7727500200271606),
                (-0.6467499732971191, -1.2251249551773071, -0.28174999356269836),
                (-2.106750011444092, -0.7511249780654907, -0.4347499907016754),
                (-2.161750078201294, 0.6158750057220459, 0.28025001287460327),
            ),
        ),
        "GLU": ResidueTemplate(
            res_name="GLU",
            token_id=8,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
            elements=(7, 6, 6, 8, 6, 6, 6, 8, 8),
            coords=(
                (1.1904000043869019, 1.8559000492095947, -0.12549999356269836),
                (1.1294000148773193, 0.5038999915122986, 0.44449999928474426),
                (2.3554000854492188, -0.2711000144481659, 0.032499998807907104),
                (3.0013999938964844, 0.08489999920129776, -0.9244999885559082),
                (-0.12160000205039978, -0.2110999971628189, -0.07050000131130219),
                (-1.3686000108718872, 0.5059000253677368, 0.45249998569488525),
                (-2.601599931716919, -0.1981000006198883, -0.054499998688697815),
                (-2.4935998916625977, -1.1720999479293823, -0.7615000009536743),
                (-3.8196001052856445, 0.2578999996185303, 0.2784999907016754),
            ),
        ),
        "THR": ResidueTemplate(
            res_name="THR",
            token_id=18,
            atom_names=("N", "CA", "C", "O", "CB", "OG1", "CG2"),
            elements=(7, 6, 6, 8, 6, 8, 6),
            coords=(
                (1.550374984741211, -0.6777499914169312, 0.4259999990463257),
                (0.12937499582767487, -0.6817499995231628, 0.052000001072883606),
                (-0.030625000596046448, -0.06575000286102295, -1.312999963760376),
                (0.7393749952316284, 0.7852500081062317, -1.687000036239624),
                (-0.6676250100135803, 0.12825000286102295, 1.0750000476837158),
                (-0.18562500178813934, 1.472249984741211, 1.0989999771118164),
                (-0.5036249756813049, -0.49674999713897705, 2.4619998931884766),
            ),
        ),
        "TRP": ResidueTemplate(
            res_name="TRP",
            token_id=19,
            atom_names=(
                "N",
                "CA",
                "C",
                "O",
                "CB",
                "CG",
                "CD1",
                "CD2",
                "NE1",
                "CE2",
                "CE3",
                "CZ2",
                "CZ3",
                "CH2",
            ),
            elements=(7, 6, 6, 8, 6, 6, 6, 6, 7, 6, 6, 6, 6, 6),
            coords=(
                (1.2826666831970215, 1.1294000148773193, 2.215266704559326),
                (-0.0033333334140479565, 0.4253999888896942, 2.1262667179107666),
                (-0.48533332347869873, 0.0843999981880188, 3.5132665634155273),
                (0.312666654586792, -0.12160000205039978, 4.396266460418701),
                (0.17266666889190674, -0.8596000075340271, 1.3172667026519775),
                (0.6546666622161865, -0.5175999999046326, -0.0687333345413208),
                (1.9326666593551636, -0.40959998965263367, -0.4657333195209503),
                (-0.18133333325386047, -0.2476000040769577, -1.239733338356018),
                (1.9826666116714478, -0.08659999817609787, -1.7947332859039307),
                (0.7056666612625122, 0.02239999920129776, -2.2977333068847656),
                (-1.559333324432373, -0.20160000026226044, -1.458733320236206),
                (0.19466666877269745, 0.3224000036716461, -3.5557334423065186),
                (-2.0393333435058594, 0.09440000355243683, -2.702733278274536),
                (-1.1683332920074463, 0.3564000129699707, -3.7507333755493164),
            ),
        ),
    }
)

_EXTRA_CANONICAL_RESIDUE_TEMPLATES: Mapping[str, ResidueTemplate] = MappingProxyType(
    {
        "ALA": ResidueTemplate(
            res_name="ALA",
            token_id=2,
            atom_names=("N", "CA", "C", "O", "CB"),
            elements=(7, 6, 6, 8, 6),
            coords=(
                (-1.311976, 1.2559, 0.201445),
                (-0.786976, -0.1071, 0.201445),
                (0.738024, -0.1071, 0.201445),
                (1.368348, -1.16448, 0.201445),
                (-1.312931, -0.883878, -1.007226),
            ),
        ),
        "ARG": ResidueTemplate(
            res_name="ARG",
            token_id=3,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
            elements=(7, 6, 6, 8, 6, 6, 6, 7, 6, 7, 7),
            coords=(
                (0.98727, 2.423531, 1.527839),
                (1.51227, 1.060531, 1.527839),
                (3.03727, 1.060531, 1.527839),
                (3.667595, 0.003151, 1.527839),
                (0.986315, 0.283752, 0.319168),
                (-0.517125, 0.060318, 0.33132),
                (-0.974994, -0.715144, -0.893186),
                (-2.418193, -0.935999, -0.892586),
                (-3.074727, -1.586637, -1.847507),
                (-2.421287, -2.085678, -2.887819),
                (-4.389151, -1.742644, -1.768587),
            ),
        ),
        "ASN": ResidueTemplate(
            res_name="ASN",
            token_id=4,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
            elements=(7, 6, 6, 8, 6, 6, 8, 7),
            coords=(
                (-0.240037, 1.64374, 0.530234),
                (0.284963, 0.28074, 0.530234),
                (1.809963, 0.28074, 0.530234),
                (2.440288, -0.77664, 0.530234),
                (-0.240992, -0.496038, -0.678437),
                (-1.742575, -0.699346, -0.631837),
                (-2.409144, -0.261423, 0.305857),
                (-2.279918, -1.366272, -1.646753),
            ),
        ),
        "CYS": ResidueTemplate(
            res_name="CYS",
            token_id=6,
            atom_names=("N", "CA", "C", "O", "CB", "SG"),
            elements=(7, 6, 6, 8, 6, 16),
            coords=(
                (-0.869036, 1.420798, 0.344445),
                (-0.344036, 0.057798, 0.344445),
                (1.180964, 0.057798, 0.344445),
                (1.811289, -0.999582, 0.344445),
                (-0.869991, -0.71898, -0.864226),
                (-2.657644, -0.989388, -0.857999),
            ),
        ),
        "GLN": ResidueTemplate(
            res_name="GLN",
            token_id=7,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
            elements=(7, 6, 6, 8, 6, 6, 6, 8, 7),
            coords=(
                (0.011172, 1.991906, 1.056002),
                (0.536172, 0.628906, 1.056002),
                (2.061172, 0.628906, 1.056002),
                (2.691497, -0.428473, 1.056002),
                (0.010217, -0.147872, -0.152669),
                (-1.493222, -0.371306, -0.140518),
                (-1.977289, -1.143335, -1.35209),
                (-1.186244, -1.520117, -2.216755),
                (-3.282135, -1.38128, -1.417978),
            ),
        ),
        "HIS": ResidueTemplate(
            res_name="HIS",
            token_id=10,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
            elements=(7, 6, 6, 8, 6, 6, 7, 6, 6, 7),
            coords=(
                (0.475408, 1.866244, 0.610098),
                (1.000408, 0.503244, 0.610098),
                (2.525408, 0.503244, 0.610098),
                (3.155733, -0.554136, 0.610098),
                (0.474453, -0.273535, -0.598573),
                (-1.006733, -0.489741, -0.579794),
                (-1.614062, -1.411995, 0.244513),
                (-2.002737, 0.097238, -1.284598),
                (-2.91838, -1.380865, 0.044048),
                (-3.182394, -0.4767, -0.876088),
            ),
        ),
        "ILE": ResidueTemplate(
            res_name="ILE",
            token_id=11,
            atom_names=("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
            elements=(7, 6, 6, 8, 6, 6, 6, 6),
            coords=(
                (-0.512835, 1.639574, 1.082045),
                (0.012165, 0.276574, 1.082045),
                (1.537165, 0.276574, 1.082045),
                (2.167489, -0.780805, 1.082045),
                (-0.513791, -0.500204, -0.126627),
                (-0.088266, 0.181858, -1.428403),
                (-2.032863, -0.568810, -0.092636),
                (-0.569062, -0.524761, -2.680513),
            ),
        ),
        "LEU": ResidueTemplate(
            res_name="LEU",
            token_id=12,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
            elements=(7, 6, 6, 8, 6, 6, 6, 6),
            coords=(
                (-0.280047, 1.810349, 0.567888),
                (0.244953, 0.447349, 0.567888),
                (1.769953, 0.447349, 0.567888),
                (2.400278, -0.61003, 0.567888),
                (-0.281002, -0.329429, -0.640784),
                (-1.789349, -0.582971, -0.6796),
                (-2.189389, -1.253478, -1.988403),
                (-2.212838, -1.490248, 0.469348),
            ),
        ),
        "LYS": ResidueTemplate(
            res_name="LYS",
            token_id=13,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
            elements=(7, 6, 6, 8, 6, 6, 6, 6, 7),
            coords=(
                (0.304467, 2.049225, 1.077471),
                (0.829467, 0.686225, 1.077471),
                (2.354467, 0.686225, 1.077471),
                (2.984792, -0.371154, 1.077471),
                (0.303512, -0.090553, -0.1312),
                (-1.201421, -0.310225, -0.11212),
                (-1.674297, -1.084962, -1.331371),
                (-3.177409, -1.303043, -1.310012),
                (-3.645531, -2.061722, -2.502651),
            ),
        ),
        "MET": ResidueTemplate(
            res_name="MET",
            token_id=14,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
            elements=(7, 6, 6, 8, 6, 6, 16, 6),
            coords=(
                (-0.046598, 1.835084, 0.810967),
                (0.478402, 0.472084, 0.810967),
                (2.003402, 0.472084, 0.810967),
                (2.633727, -0.585296, 0.810967),
                (-0.047553, -0.304694, -0.397704),
                (-1.551654, -0.522919, -0.376332),
                (-2.142105, -1.440239, -1.811846),
                (-3.898511, -1.511946, -1.468953),
            ),
        ),
        "PHE": ResidueTemplate(
            res_name="PHE",
            token_id=15,
            atom_names=("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
            elements=(7, 6, 6, 8, 6, 6, 6, 6, 6, 6, 6),
            coords=(
                (0.777609, 1.907528, 0.686607),
                (1.302609, 0.544528, 0.686607),
                (2.827609, 0.544528, 0.686607),
                (3.457934, -0.512852, 0.686607),
                (0.776654, -0.232251, -0.522064),
                (-0.709479, -0.449179, -0.503223),
                (-1.565285, 0.471009, -1.083143),
                (-1.251927, -1.573467, 0.094425),
                (-2.932685, 0.271411, -1.065807),
                (-2.619327, -1.773064, 0.111761),
                (-3.45881, -0.856476, -0.464985),
            ),
        ),
        "SER": ResidueTemplate(
            res_name="SER",
            token_id=17,
            atom_names=("N", "CA", "C", "O", "CB", "OG"),
            elements=(7, 6, 6, 8, 6, 8),
            coords=(
                (-1.193715, 1.302178, 0.517893),
                (-0.668715, -0.060822, 0.517893),
                (0.856285, -0.060822, 0.517893),
                (1.48661, -1.118202, 0.517893),
                (-1.19467, -0.837601, -0.690779),
                (-0.709567, -0.277667, -1.898685),
            ),
        ),
        "VAL": ResidueTemplate(
            res_name="VAL",
            token_id=21,
            atom_names=("N", "CA", "C", "O", "CB", "CG1", "CG2"),
            elements=(7, 6, 6, 8, 6, 6, 6),
            coords=(
                (-0.8618, 1.66365, 0.449272),
                (-0.3368, 0.30065, 0.449272),
                (1.1882, 0.30065, 0.449272),
                (1.818525, -0.756729, 0.449272),
                (-0.862755, -0.476128, -0.759399),
                (-0.314253, -1.900144, -0.759399),
                (-2.386806, -0.546358, -0.727564),
            ),
        ),
    }
)

CANONICAL_RESIDUE_TEMPLATES: Mapping[str, ResidueTemplate] = MappingProxyType(
    {**CHIGNOLIN_RESIDUE_TEMPLATES, **_EXTRA_CANONICAL_RESIDUE_TEMPLATES}
)

LETTER_TO_RESNAME: Mapping[str, str] = MappingProxyType(
    {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "Q": "GLN",
        "E": "GLU",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
)
LETTER_TO_TOKEN_ID: Mapping[str, int] = MappingProxyType(
    {
        letter: CANONICAL_RESIDUE_TEMPLATES[res].token_id
        for letter, res in LETTER_TO_RESNAME.items()
    }
)
_AMBIGUOUS_MSA_LETTERS: frozenset[str] = frozenset({"B", "Z", "U", "O", "J"})
MSA_LETTER_TO_TOKEN_ID: Mapping[str, int] = MappingProxyType(
    {
        **LETTER_TO_TOKEN_ID,
        "-": MSA_GAP_TOKEN_ID,
        "X": MSA_UNK_TOKEN_ID,
        **dict.fromkeys(_AMBIGUOUS_MSA_LETTERS, MSA_UNK_TOKEN_ID),
    }
)


def encode_atom_name(name: str, max_pad: int = 4) -> list[int]:
    """Encode an ASCII atom name as ``ord(c) - 32`` zero-padded integers.

    Args:
        name: Heavy-atom name to encode.
        max_pad: Target length of the zero-padded integer list.

    Returns:
        Integer list of length ``max_pad``.

    Raises:
        ValueError: If ``max_pad`` is negative, ``name`` exceeds ``max_pad``,
            or ``name`` contains non-printable ASCII characters.
    """
    if max_pad < 0:
        raise ValueError(f"max_pad must be non-negative, got {max_pad}.")
    if len(name) > max_pad:
        raise ValueError(f"Atom name {name!r} exceeds max_pad={max_pad}.")
    encoded: list[int] = []
    for char in name:
        code = ord(char)
        if code < 32 or code > 126:
            raise ValueError(f"Atom name {name!r} contains non-printable character {char!r}.")
        encoded.append(code - 32)
    encoded.extend([0] * (max_pad - len(encoded)))
    return encoded


def decode_atom_name(encoded: Sequence[int]) -> str:
    """Decode zero-padded ``ord(c) - 32`` integers back into an atom name.

    Args:
        encoded: Sequence of non-negative encoded atom-name integers.

    Returns:
        Decoded atom name string with zero padding removed.

    Raises:
        ValueError: If any entry is outside ``[0, 94]``.
    """
    chars: list[str] = []
    for raw_code in encoded:
        value = int(raw_code)
        if value < 0 or value > 94:
            raise ValueError(f"Encoded atom-name code {value} is outside [0, 94].")
        if value > 0:
            chars.append(chr(value + 32))
    return "".join(chars)


@dataclass(frozen=True)
class BioEmu2Features:
    """Batch-size-1 NumPy feature bundle for BioEmu-2 inference.

    Attributes:
        sequence: One-letter amino acid sequence.
        residue_names: Three-letter residue names for each token.
        atom_names: Heavy-atom names in model order.
        atom_elements: Atomic numbers aligned with ``atom_names``.
        atom_residue_indices: Zero-based residue index for each heavy atom.
        num_tokens: Number of polymer tokens.
        num_atoms: Number of real heavy atoms before padding.
        num_atoms_padded: Total padded atom count divisible by the window size.
        template_coords: Ideal reference coordinates, shape ``(1, N_pad, 3)``.
        charge: Formal charges, shape ``(1, N_pad)``.
        element: Atomic numbers padded with 0, shape ``(1, N_pad)``.
        name_encoding: Encoded atom names, shape ``(1, N_pad, 4)``.
        ref_space_uid: Residue indices padded with -1, shape ``(1, N_pad)``.
        atom_pad_mask: Real-atom boolean mask, shape ``(1, N_pad)``.
        atom_mask: Valid-atom boolean mask, shape ``(1, N_pad)``.
        token_idx_at_atom: Token indices padded with -1, shape ``(1, N_pad)``.
        token_pad_mask: Valid-token boolean mask, shape ``(1, T)``.
        token_center_atom_index: ``CA`` atom indices, shape ``(1, T)``.
        res_type: Polymer token IDs, shape ``(1, T)``.
        residue_index: Zero-based residue indices, shape ``(1, T)``.
        asym_id: Chain identifiers, shape ``(1, T)``.
        entity_id: Entity identifiers, shape ``(1, T)``.
        sym_id: Symmetry copy identifiers, shape ``(1, T)``.
        pocket_feature: Pocket conditioning feature, shape ``(1, T)``.
        method_feature: Inference mode identifier feature, shape ``(1, T)``.
        token_bonds: Pairwise token bond matrix, shape ``(1, T, T, 1)``.
        contact_conditioning: Contact class conditioning, shape ``(1, T, T, 5)``.
        contact_threshold: Contact distance thresholds, shape ``(1, T, T)``.
        msa: One-hot MSA tensor, shape ``(1, M, T, 33)``.
        msa_mask: MSA valid-entry mask, shape ``(1, M, T)``.
        msa_paired: MSA pairing indicators, shape ``(1, M, T)``.
        has_deletion: MSA deletion indicator tensor, shape ``(1, M, T)``.
        deletion_value: MSA deletion count tensor, shape ``(1, M, T)``.
        deletion_mean: Mean deletion values per token, shape ``(1, T)``.
        profile: Mean MSA sequence profile, shape ``(1, T, 33)``.
        coords_cond: Conditioning coordinates, shape ``(1, N_pad, 3)``.
        is_dynamics_conditioned: Dynamics conditioning flag, shape ``(1, 1)``.
        dt: Dynamics timestep in conditioning units, shape ``(1, 1)``.
    """

    sequence: str
    residue_names: tuple[str, ...]
    atom_names: tuple[str, ...]
    atom_elements: tuple[int, ...]
    atom_residue_indices: tuple[int, ...]
    num_tokens: int
    num_atoms: int
    num_atoms_padded: int
    template_coords: np.ndarray
    charge: np.ndarray
    element: np.ndarray
    name_encoding: np.ndarray
    ref_space_uid: np.ndarray
    atom_pad_mask: np.ndarray
    atom_mask: np.ndarray
    token_idx_at_atom: np.ndarray
    token_pad_mask: np.ndarray
    token_center_atom_index: np.ndarray
    res_type: np.ndarray
    residue_index: np.ndarray
    asym_id: np.ndarray
    entity_id: np.ndarray
    sym_id: np.ndarray
    pocket_feature: np.ndarray
    method_feature: np.ndarray
    token_bonds: np.ndarray
    contact_conditioning: np.ndarray
    contact_threshold: np.ndarray
    msa: np.ndarray
    msa_mask: np.ndarray
    msa_paired: np.ndarray
    has_deletion: np.ndarray
    deletion_value: np.ndarray
    deletion_mean: np.ndarray
    profile: np.ndarray
    coords_cond: np.ndarray
    is_dynamics_conditioned: np.ndarray
    dt: np.ndarray


def validate_protein_sequence(sequence: str) -> str:
    """Validate and normalize a single-chain canonical protein sequence.

    Args:
        sequence: One-letter amino acid sequence string.

    Returns:
        Normalized uppercase sequence containing only the 20 canonical
        one-letter amino acid codes.

    Raises:
        ValueError: If ``sequence`` is not a string, is empty, or contains any
            character outside the 20 canonical one-letter amino acids.
    """
    if not isinstance(sequence, str):
        raise ValueError(f"sequence must be a string, got {type(sequence).__name__}.")
    normalized = sequence.strip().upper()
    if not normalized:
        raise ValueError("sequence must be a non-empty canonical protein sequence.")
    invalid = sorted({ch for ch in normalized if ch not in LETTER_TO_RESNAME})
    if invalid:
        raise ValueError(
            f"sequence contains unsupported amino acid characters: {invalid}. "
            "Expected only the 20 canonical one-letter codes."
        )
    return normalized


def _strip_a3m_insertions(raw_sequence: str) -> tuple[str, list[int]]:
    """Strip lowercase A3M insertion columns and return per-column deletion counts."""
    aligned_chars: list[str] = []
    deletions: list[int] = []
    pending = 0
    for ch in raw_sequence:
        if "a" <= ch <= "z":
            pending += 1
            continue
        if ch == ".":
            continue
        aligned_chars.append(ch)
        deletions.append(pending)
        pending = 0
    return "".join(aligned_chars), deletions


def load_a3m_msa(
    path: str | Path,
    *,
    max_sequences: int | None = None,
    preserve_insertions: bool = True,
) -> tuple[str, list[str]]:
    """Parse an A3M or FASTA multiple sequence alignment in pure Python.

    Removes ``.`` padding characters, verifies that every aligned row matches
    the query length, preserves gaps ``-`` and unknown residues ``X``
    (normalizing ambiguous uppercase codes ``B, Z, U, O, J`` to ``X``), and by
    default retains lowercase A3M insertion letters so downstream
    ``build_bioemu2_features`` computes exact deletion features.

    Args:
        path: Path to the ``.a3m`` or aligned FASTA file.
        max_sequences: Optional maximum number of alignment rows to return,
            including the query sequence in row 0.
        preserve_insertions: When ``True`` (default), keep lowercase A3M
            insertion letters in returned MSA rows so ``build_bioemu2_features``
            populates ``has_deletion``, ``deletion_value``, and
            ``deletion_mean``. When ``False``, strip lowercase insertions so
            every returned row has exact length ``len(query_sequence)``.

    Returns:
        Tuple ``(query_sequence, msa_sequences)`` where ``query_sequence`` is
        the canonical uppercase query string and ``msa_sequences`` is the list
        of aligned MSA strings starting with ``query_sequence``.

    Raises:
        ValueError: If ``max_sequences`` is invalid, the file is empty or
            malformed, the query contains non-canonical characters, or any
            alignment row has a mismatched length or invalid symbol.
    """
    if max_sequences is not None:
        if (
            isinstance(max_sequences, (bool, np.bool_))
            or not isinstance(max_sequences, (int, np.integer))
            or int(max_sequences) < 1
        ):
            raise ValueError(
                f"max_sequences must be a positive integer or None, got {max_sequences!r}."
            )
        limit: int | None = int(max_sequences)
    else:
        limit = None

    text = Path(path).read_text(encoding="utf-8")
    raw_records: list[tuple[str, str]] = []
    current_header: str | None = None
    current_parts: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.replace("\x00", "").strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if current_header is not None:
                raw_records.append((current_header, "".join(current_parts)))
                if limit is not None and len(raw_records) >= limit:
                    current_header = None
                    current_parts = []
                    break
            current_header = line[1:].strip() or f"seq_{len(raw_records)}"
            current_parts = []
        else:
            if current_header is None:
                raise ValueError("A3M file must begin with a '>' header record before sequences.")
            current_parts.append(line)

    if current_header is not None and (limit is None or len(raw_records) < limit):
        raw_records.append((current_header, "".join(current_parts)))

    if not raw_records:
        raise ValueError("A3M file contains no sequence records.")

    raw_query_header, raw_query_seq = raw_records[0]
    aligned_query, _ = _strip_a3m_insertions(raw_query_seq)
    if not aligned_query:
        raise ValueError(
            f"Query sequence {raw_query_header!r} is empty after stripping insertions."
        )
    query_sequence = validate_protein_sequence(aligned_query)
    query_len = len(query_sequence)

    msa_sequences: list[str] = [query_sequence]
    for row_idx, (header, raw_seq) in enumerate(raw_records[1:], start=1):
        normalized_chars: list[str] = []
        aligned_count = 0
        for ch in raw_seq:
            if ch == ".":
                continue
            if "a" <= ch <= "z":
                if preserve_insertions:
                    normalized_chars.append(ch)
                continue
            if ch in LETTER_TO_RESNAME or ch in ("-", "X"):
                normalized_chars.append(ch)
                aligned_count += 1
            elif ch in _AMBIGUOUS_MSA_LETTERS:
                normalized_chars.append("X")
                aligned_count += 1
            else:
                raise ValueError(
                    f"MSA row {row_idx} ({header!r}) contains invalid aligned character {ch!r}."
                )
        if aligned_count != query_len:
            raise ValueError(
                f"MSA row {row_idx} ({header!r}) has aligned length {aligned_count}, "
                f"expected query length {query_len}."
            )
        msa_sequences.append("".join(normalized_chars))

    return query_sequence, msa_sequences


def build_bioemu2_features(
    sequence: str,
    *,
    msa_sequences: Sequence[str] | None = None,
    mode: str = "structure",
    window_size: int = 32,
    padded_atoms: int | None = None,
) -> BioEmu2Features:
    """Build batch-size-1 BioEmu-2 features for any canonical protein sequence.

    Args:
        sequence: Canonical single-chain one-letter amino acid sequence.
        msa_sequences: Optional sequence of aligned MSA rows (or raw A3M rows
            with lowercase insertions). When omitted, builds a query-only
            single-row MSA ``[sequence]``.
        mode: Inference mode name, either ``"structure"`` (ID 7) or
            ``"equilibrium"`` (ID 4).
        window_size: Atom-attention window size used to validate padding.
        padded_atoms: Optional explicit padded atom count. When omitted, pads
            the total heavy-atom count up to the next multiple of
            ``window_size``.

    Returns:
        Frozen ``BioEmu2Features`` instance containing float32, int32, and bool
        NumPy arrays with batch size 1.

    Raises:
        ValueError: If ``sequence``, ``msa_sequences``, ``mode``,
            ``window_size``, or ``padded_atoms`` is invalid.
    """
    clean_seq = validate_protein_sequence(sequence)
    if mode not in METHOD_MODE_IDS:
        supported = ", ".join(sorted(METHOD_MODE_IDS))
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of: {supported}.")
    if (
        isinstance(window_size, (bool, np.bool_))
        or not isinstance(window_size, (int, np.integer))
        or int(window_size) <= 0
    ):
        raise ValueError(f"window_size must be positive, got {window_size}.")
    win_size = int(window_size)

    templates = [CANONICAL_RESIDUE_TEMPLATES[LETTER_TO_RESNAME[letter]] for letter in clean_seq]
    num_tokens = len(clean_seq)
    num_atoms = sum(len(tmpl.atom_names) for tmpl in templates)

    if padded_atoms is None:
        num_atoms_padded = ((num_atoms + win_size - 1) // win_size) * win_size
    else:
        if (
            isinstance(padded_atoms, (bool, np.bool_))
            or not isinstance(padded_atoms, (int, np.integer))
        ):
            raise ValueError(f"padded_atoms must be an integer or None, got {padded_atoms!r}.")
        pad_val = int(padded_atoms)
        if pad_val < num_atoms:
            raise ValueError(
                f"padded_atoms must be at least {num_atoms}, got {pad_val}."
            )
        if pad_val % win_size != 0:
            raise ValueError(
                f"padded_atoms ({pad_val}) must be divisible by window_size ({win_size})."
            )
        num_atoms_padded = pad_val

    method_id = METHOD_MODE_IDS[mode]

    residue_names: list[str] = []
    atom_names: list[str] = []
    atom_elements: list[int] = []
    atom_residue_indices: list[int] = []
    token_center_atom_index = np.zeros((1, num_tokens), dtype=np.int32)
    res_type = np.zeros((1, num_tokens), dtype=np.int32)

    template_coords = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    charge = np.zeros((1, num_atoms_padded), dtype=np.float32)
    element = np.zeros((1, num_atoms_padded), dtype=np.int32)
    name_encoding = np.zeros((1, num_atoms_padded, 4), dtype=np.int32)
    ref_space_uid = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    token_idx_at_atom = np.full((1, num_atoms_padded), -1, dtype=np.int32)
    atom_pad_mask = np.zeros((1, num_atoms_padded), dtype=bool)
    atom_mask = np.zeros((1, num_atoms_padded), dtype=bool)

    offset = 0
    for token_idx, template in enumerate(templates):
        n_res_atoms = len(template.atom_names)
        end = offset + n_res_atoms

        residue_names.append(template.res_name)
        res_type[0, token_idx] = template.token_id
        token_center_atom_index[0, token_idx] = offset + template.atom_names.index("CA")

        atom_names.extend(template.atom_names)
        atom_elements.extend(template.elements)
        atom_residue_indices.extend([token_idx] * n_res_atoms)

        template_coords[0, offset:end, :] = np.asarray(template.coords, dtype=np.float32)
        element[0, offset:end] = np.asarray(template.elements, dtype=np.int32)
        for local_idx, atom_name in enumerate(template.atom_names):
            name_encoding[0, offset + local_idx, :] = np.asarray(
                encode_atom_name(atom_name, max_pad=4),
                dtype=np.int32,
            )
        ref_space_uid[0, offset:end] = token_idx
        token_idx_at_atom[0, offset:end] = token_idx
        atom_pad_mask[0, offset:end] = True
        atom_mask[0, offset:end] = True
        offset = end

    token_pad_mask = np.ones((1, num_tokens), dtype=bool)
    residue_index = np.arange(num_tokens, dtype=np.int32)[None, :]
    asym_id = np.zeros((1, num_tokens), dtype=np.int32)
    entity_id = np.zeros((1, num_tokens), dtype=np.int32)
    sym_id = np.zeros((1, num_tokens), dtype=np.int32)
    pocket_feature = np.zeros((1, num_tokens), dtype=np.int32)
    method_feature = np.full((1, num_tokens), method_id, dtype=np.int32)

    token_bonds = np.zeros((1, num_tokens, num_tokens, 1), dtype=np.float32)
    contact_conditioning = np.zeros(
        (1, num_tokens, num_tokens, NUM_CONTACT_CLASSES),
        dtype=np.float32,
    )
    contact_conditioning[..., 0] = 1.0
    contact_threshold = np.zeros((1, num_tokens, num_tokens), dtype=np.float32)

    if msa_sequences is None:
        raw_msa_rows: Sequence[str] = (clean_seq,)
    else:
        if isinstance(msa_sequences, (str, bytes, bytearray)):
            raise ValueError(
                "msa_sequences must be a sequence of aligned strings, not a bare string."
            )
        raw_msa_rows = tuple(msa_sequences)
        if not raw_msa_rows:
            raise ValueError("msa_sequences must contain at least one aligned sequence.")

    num_seqs = len(raw_msa_rows)
    msa = np.zeros((1, num_seqs, num_tokens, NUM_MSA_TOKENS), dtype=np.float32)
    raw_deletions = np.zeros((num_seqs, num_tokens), dtype=np.float64)
    for row_idx, raw_row in enumerate(raw_msa_rows):
        if not isinstance(raw_row, str):
            raise ValueError(
                f"msa_sequences[{row_idx}] must be a string, got {type(raw_row).__name__}."
            )
        aligned_row, deletions = _strip_a3m_insertions(raw_row.strip())
        if len(aligned_row) != num_tokens:
            raise ValueError(
                f"msa_sequences[{row_idx}] has aligned length {len(aligned_row)}, "
                f"expected sequence length {num_tokens}."
            )
        raw_deletions[row_idx, :] = np.asarray(deletions, dtype=np.float64)
        for token_idx, ch in enumerate(aligned_row):
            token_id = MSA_LETTER_TO_TOKEN_ID.get(ch)
            if token_id is None:
                raise ValueError(
                    f"msa_sequences[{row_idx}] contains unsupported aligned character {ch!r}."
                )
            msa[0, row_idx, token_idx, token_id] = 1.0

    msa_mask = np.ones((1, num_seqs, num_tokens), dtype=bool)
    msa_paired = np.ones((1, num_seqs, num_tokens), dtype=np.float32)
    has_deletion = (raw_deletions > 0.0).astype(np.float32)[None, :, :]
    deletion_value = ((2.0 / np.pi) * np.arctan(raw_deletions / 3.0)).astype(np.float32)[
        None, :, :
    ]
    deletion_mean = (
        (2.0 / np.pi) * np.arctan(np.mean(raw_deletions, axis=0) / 3.0)
    ).astype(np.float32)[None, :]
    profile = np.mean(msa, axis=1, dtype=np.float64).astype(np.float32)

    coords_cond = np.zeros((1, num_atoms_padded, 3), dtype=np.float32)
    is_dynamics_conditioned = np.zeros((1, 1), dtype=bool)
    dt = np.zeros((1, 1), dtype=np.float32)

    return BioEmu2Features(
        sequence=clean_seq,
        residue_names=tuple(residue_names),
        atom_names=tuple(atom_names),
        atom_elements=tuple(atom_elements),
        atom_residue_indices=tuple(atom_residue_indices),
        num_tokens=num_tokens,
        num_atoms=num_atoms,
        num_atoms_padded=num_atoms_padded,
        template_coords=template_coords,
        charge=charge,
        element=element,
        name_encoding=name_encoding,
        ref_space_uid=ref_space_uid,
        atom_pad_mask=atom_pad_mask,
        atom_mask=atom_mask,
        token_idx_at_atom=token_idx_at_atom,
        token_pad_mask=token_pad_mask,
        token_center_atom_index=token_center_atom_index,
        res_type=res_type,
        residue_index=residue_index,
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        pocket_feature=pocket_feature,
        method_feature=method_feature,
        token_bonds=token_bonds,
        contact_conditioning=contact_conditioning,
        contact_threshold=contact_threshold,
        msa=msa,
        msa_mask=msa_mask,
        msa_paired=msa_paired,
        has_deletion=has_deletion,
        deletion_value=deletion_value,
        deletion_mean=deletion_mean,
        profile=profile,
        coords_cond=coords_cond,
        is_dynamics_conditioned=is_dynamics_conditioned,
        dt=dt,
    )


def build_chignolin_features(
    *,
    mode: str = "structure",
    window_size: int = 32,
    padded_atoms: int | None = None,
) -> BioEmu2Features:
    """Build verified batch-size-1 features for Chignolin (``GYDPETGTWG``).

    Args:
        mode: Inference mode name, either ``"structure"`` (ID 7) or
            ``"equilibrium"`` (ID 4).
        window_size: Atom-attention window size used to validate padding.
        padded_atoms: Optional explicit padded atom count. When omitted, pads
            ``76`` atoms up to the next multiple of ``window_size``.

    Returns:
        Frozen ``BioEmu2Features`` instance containing float32, int32, and bool
        NumPy arrays with batch size 1.

    Raises:
        ValueError: If ``mode`` is unsupported, ``window_size`` is not positive,
            or ``padded_atoms`` is smaller than 76 or not divisible by
            ``window_size``.
    """
    return build_bioemu2_features(
        CHIGNOLIN_SEQUENCE,
        mode=mode,
        window_size=window_size,
        padded_atoms=padded_atoms,
    )


def _extract_real_coords(features: BioEmu2Features, coords_angstrom: np.ndarray) -> np.ndarray:
    """Validate and slice heavy-atom coordinates as float64 ``(num_atoms, 3)``."""
    coords = np.asarray(coords_angstrom, dtype=np.float64)
    if coords.ndim == 3 and coords.shape[0] == 1:
        coords = coords[0]
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(
            f"Expected coordinates shaped (N, 3) or (1, N, 3), got {coords.shape}."
        )
    if coords.shape[0] not in (features.num_atoms, features.num_atoms_padded):
        raise ValueError(
            f"Expected {features.num_atoms} or {features.num_atoms_padded} atoms, "
            f"got {coords.shape[0]}."
        )
    return coords[: features.num_atoms]


def _format_pdb_atom_name(atom_name: str, element_symbol: str) -> str:
    """Format an atom name into PDB columns 13 through 16."""
    if len(atom_name) >= 4 or len(element_symbol) >= 2:
        return f"{atom_name:<4}"
    return f" {atom_name:<3}"


def format_heavy_atom_pdb(
    features: BioEmu2Features,
    coords_angstrom: np.ndarray,
    *,
    chain_id: str = "A",
    title: str = "BIOEMU2 MLX CHIGNOLIN",
) -> str:
    """Format heavy-atom coordinates as standard fixed-column PDB text.

    Args:
        features: Feature bundle describing residue and atom metadata.
        coords_angstrom: Coordinates in angstroms with shape ``(N, 3)``,
            ``(1, N, 3)``, ``(N_pad, 3)``, or ``(1, N_pad, 3)``.
        chain_id: Single printable ASCII character for the PDB chain column.
        title: Title text written to the ``TITLE`` record.

    Returns:
        Fixed-column PDB file content ending with a trailing newline.

    Raises:
        ValueError: If ``chain_id`` is invalid, coordinates are malformed,
            non-finite, or outside PDB ``%8.3f`` column bounds, or an atomic
            number is unsupported.
    """
    if len(chain_id) != 1 or not (32 <= ord(chain_id) <= 126):
        raise ValueError(f"chain_id must be a single printable ASCII character, got {chain_id!r}.")

    coords = _extract_real_coords(features, coords_angstrom)
    if not np.all(np.isfinite(coords)):
        raise ValueError("Coordinates must be finite to format a PDB file.")
    if np.any(coords < -999.999) or np.any(coords > 9999.999):
        raise ValueError("Coordinates exceed fixed-column PDB %8.3f bounds [-999.999, 9999.999].")

    clean_title = " ".join(title.splitlines()).strip()
    lines = [f"TITLE     {clean_title[:70]:<70}"]

    for atom_idx in range(features.num_atoms):
        serial = atom_idx + 1
        res_idx = features.atom_residue_indices[atom_idx]
        res_seq = res_idx + 1
        res_name = features.residue_names[res_idx]
        atom_name = features.atom_names[atom_idx]
        atomic_num = features.atom_elements[atom_idx]
        if atomic_num not in _ELEMENT_SYMBOLS:
            raise ValueError(f"Unsupported heavy-atom atomic number {atomic_num}.")
        elem_symbol = _ELEMENT_SYMBOLS[atomic_num]
        pdb_name = _format_pdb_atom_name(atom_name, elem_symbol)
        x, y, z = coords[atom_idx]
        lines.append(
            f"ATOM  {serial:5d} {pdb_name} {res_name:>3} {chain_id}{res_seq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}          {elem_symbol:>2}  "
        )

    last_res_idx = features.atom_residue_indices[features.num_atoms - 1]
    last_res_name = features.residue_names[last_res_idx]
    lines.append(
        f"TER   {features.num_atoms + 1:5d}      {last_res_name:>3} {chain_id}{last_res_idx + 1:4d}"
    )
    lines.append("END")
    return "\n".join(lines) + "\n"


def write_heavy_atom_pdb(
    path: str | Path,
    features: BioEmu2Features,
    coords_angstrom: np.ndarray,
    *,
    chain_id: str = "A",
    title: str = "BIOEMU2 MLX CHIGNOLIN",
) -> Path:
    """Atomically write heavy-atom coordinates to a PDB file.

    Args:
        path: Destination PDB file path.
        features: Feature bundle describing residue and atom metadata.
        coords_angstrom: Coordinates in angstroms with shape ``(N, 3)``,
            ``(1, N, 3)``, ``(N_pad, 3)``, or ``(1, N_pad, 3)``.
        chain_id: Single printable ASCII character for the PDB chain column.
        title: Title text written to the ``TITLE`` record.

    Returns:
        Destination ``Path`` after atomic replacement.
    """
    pdb_text = format_heavy_atom_pdb(
        features,
        coords_angstrom,
        chain_id=chain_id,
        title=title,
    )
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(pdb_text)
            handle.flush()
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


@dataclass(frozen=True)
class _BondSpec:
    """Covalent bond specification with its physical length window."""

    idx_a: int
    idx_b: int
    kind: str
    residue_index: int
    res_name: str
    atoms: tuple[str, str]
    window: tuple[float, float]


def _build_bond_graph(features: BioEmu2Features) -> tuple[list[_BondSpec], list[int]]:
    """Build covalent bond specifications and per-residue ``CA`` indices."""
    res_atom_maps: list[dict[str, int]] = [{} for _ in range(features.num_tokens)]
    for atom_idx in range(features.num_atoms):
        res_idx = features.atom_residue_indices[atom_idx]
        res_atom_maps[res_idx][features.atom_names[atom_idx]] = atom_idx

    bonds: list[_BondSpec] = []
    ca_indices: list[int] = []
    for res_idx in range(features.num_tokens):
        res_name = features.residue_names[res_idx]
        atom_map = res_atom_maps[res_idx]
        ca_indices.append(atom_map["CA"])

        for (atom_a, atom_b), window in _MAINCHAIN_BOND_WINDOWS.items():
            bonds.append(
                _BondSpec(
                    idx_a=atom_map[atom_a],
                    idx_b=atom_map[atom_b],
                    kind="mainchain",
                    residue_index=res_idx,
                    res_name=res_name,
                    atoms=(atom_a, atom_b),
                    window=window,
                )
            )

        if res_idx + 1 < features.num_tokens:
            next_res_name = features.residue_names[res_idx + 1]
            bonds.append(
                _BondSpec(
                    idx_a=atom_map["C"],
                    idx_b=res_atom_maps[res_idx + 1]["N"],
                    kind="peptide",
                    residue_index=res_idx,
                    res_name=f"{res_name}-{next_res_name}",
                    atoms=("C", "N"),
                    window=_PEPTIDE_BOND_WINDOW,
                )
            )

        sidechain_pairs = _SIDECHAIN_BONDS.get(res_name)
        if sidechain_pairs is None:
            raise ValueError(f"Unsupported residue {res_name!r} for sidechain bond graph.")
        for atom_a, atom_b in sidechain_pairs:
            idx_a = atom_map[atom_a]
            idx_b = atom_map[atom_b]
            elem_pair = tuple(
                sorted(
                    (
                        _ELEMENT_SYMBOLS[features.atom_elements[idx_a]],
                        _ELEMENT_SYMBOLS[features.atom_elements[idx_b]],
                    )
                )
            )
            window = _SIDECHAIN_BOND_WINDOWS.get(elem_pair)
            if window is None:
                raise ValueError(
                    f"No sidechain bond window for {res_name} bond ({atom_a}, {atom_b}) "
                    f"with elements {elem_pair}."
                )
            bonds.append(
                _BondSpec(
                    idx_a=idx_a,
                    idx_b=idx_b,
                    kind="sidechain",
                    residue_index=res_idx,
                    res_name=res_name,
                    atoms=(atom_a, atom_b),
                    window=window,
                )
            )
    return bonds, ca_indices


def _build_excluded_pairs(num_atoms: int, bonds: Sequence[_BondSpec]) -> set[tuple[int, int]]:
    """Collect all 1-2 bonded and 1-3 angle pairs for clash exclusion."""
    adjacency: list[set[int]] = [set() for _ in range(num_atoms)]
    for bond in bonds:
        adjacency[bond.idx_a].add(bond.idx_b)
        adjacency[bond.idx_b].add(bond.idx_a)

    excluded: set[tuple[int, int]] = set()
    for atom_i in range(num_atoms):
        neighbors = adjacency[atom_i]
        for atom_j in neighbors:
            if atom_i < atom_j:
                excluded.add((atom_i, atom_j))
            for atom_k in adjacency[atom_j]:
                if atom_k > atom_i:
                    excluded.add((atom_i, atom_k))
    return excluded


def evaluate_protein_geometry(
    features: BioEmu2Features,
    coords_angstrom: np.ndarray,
) -> dict[str, Any]:
    """Compute pure-NumPy heavy-atom protein geometry diagnostics.

    The covalent mainchain, peptide, and sidechain bond-length windows mirror
    upstream ``src/bioemu2/physicality.py`` across all 20 canonical amino acid
    residue types. The 1-2 and 1-3 excluded non-bonded clash checks (``< 1.2 A``
    and ``< 2.0 A``) are local heavy-atom diagnostics rather than an upstream
    physicality rule.

    Args:
        features: Feature bundle describing residue and atom metadata.
        coords_angstrom: Heavy-atom coordinates in angstroms with shape
            ``(N, 3)``, ``(1, N, 3)``, ``(N_pad, 3)``, or ``(1, N_pad, 3)``.

    Returns:
        Dictionary with finiteness, global shape metrics, covalent bond window
        counts and outliers, non-bonded clash counts, and overall pass status.
    """
    coords = _extract_real_coords(features, coords_angstrom)
    bonds, ca_indices = _build_bond_graph(features)
    num_atoms = features.num_atoms

    if not np.all(np.isfinite(coords)):
        return {
            "all_finite": False,
            "num_atoms": num_atoms,
            "centroid_norm_angstrom": None,
            "rg_angstrom": None,
            "termini_ca_dist_angstrom": None,
            "ca_ca_min_angstrom": None,
            "ca_ca_max_angstrom": None,
            "bonds_total": len(bonds),
            "bonds_in_window": 0,
            "bonds_out_of_window": len(bonds),
            "bond_outliers": [],
            "min_nonbonded_dist_angstrom": None,
            "severe_clashes_lt_1_2A": 0,
            "clashes_lt_2_0A": 0,
            "geometry_windows_passed": False,
        }

    centroid = coords.mean(axis=0)
    centroid_norm = float(np.linalg.norm(centroid))
    centered = coords - centroid
    rg = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))

    ca_coords = coords[ca_indices]
    termini_ca_dist = float(np.linalg.norm(ca_coords[-1] - ca_coords[0]))
    if len(ca_coords) >= 2:
        ca_steps = np.linalg.norm(ca_coords[1:] - ca_coords[:-1], axis=1)
        ca_ca_min: float | None = float(np.min(ca_steps))
        ca_ca_max: float | None = float(np.max(ca_steps))
    else:
        ca_ca_min = None
        ca_ca_max = None

    bonds_in_window = 0
    bond_outliers: list[dict[str, Any]] = []
    for bond in bonds:
        dist = float(np.linalg.norm(coords[bond.idx_b] - coords[bond.idx_a]))
        low, high = bond.window
        if low <= dist <= high:
            bonds_in_window += 1
        else:
            violation = max(low - dist, dist - high, 0.0)
            bond_outliers.append(
                {
                    "kind": bond.kind,
                    "residue_index": bond.residue_index,
                    "res_name": bond.res_name,
                    "atoms": bond.atoms,
                    "atom_indices": (bond.idx_a, bond.idx_b),
                    "distance_angstrom": dist,
                    "window_angstrom": bond.window,
                    "violation_angstrom": violation,
                }
            )
    bond_outliers.sort(key=lambda item: item["violation_angstrom"], reverse=True)
    bonds_out_of_window = len(bond_outliers)

    excluded_pairs = _build_excluded_pairs(num_atoms, bonds)
    nonbonded_mask = np.triu(np.ones((num_atoms, num_atoms), dtype=bool), k=1)
    if excluded_pairs:
        excl_rows, excl_cols = zip(*excluded_pairs, strict=True)
        nonbonded_mask[list(excl_rows), list(excl_cols)] = False
    deltas = coords[:, None, :] - coords[None, :, :]
    dist_matrix = np.linalg.norm(deltas, axis=-1)
    nonbonded_dists = dist_matrix[nonbonded_mask]
    if nonbonded_dists.size > 0:
        min_nonbonded_dist: float | None = float(np.min(nonbonded_dists))
        severe_clashes = int(np.count_nonzero(nonbonded_dists < 1.2))
        clashes_2a = int(np.count_nonzero(nonbonded_dists < 2.0))
    else:
        min_nonbonded_dist = None
        severe_clashes = 0
        clashes_2a = 0

    geometry_windows_passed = bonds_out_of_window == 0 and severe_clashes == 0
    return {
        "all_finite": True,
        "num_atoms": num_atoms,
        "centroid_norm_angstrom": centroid_norm,
        "rg_angstrom": rg,
        "termini_ca_dist_angstrom": termini_ca_dist,
        "ca_ca_min_angstrom": ca_ca_min,
        "ca_ca_max_angstrom": ca_ca_max,
        "bonds_total": len(bonds),
        "bonds_in_window": bonds_in_window,
        "bonds_out_of_window": bonds_out_of_window,
        "bond_outliers": bond_outliers,
        "min_nonbonded_dist_angstrom": min_nonbonded_dist,
        "severe_clashes_lt_1_2A": severe_clashes,
        "clashes_lt_2_0A": clashes_2a,
        "geometry_windows_passed": geometry_windows_passed,
    }
