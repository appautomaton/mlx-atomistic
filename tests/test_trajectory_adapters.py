from __future__ import annotations

import builtins
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from mlx_atomistic.io import TrajectoryRecord
from mlx_atomistic.prep.io import synthetic_prepared_system


def _tiny_record() -> TrajectoryRecord:
    positions = np.asarray(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.1, 0.0, 0.0], [1.2, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    zeros = np.zeros((2, 2, 3), dtype=np.float32)
    axis = np.asarray([0, 1], dtype=np.int32)
    time = np.asarray([0.0, 0.5], dtype=np.float32)
    values = np.zeros(2, dtype=np.float32)
    return TrajectoryRecord(
        sampled_positions=positions,
        sampled_velocities=zeros,
        sampled_steps=axis,
        sampled_time=time,
        diagnostic_steps=axis,
        diagnostic_time=time,
        potential_energy=values,
        kinetic_energy=values,
        total_energy=values,
        potential_energy_by_term={},
        temperature=values,
        pair_count=values.astype(np.int32),
        rebuild_count=values.astype(np.int32),
        constraint_max_error=values,
        symbols=("H", "O"),
        cell=None,
        metadata={},
    )


def _tiny_pdb(path: Path) -> None:
    path.write_text(
        """ATOM      1  H1  HOH A   1       0.000   0.000   0.000  1.00  0.00           H
ATOM      2  O   HOH A   1       1.000   0.000   0.000  1.00  0.00           O
END
"""
    )


def test_mdanalysis_missing_dependency_error(monkeypatch: pytest.MonkeyPatch):
    from mlx_atomistic.trajectory_adapters import (
        OptionalTrajectoryDependencyError,
        load_mdanalysis_universe,
    )

    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "MDAnalysis":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(OptionalTrajectoryDependencyError, match="uv sync --extra viz"):
        load_mdanalysis_universe("missing.pdb")


def test_mdtraj_writer_missing_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from mlx_atomistic.trajectory_adapters import (
        OptionalTrajectoryDependencyError,
        write_mdtraj_trajectory,
    )

    topology = tmp_path / "tiny.pdb"
    _tiny_pdb(topology)
    original_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "mdtraj":
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(OptionalTrajectoryDependencyError, match="uv sync --extra viz"):
        write_mdtraj_trajectory(topology, _tiny_record(), tmp_path / "tiny.dcd")


def test_trajectory_record_to_mdanalysis_preserves_shape(tmp_path: Path):
    pytest.importorskip("MDAnalysis")
    from mlx_atomistic.trajectory_adapters import trajectory_record_to_mdanalysis

    topology = tmp_path / "tiny.pdb"
    _tiny_pdb(topology)
    universe = trajectory_record_to_mdanalysis(topology, _tiny_record())

    assert len(universe.atoms) == 2
    assert len(universe.trajectory) == 2
    np.testing.assert_allclose(universe.trajectory[1].positions[1], [1.2, 0.0, 0.0])


def test_trajectory_record_to_mdtraj_converts_angstrom_to_nm(tmp_path: Path):
    pytest.importorskip("mdtraj")
    from mlx_atomistic.trajectory_adapters import trajectory_record_to_mdtraj

    topology = tmp_path / "tiny.pdb"
    _tiny_pdb(topology)
    trajectory = trajectory_record_to_mdtraj(topology, _tiny_record())

    assert trajectory.n_atoms == 2
    assert trajectory.n_frames == 2
    np.testing.assert_allclose(trajectory.xyz[1, 1], [0.12, 0.0, 0.0])


def test_write_mdtraj_trajectory_writes_dcd_and_xtc(tmp_path: Path):
    md = pytest.importorskip("mdtraj")
    from mlx_atomistic.trajectory_adapters import write_mdtraj_trajectory

    topology = tmp_path / "tiny.pdb"
    _tiny_pdb(topology)
    dcd_path = write_mdtraj_trajectory(topology, _tiny_record(), tmp_path / "tiny.dcd")
    xtc_path = write_mdtraj_trajectory(topology, _tiny_record(), tmp_path / "tiny.xtc")

    dcd = md.load(str(dcd_path), top=str(topology))
    xtc = md.load(str(xtc_path), top=str(topology))

    assert dcd.n_atoms == 2
    assert dcd.n_frames == 2
    assert xtc.n_atoms == 2
    assert xtc.n_frames == 2


def _prepared_frames():
    prepared = replace(
        synthetic_prepared_system(),
        chain_ids=np.array(["segAlpha", "segBeta"]),
        atom_names=np.array(["carbon1", "oxygen2"]),
        residue_names=np.array(["LIGAND", "LIGAND"]),
        residue_ids=np.array([100012, 100012]),
        cell_lengths=np.array([20.0, 30.0, 40.0]),
    )
    box = np.array([[20, 0, 0], [2, 30, 0], [3, -4, 40]], dtype=np.float32)
    record = replace(
        _tiny_record(),
        symbols=tuple(prepared.symbols),
        sampled_time=np.array([80.5, 80.625]),
        cell_history=np.stack([box, box * 2]),
        cell=prepared.cell_lengths,
    )
    return prepared, record


def test_prepared_mdanalysis_preserves_topology_cells_and_times():
    mda = pytest.importorskip("MDAnalysis")
    from mlx_atomistic.prep.notebook import make_mdanalysis_universe
    from mlx_atomistic.trajectory_adapters import trajectory_record_to_mdanalysis

    prepared, record = _prepared_frames()
    universe = trajectory_record_to_mdanalysis(prepared, record)
    assert isinstance(universe, mda.Universe)
    atoms = universe.atoms
    np.testing.assert_array_equal(atoms.ids, [1, 2])
    np.testing.assert_array_equal(atoms.names, prepared.atom_names)
    np.testing.assert_array_equal(atoms.types, prepared.atom_types)
    np.testing.assert_array_equal(atoms.elements, prepared.symbols)
    np.testing.assert_array_equal(atoms.chainIDs, prepared.chain_ids)
    np.testing.assert_array_equal(universe.segments.segids, prepared.chain_ids)
    np.testing.assert_array_equal(universe.residues.resids, prepared.residue_ids)
    np.testing.assert_array_equal(universe.residues.resnames, prepared.residue_names)
    np.testing.assert_array_equal(atoms.masses, prepared.masses)
    np.testing.assert_array_equal(atoms.charges, prepared.charges)
    np.testing.assert_array_equal(universe.bonds.indices, prepared.bonds)
    for i, frame in enumerate(universe.trajectory):
        assert frame.time == record.sampled_time[i]
        np.testing.assert_array_equal(frame.positions, record.sampled_positions[i])
        np.testing.assert_allclose(frame.triclinic_dimensions, record.cell_history[i], atol=1e-5)

    viewer = make_mdanalysis_universe(prepared, record.sampled_positions, dt=0.5)
    np.testing.assert_array_equal(viewer.dimensions, [20, 30, 40, 90, 90, 90])
    viewer.trajectory[1].positions[:] = 0
    assert universe.trajectory.frame == 0
    assert viewer.trajectory.time == 0.5
    assert np.any(record.sampled_positions[1])
    np.testing.assert_array_equal(universe.trajectory[1].positions, record.sampled_positions[1])


def test_prepared_mdtraj_preserves_identity_and_converts_both_length_arrays(monkeypatch):
    md = pytest.importorskip("mdtraj")
    from mlx_atomistic.trajectory_adapters import (
        mdtraj_topology_from_prepared,
        trajectory_record_to_mdtraj,
    )

    monkeypatch.setattr(md, "load", lambda *a, **kw: pytest.fail("opened a topology file"))
    prepared, record = _prepared_frames()
    topology = mdtraj_topology_from_prepared(prepared)
    assert isinstance(topology, md.Topology)
    assert [atom.serial for atom in topology.atoms] == [1, 2]
    assert [atom.name for atom in topology.atoms] == list(prepared.atom_names)
    assert [atom.element.symbol for atom in topology.atoms] == list(prepared.symbols)
    assert [chain.chain_id for chain in topology.chains] == list(prepared.chain_ids)
    assert [res.name for res in topology.residues] == list(prepared.residue_names)
    assert [res.resSeq for res in topology.residues] == list(prepared.residue_ids)
    assert [(a.index, b.index) for a, b in topology.bonds] == [(0, 1)]
    trajectory = trajectory_record_to_mdtraj(prepared, record)
    np.testing.assert_array_equal(trajectory.time, record.sampled_time)
    np.testing.assert_allclose(trajectory.xyz, record.sampled_positions / 10)
    np.testing.assert_allclose(trajectory.unitcell_vectors, record.cell_history / 10, atol=1e-6)
    trajectory.xyz[:] = 0
    trajectory.time[:] = 0
    assert np.any(record.sampled_positions)
    assert record.sampled_time[0] == 80.5


def test_prepared_adapters_guard_against_incompatible_records():
    from mlx_atomistic.trajectory_adapters import (
        trajectory_record_to_mdanalysis,
        trajectory_record_to_mdtraj,
    )

    prepared, record = _prepared_frames()
    for convert in (trajectory_record_to_mdanalysis, trajectory_record_to_mdtraj):
        with pytest.raises(ValueError, match="symbols"):
            convert(prepared, replace(record, symbols=record.symbols[::-1]))
        with pytest.raises(ValueError, match="cell_history"):
            convert(prepared, replace(record, cell_history=record.cell_history[0]))


def test_prepared_adapters_report_missing_optional_packages(monkeypatch):
    import sys

    from mlx_atomistic.trajectory_adapters import (
        OptionalTrajectoryDependencyError,
        trajectory_record_to_mdanalysis,
        trajectory_record_to_mdtraj,
    )

    prepared, record = _prepared_frames()
    monkeypatch.setitem(sys.modules, "MDAnalysis", None)
    monkeypatch.setitem(sys.modules, "mdtraj", None)
    for convert in (trajectory_record_to_mdanalysis, trajectory_record_to_mdtraj):
        with pytest.raises(OptionalTrajectoryDependencyError, match="viz extra"):
            convert(prepared, record)


def test_prepared_nanometer_record_with_static_cell_and_float32_times():
    pytest.importorskip("MDAnalysis")
    from mlx_atomistic.trajectory_adapters import trajectory_record_to_mdanalysis

    prepared, record = _prepared_frames()
    prepared = replace(
        prepared,
        metadata=replace(prepared.metadata, units={"coordinates": "nm", "time": "ps"}),
        cell_lengths=np.array([2.0, 3.0, 4.0]),
    )
    record = replace(
        record,
        sampled_positions=np.stack([prepared.positions] * 5),
        sampled_time=np.arange(5, dtype=np.float32) * 0.1 + 11.5,
        cell=None,
        cell_history=None,
    )
    universe = trajectory_record_to_mdanalysis(prepared, record)
    np.testing.assert_allclose(universe.atoms.positions, prepared.positions * 10)
    np.testing.assert_allclose(universe.dimensions[:3], prepared.cell_lengths * 10)
    np.testing.assert_allclose([frame.time for frame in universe.trajectory], record.sampled_time)


@pytest.mark.parametrize("library", ["MDAnalysis", "mdtraj"])
def test_prepared_arrays_validate_time_shape_and_box(library):
    pytest.importorskip(library)
    from mlx_atomistic.trajectory_adapters import (
        mdanalysis_universe_from_arrays,
        mdtraj_trajectory_from_arrays,
    )

    mda = library == "MDAnalysis"
    convert = mdanalysis_universe_from_arrays if mda else mdtraj_trajectory_from_arrays
    prepared = synthetic_prepared_system()
    xyz = np.stack([prepared.positions] * 3)
    with pytest.raises(ValueError, match="atom count"):
        convert(prepared, xyz[:, :1])
    with pytest.raises(ValueError, match="at least one frame"):
        convert(prepared, xyz[:0])
    with pytest.raises(ValueError, match="finite"):
        convert(prepared, xyz * np.nan)
    with pytest.raises(ValueError, match="one finite time"):
        convert(prepared, xyz, time_ps=[1, 2])
    with pytest.raises(ValueError, match="strictly increasing"):
        convert(prepared, xyz, time_ps=[1, 1, 2])
    with pytest.raises(ValueError, match="uniformly spaced"):
        convert(prepared, xyz, time_ps=[1, 2, 3], dt_ps=2)
    with pytest.raises(ValueError, match="positive"):
        convert(prepared, xyz, dt_ps=0)
    with pytest.raises(ValueError, match="cell_angstrom"):
        convert(prepared, xyz, cell_angstrom=np.eye(3)[None])
    with pytest.raises(ValueError, match="lower triangular"):
        convert(prepared, xyz, cell_angstrom=[[1, 2, 0], [0, 1, 0], [0, 0, 1]])
    if mda:
        with pytest.raises(ValueError, match="uniformly spaced"):
            convert(prepared, xyz, time_ps=[5, 6, 8])
        universe = convert(prepared, xyz[:1], time_ps=[7.25])
        assert universe.trajectory.time == 7.25
        assert universe.dimensions is None
        assert len(universe.residues) == 1
    else:
        trajectory = convert(prepared, xyz, time_ps=[5, 6, 8])
        np.testing.assert_array_equal(trajectory.time, [5, 6, 8])
        assert trajectory.unitcell_vectors is None
        assert trajectory.n_residues == 1
        with pytest.raises(ValueError, match="element.*atom index 0"):
            convert(replace(prepared, symbols=np.array(["???", "O"])), xyz)


def test_prepared_notebook_reads_sampled_cells_from_memory():
    from mlx_atomistic.io import save_npz_trajectory
    from mlx_atomistic.prep.notebook import load_prepared_npz_trajectory

    prepared, record = _prepared_frames()
    stream = BytesIO()
    save_npz_trajectory(stream, record, symbols=prepared.symbols)
    stream.seek(0)
    loaded = load_prepared_npz_trajectory(stream)
    np.testing.assert_array_equal(loaded.cell_history, record.cell_history)
    np.testing.assert_array_equal(loaded.sampled_time, record.sampled_time)


def test_xtc_samples_reuse_one_buffer_without_retaining_frames(monkeypatch):
    from types import SimpleNamespace

    from mlx_atomistic import trajectory_adapters
    from mlx_atomistic.prep import run_mlx, runner

    prepared = synthetic_prepared_system()
    seen = []
    buffers = set()
    closed = []

    class Writer:
        def __init__(self, path, *, mode):
            assert (path, mode) == ("only.xtc", "w")

        def write(self, xyz, *, time, step, box):
            assert xyz.shape == (1, prepared.atom_count, 3) and xyz.dtype == np.float32
            assert step.dtype == np.int32 and time.dtype == np.float32
            assert box.shape == (1, 3, 3) and not np.any(box)
            buffers.add(tuple(id(x) for x in (xyz, time, step, box)))
            seen.append((int(step[0]), float(time[0]), xyz[0].copy()))

        def close(self):
            closed.append(True)

    def unexpected(*args, **kwargs):
        pytest.fail("XTC should not build a PDB or capture a trajectory")

    backend = SimpleNamespace(formats=SimpleNamespace(XTCTrajectoryFile=Writer))
    monkeypatch.setattr(trajectory_adapters, "_import_mdtraj", lambda: backend)
    monkeypatch.setattr(runner, "write_view_pdb", unexpected)
    monkeypatch.setattr(runner, "trajectory_record_from_result", unexpected)
    result = run_mlx(
        prepared,
        steps=5,
        sample_interval=2,
        temperature=1.0,
        xtc_out="only.xtc",
        minimize_steps=0,
        equilibration_steps=0,
    )
    assert result.sampled_positions.shape[0] == 0
    assert len(buffers) == 1 and closed == [True]
    assert [row[0] for row in seen] == [0, 2, 4, 5]
    assert [row[1] for row in seen] == pytest.approx([0, 0.002, 0.004, 0.005])
    np.testing.assert_allclose(seen[0][2], prepared.positions / 10.0)
    np.testing.assert_allclose(seen[-1][2], np.asarray(result.final_state.positions) / 10.0)
