"""Regression tests for format limits and formerly inaccessible training paths."""

import numpy as np
import pytest
from openmm import unit

from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.Converters import ConverterError, ndb_to_pdb
from OpenMiChroM.CustomReporter import SaveStructure
from OpenMiChroM.Optimization import CustomMiChroMTraining


@pytest.mark.parametrize("fmt", ["pdb", "ndb", "gro"])
@pytest.mark.parametrize("periodic", [True, False])
def test_structure_output_reloads_same_coordinates_and_labels(tmp_path, fmt, periodic):
    xyz = np.array([[1.25, -0.5, 3.75], [-2, 1, -1], [0.5, 6, 2], [3, 2, -3]])
    labels = ["A1", "B3", "B4", "A2"]
    if periodic:
        class State:
            def getPositions(self, asNumpy):
                return unit.Quantity(xyz, unit.nanometer)

        reporter = SaveStructure("traj", 1, mode=fmt, folder=tmp_path,
                                 chains=[(0, 3, 0)], typeListLetter=labels)
        reporter.report(None, State())
        path = tmp_path / f"traj_0_state0.{fmt}"
    else:
        sim = MiChroM(verbose=False)
        sim.loadStructure(xyz.copy(), center=False)
        sim.type_list_letter = labels
        sim.diff_types = set(labels)
        sim.folder = tmp_path
        sim.getPositions = lambda: xyz
        sim.simulation = type("Simulation", (), {"currentStep": 0})()
        sim.saveStructure("snapshot", mode=fmt)
        path = tmp_path / f"snapshot.{fmt}"
    loaded = MiChroM(verbose=False)
    np.testing.assert_allclose(loaded.initStructure(CoordFiles=path), xyz, atol=5e-4)
    assert loaded.type_list_letter == labels


def test_structure_import_respects_chains_and_reads_only_first_model(tmp_path):
    ndb = tmp_path / "two.ndb"
    ndb.write_text(
        "MODEL 1\nCHROM 1 A1 C1 1 1 2 3 1 50000 0\nTER\n"
        "CHROM 2 B4 C2 1 4 5 6 1 50000 0\nENDMDL\n"
        "MODEL 2\nCHROM 1 A1 C1 1 10 20 30 1 50000 0\nTER\n"
        "CHROM 2 B4 C2 1 40 50 60 1 50000 0\nENDMDL\nEND\n"
    )
    pdb = tmp_path / "two.pdb"
    ndb_to_pdb(ndb, pdb)
    for path in (ndb, pdb):
        sim = MiChroM(verbose=False)
        np.testing.assert_array_equal(sim.initStructure(CoordFiles=path), [[1, 2, 3], [4, 5, 6]])
        assert sim.chains == [(0, 0, 0), (1, 1, 0)]
        assert sim.type_list_letter == ["A1", "B4"]
        sim.setup(platform="CPU")
        sim.loadStructure(sim.initStructure(CoordFiles=path))
        sim.addHomoPolymerForces()
        assert sim.forceDict["AngleForce"].getNumAngles() == 0
        assert sim.forceDict["FENEBond"].getNumBonds() == 0


def test_structure_import_skips_solvent_and_accepts_space_delimited_atoms(tmp_path):
    path = tmp_path / "simple.pdb"
    path.write_text(
        "ATOM 1 CA ASP 1 1.0 2.0 3.0\n"
        "ATOM 2 CA LEU 2 4.0 5.0 6.0\nTER\n"
        "HETATM    3  O   HOH B   1       7.000   8.000   9.000\n"
    )
    sim = MiChroM(verbose=False)
    np.testing.assert_array_equal(sim.loadPDB(path), [[1, 2, 3], [4, 5, 6]])
    assert sim.type_list_letter == ["A1", "B4"]
    assert sim.chains == [(0, 1, 0)]


def test_structure_import_checks_sequence_lengths_per_file(tmp_path):
    files, sequences = [], []
    for index in (1, 2):
        path, sequence = tmp_path / f"{index}.pdb", tmp_path / f"{index}.seq"
        path.write_text("ATOM 1 CA ARG 1 1 2 3\nATOM 2 CA ARG 2 4 5 6\n")
        sequence.write_text("1 B4\n" if index == 1 else "1 B4\n2 B3\n3 B3\n")
        files.append(path)
        sequences.append(sequence)
    with pytest.raises(ValueError, match="Sequence length"):
        MiChroM(verbose=False).initStructure(CoordFiles=files, ChromSeq=sequences)


def test_legacy_reporter_ndb_split_chain_field(tmp_path):
    path = tmp_path / "legacy.ndb"
    path.write_text("MODEL 1\nCHROM 1 B4 A   2   1   -1.25 0.5 2.5 1 50000 0.0\nEND\n")
    sim = MiChroM(verbose=False)
    np.testing.assert_array_equal(sim.loadNDB(path), [[-1.25, 0.5, 2.5]])
    assert sim.type_list_letter == ["B4"]


def test_load_structure_does_not_center_the_callers_array():
    sim = MiChroM(verbose=False)
    original = np.arange(12.0).reshape(4, 3)
    coords = original.copy()
    sim.loadStructure(coords)
    np.testing.assert_array_equal(coords, original)
    sim.loadStructure(coords.T)
    np.testing.assert_allclose(sim.data.value_in_unit(unit.nanometer),
                               original - original.mean(axis=0), rtol=1e-15, atol=0)
    np.testing.assert_array_equal(coords, original)
    with pytest.raises(ValueError, match="finite"):
        sim.loadStructure(np.full((4, 3), np.inf))


def test_custom_training_balancing_supports_empty_bins(tmp_path):
    counts = np.array([[0., 2., 0.], [2., 0., 0.], [0., 0., 0.]])
    path = tmp_path / "counts.npy"
    np.save(path, counts)
    custom = CustomMiChroMTraining.__new__(CustomMiChroMTraining)
    custom.get_HiC_exp(path, norm=False, KR=True)
    np.testing.assert_allclose(custom.expHiC, [[0, 1, 0], [1, 0, 0], [0, 0, 0]], atol=1e-5)


def test_training_preserves_coefficients_for_absent_types(tmp_path):
    seq = tmp_path / "seq.txt"
    seq.write_text("1 A1\n2 A1\n3 A1\n", encoding="utf-8")
    table = tmp_path / "types.csv"
    table.write_text("A1,B1\n-0.2,-0.3\n0,-0.4\n", encoding="utf-8")
    trainer = CustomMiChroMTraining(seq, table)
    trainer.prob_calculation_types(np.zeros((3, 3)))
    path = tmp_path / "counts.npy"
    np.save(path, np.ones((3, 3)))
    updated = trainer.get_lambdas_types(path, write_error=False)
    np.testing.assert_array_equal(updated["B1"], [-0.3, -0.4])


@pytest.mark.parametrize(("model", "residue", "x", "field"), [
    (10000, 1, "0", "MODEL"), (1, 10000, "0", "residue"),
    (1, 1, "9999.9999", "coordinate"), (1, 1, "-1000.000", "coordinate"),
])
def test_pdb_overflow_rejected_before_creating_output(tmp_path, model, residue, x, field):
    path = tmp_path / "one.ndb"
    path.write_text(f"MODEL {model}\nCHROM 1 A1 C1 {residue} {x} 0 0 1 50000 0\nENDMDL\nEND\n", encoding="utf-8")
    output = tmp_path / "one.pdb"
    with pytest.raises(ConverterError, match=field):
        ndb_to_pdb(path, output)
    assert not output.exists()
    assert not output.with_suffix(".loops").exists()


def test_structure_snapshot_validates_all_chains_before_writing(tmp_path):
    simulation = MiChroM(verbose=False)
    simulation.chains = [(0, 0, 0), (1, 1, 0)]
    simulation.type_list_letter = ["A1", "B3"]
    simulation.folder = tmp_path
    simulation.getPositions = lambda: np.array([[0, 0, 0], [10000, 0, 0]])
    with pytest.raises(ValueError, match="PDB coordinate"):
        simulation.saveStructure("snapshot", mode="pdb")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(("step", "x", "field"), [(9999, 0, "MODEL"), (0, -1000, "coordinate")])
def test_periodic_reporter_rejects_pdb_overflow_before_writing(tmp_path, step, x, field):
    class State:
        def getPositions(self, asNumpy):
            return unit.Quantity(np.array([[0, 0, 0], [x, 0, 0]]), unit.nanometer)

    reporter = SaveStructure("trajectory", 1, mode="pdb", folder=tmp_path,
                             chains=[(0, 0, 0), (1, 1, 0)], typeListLetter=["A1", "B4"])
    reporter.step = step
    with pytest.raises(ValueError, match=field):
        reporter.report(None, State())
    assert not list(tmp_path.iterdir())
