"""Small CPU integration tests replacing the obsolete manual test runner."""

from pathlib import Path

import numpy as np
import pytest
from openmm import unit

from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.CndbTools import CndbTools


@pytest.mark.parametrize("e_cut", [4.0, 2.0])
def test_softcore_energy_and_force_remain_finite_during_close_crossings(tmp_path, e_cut):
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.saveFolder(tmp_path)
    sim.loadStructure(np.array([[0., 0., 0.], [1., 0., 0.]]))
    sim.addRepulsiveSoftCore(eCut=e_cut)
    sim.createSimulation()

    # Compare both forces and energies with the uncapped analytic model on
    # the flat core, across its transition, on the LJ branch and past cutoff.
    # For e_cut=2 the join is exactly r0=1: test each side and equality.
    for r in (0.0001, 0.001, 0.5, 0.90, 0.96, 1 - 2**-14, 1.0, 1 + 2**-14, 1.05, 1.20):
        sim.context.setPositions([[0, 0, 0], [r, 0, 0]])
        state = sim.context.getState(getEnergy=True, getForces=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        lj = 4 * (r**-12 - r**-6) + 1
        repulsion = 24 * (2 * r**-13 - r**-7)
        if r >= 2**(1/6):
            expected, repulsion = 0., 0.
        elif lj > e_cut / 2:
            t = np.tanh(2 * lj / e_cut - 1)
            expected, repulsion = e_cut / 2 * (1 + t), repulsion * (1 - t*t)
        else:
            expected = lj
        np.testing.assert_allclose(energy, expected, atol=1e-5)
        np.testing.assert_allclose(forces, [[-repulsion, 0, 0], [repulsion, 0, 0]], atol=2e-4)


@pytest.mark.parametrize("configure_before_load", [True, False])
def test_coordinates_define_a_full_chain_and_checked_runs_finish(tmp_path, configure_before_load):
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.saveFolder(str(tmp_path))
    if configure_before_load:
        sim.setChains()
    sim.loadStructure(np.array([[i, 0., 0.] for i in range(5)]))
    sim.addFENEBonds()
    assert sim.chains == [(0, 4, False)]
    assert sim.forceDict["FENEBond"].getNumBonds() == 4
    sim.createSimulation()
    for steps, block in [(3, 2), (1, 10)]:
        start = sim.simulation.currentStep
        sim.run(steps, checkSystem=True, blockSize=block, report=False)
        assert sim.simulation.currentStep == start + steps
    assert np.isfinite(sim.getPositions()).all()


@pytest.mark.parametrize("frames", [2, 12])
def test_chirality_follows_bead_axis_and_reverses_under_reflection(frames):
    t = np.arange(8, dtype=float)
    helix = np.column_stack((np.cos(t), np.sin(t), t))
    xyz = np.repeat(helix[None], frames, axis=0)
    tools = CndbTools()
    chi = tools.compute_Chirality(xyz)
    assert chi.shape == (frames, 3)
    assert np.all(np.abs(chi) > 0.1)
    np.testing.assert_allclose(tools.compute_Chirality(xyz * [-1, 1, 1]), -chi)


def test_unfinalized_native_trajectory_warns_and_never_publishes(tmp_path):
    from OpenMiChroM.CustomReporter import SaveStructure
    from tests.test_indexed_cndb_writer import _FakeState

    reporter = SaveStructure("unfinished", 1, folder=tmp_path, chains=[(0, 3, False)],
                             typeListLetter=["A1"] * 4)
    reporter.report(None, _FakeState(np.zeros((4, 3), dtype="f4")))
    with pytest.warns(ResourceWarning, match="closeTrajectory"):
        reporter.__del__()
    assert not list(tmp_path.iterdir())


def test_cpu_simulation_reporting_and_structure_exports(tmp_path: Path):
    sequence = tmp_path / "sequence.txt"
    sequence.write_text(
        "".join(f"{index} {kind}\n" for index, kind in enumerate((["A1", "B1"] * 4))),
        encoding="utf-8",
    )

    simulation = MiChroM(name="smoke", temperature=1.0, timeStep=0.01)
    simulation.setup(platform="CPU")
    output = tmp_path / "output"
    simulation.saveFolder(str(output))
    positions = simulation.createSpringSpiral(ChromSeq=str(sequence))
    simulation.loadStructure(positions, center=True)
    simulation.addFENEBonds()
    simulation.addAngles()
    simulation.addRepulsiveSoftCore()
    simulation.createSimulation()
    simulation.createReporters(
        statistics=False,
        traj=True,
        outputName="trajectory",
        trajFormat="cndb-hdf5",
        interval=1,
    )
    intervals = np.arange(16, dtype=np.int64).reshape(8, 2) + 3000000000
    simulation.createReporters(statistics=False, traj=True, outputName="native",
                               trajFormat="cndb", interval=1, trajGenomicPositions=intervals)
    simulation.createReporters(statistics=False, traj=True, outputName="default", interval=1)
    simulation.createReporters(statistics=False, traj=True, outputName="legacy", interval=1,
                               trajFormat="cndb", trajIndexed=False)
    for _ in range(2):
        simulation.run(nsteps=1, report=False, blockSize=1)
    assert not (output / "native_0.cndb").exists()
    simulation.saveStructure(fileName="one.cndb", mode="cndb")

    for mode in ("ndb", "pdb", "gro", "xyz"):
        simulation.saveStructure(fileName="snapshot", mode=mode)
        assert (output / f"snapshot.{mode}").is_file()

    simulation.closeTrajectory()
    simulation.closeTrajectory()
    simulation.run(nsteps=1, report=False)

    with CndbTools().load(output / "trajectory_0.cndb") as trajectory:
        assert trajectory.format_version == "2.0" and trajectory.indexed
        with CndbTools.open(output / "default_0.cndb") as default:
            assert default.format_version == "5.0" and default.indexed
            np.testing.assert_array_equal(default.xyz(), trajectory.xyz())
        with CndbTools.open(output / "legacy_0.cndb") as legacy:
            assert legacy.format_version == "2.0" and not legacy.indexed
            np.testing.assert_array_equal(legacy.xyz(), trajectory.xyz())
        assert trajectory.Nframes == 2
        assert trajectory.Nbeads == 8
        assert trajectory.xyz().shape == (2, 8, 3)
        with CndbTools.open(output / "native_0.cndb") as native:
            assert native.format_version == "5.0" and native.indexed
            assert native.frame_ids == trajectory.frame_ids
            assert native.types == trajectory.types
            assert native.xyz().dtype == trajectory.xyz().dtype
            np.testing.assert_array_equal(native.xyz(), trajectory.xyz())
            np.testing.assert_array_equal(native.genomic_positions, intervals)
            page = native.trajectory_annotations
            assert page["attrs"]["coordinate_units"].item() == "nanometer"
            np.testing.assert_array_equal(page["children"]["simulation_step"]["data"], [1, 2])
            np.testing.assert_allclose(page["children"]["time"]["data"], [0.01, 0.02])
        with CndbTools.open(output / "one_0.cndb") as snapshot:
            assert snapshot.format_version == "5.0"
            np.testing.assert_array_equal(snapshot.xyz(), trajectory.xyz(frames=[1]))

    # Exercise the supported NDB auto-conversion against the actual current
    # simulation writer rather than only a hand-authored format fixture.
    with CndbTools().load(output / "snapshot.ndb") as snapshot:
        assert snapshot.Nframes == 1
        assert snapshot.Nbeads == 8
        assert snapshot.xyz().shape == (1, 8, 3)
