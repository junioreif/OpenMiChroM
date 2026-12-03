"""Numerical invariants for active dynamics and parameter training."""
import numpy as np
import pandas as pd
import pytest
from openmm import unit

from OpenMiChroM import FullTraining
from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.Integrators import ActiveBrownianIntegrator
from OpenMiChroM.Optimization import AdamTraining, CustomMiChroMTraining, _covariance_pseudoinverse
from OpenMiChroM._parameter_tables import read_parameter_table


def active_system(tmp_path):
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU", integrator=ActiveBrownianIntegrator(temperature=0.2))
    sim.saveFolder(str(tmp_path))
    sim.loadStructure([[0, 0, 0], [1.3, 0, 0], [2.7, 0, 0]])
    return sim


@pytest.mark.parametrize("bonds_first", [False, True])
def test_activity_survives_force_order_and_moves_particles(tmp_path, bonds_first):
    sim = active_system(tmp_path)
    if bonds_first:
        sim.addHarmonicBonds()
    sim.addCorrelatedNoise([1, 0, 2])
    if not bonds_first:
        sim.addHarmonicBonds()
    assert sim.forceDict["ActiveForce"].getNumParticles() == 2
    sim.createSimulation()
    assert sim.forceDict["ActiveForce"].getForceGroup() == 0
    assert sim.forceDict["HarmonicBond"].getForceGroup() != 0
    initial = sim.context.getState(getPositions=True, getVelocities=True)
    np.testing.assert_array_equal(initial.getVelocities(asNumpy=True)._value, np.zeros((3, 3)))
    amplitude = sim.context.getState(getForces=True, groups={0}).getForces(asNumpy=True)._value
    np.testing.assert_allclose(amplitude, [[1, 1, 1], [0, 0, 0], [2, 2, 2]])
    sim.run(10, report=False)
    final = sim.context.getState(getPositions=True, getEnergy=True, getVelocities=True)
    assert np.isfinite(final.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    assert np.isfinite(final.getPositions(asNumpy=True)._value).all()
    assert not np.array_equal(initial.getPositions(asNumpy=True)._value, final.getPositions(asNumpy=True)._value)
    # A passive bead has no OU noise despite nonzero harmonic forces.
    np.testing.assert_array_equal(final.getVelocities(asNumpy=True)._value[1], [0, 0, 0])


@pytest.mark.parametrize("amplitudes", [[1, 2], [1, np.nan, 2], [1, -1, 2], [[1], [2], [3]]])
def test_bad_activity_is_not_silently_ignored(tmp_path, amplitudes):
    sim = active_system(tmp_path)
    with pytest.raises(ValueError, match="amplitude"):
        sim.addCorrelatedNoise(amplitudes)
    assert "ActiveForce" not in sim.forceDict
    with pytest.raises(ValueError, match="addCorrelatedNoise"):
        sim.createSimulation()


def test_activity_requires_structure_and_appropriate_integrator(tmp_path):
    sim = MiChroM(verbose=False)
    with pytest.raises(ValueError, match="structure"):
        sim.addCorrelatedNoise([1])
    sim.setup(platform="CPU")
    sim.saveFolder(str(tmp_path))
    sim.loadStructure([[0, 0, 0], [1.3, 0, 0]])
    with pytest.raises(ValueError, match="ActiveBrownianIntegrator"):
        sim.addCorrelatedNoise([1, 1])
    sim.addHarmonicBonds()
    sim.createSimulation()
    velocities = sim.context.getState(getVelocities=True).getVelocities(asNumpy=True)._value
    assert np.isfinite(velocities).all() and np.any(velocities != 0)


def test_added_force_does_not_contaminate_active_amplitude(tmp_path):
    sim = active_system(tmp_path)
    sim.addCorrelatedNoise([0, 0, 2])
    sim.addHarmonicBonds()
    sim.createSimulation()
    sim.addAdditionalForce(sim.addFlatBottomHarmonic, kR=1.0, nRad=0.1)
    groups = {name: force.getForceGroup() for name, force in sim.forceDict.items()}
    assert groups["ActiveForce"] == 0
    assert groups["FlatBottomHarmonic"] not in {0, groups["HarmonicBond"]}
    amplitude = sim.context.getState(getForces=True, groups={0}).getForces(asNumpy=True)._value
    np.testing.assert_allclose(amplitude, [[0, 0, 0], [0, 0, 0], [2, 2, 2]])
    # The confinement is nonzero on a passive endpoint but is not OU noise.
    confinement = sim.context.getState(getForces=True, groups={groups["FlatBottomHarmonic"]}).getForces(asNumpy=True)._value
    assert np.linalg.norm(confinement[0]) > 0
    sim.run(10, report=False)
    state = sim.context.getState(getPositions=True, getVelocities=True)
    assert np.isfinite(state.getPositions(asNumpy=True)._value).all()
    np.testing.assert_array_equal(state.getVelocities(asNumpy=True)._value[:2], 0)


@pytest.mark.parametrize("reinitialize", [None, False])
def test_switching_to_langevin_before_context_does_not_retain_active_policy(tmp_path, reinitialize):
    sim = active_system(tmp_path)
    sim.addCorrelatedNoise([1, 0, 2])
    sim.setup(platform="CPU", integrator="langevin")
    assert "ActiveForce" not in sim.forceDict
    if reinitialize is not None:
        sim.velocityReinitialize = reinitialize
    sim.addHarmonicBonds()
    sim.createSimulation()
    velocities = sim.context.getState(getVelocities=True).getVelocities(asNumpy=True)._value
    if reinitialize is False:
        np.testing.assert_array_equal(velocities, 0)
    else:
        assert np.isfinite(velocities).all() and np.any(velocities != 0)


def type_trainer(tmp_path, sequence, **kwargs):
    seq = tmp_path / "seq.txt"
    seq.write_text("".join(f"{i} {kind}\n" for i, kind in enumerate(sequence, 1)))
    types = tmp_path / "types.csv"
    types.write_text("A1,B1\n-0.2,-0.3\n0,-0.4\n")
    return CustomMiChroMTraining(seq, types, **kwargs)


def test_type_training_has_identical_target_as_fixed_point(tmp_path):
    trainer = type_trainer(tmp_path, ["A1"] * 3)
    means = []
    for spacing in (1.0, 1.8):
        trainer.prob_calculation_types(np.array([[0, 0, 0], [spacing, 0, 0], [2 * spacing, 0, 0]]))
        means.append(trainer.P[~np.eye(3, dtype=bool)].mean())
    target = tmp_path / "target.npy"
    np.save(target, trainer.get_HiC_sim())
    trainer.get_HiC_exp(target)
    np.testing.assert_allclose(trainer.calc_phi_sim_types(), trainer.calc_phi_exp_types(), atol=1e-14)
    np.testing.assert_allclose(trainer.calc_phi_sim_types()[0, 0], np.mean(means))
    np.testing.assert_allclose(trainer.get_PiPj_sim_types()[0, 0], np.mean(np.square(means)))
    np.testing.assert_allclose(trainer.get_lambdas_types(target, write_error=False), trainer.lambdas_old, atol=1e-14)


def test_singleton_type_has_no_self_contact_or_update(tmp_path):
    trainer = type_trainer(tmp_path, ["A1", "A1", "B1"])
    trainer.prob_calculation_types([[0, 0, 0], [1, 0, 0], [3, 0, 0]])
    phi = trainer.calc_phi_sim_types()
    assert phi[1, 1] == 0
    assert phi[0, 0] == pytest.approx(trainer.P[0, 1])
    assert phi[0, 1] == pytest.approx(np.mean(trainer.P[:2, 2]))
    np.testing.assert_array_equal(trainer.get_PiPj_sim_types()[-1], np.zeros(3))
    target = tmp_path / "target.npy"
    np.save(target, trainer.get_HiC_sim())
    trainer.get_HiC_exp(target)
    assert trainer.calc_phi_exp_types()[1, 1] == 0


@pytest.mark.parametrize("reduce", [False, True])
@pytest.mark.parametrize("extension", ["npy", "txt"])
def test_full_training_initialization_sampling_and_update(tmp_path, reduce, extension):
    target = tmp_path / f"hic.{extension}"
    counts = np.ones((4, 4))
    (np.save if extension == "npy" else np.savetxt)(target, counts)
    trainer = FullTraining(target, reduce=reduce)
    with pytest.raises(ValueError, match="frame"):
        trainer.getLambdas()
    with pytest.raises(ValueError, match="frame"):
        trainer.getPearson()
    states = [np.array([[0, 0, 0], [s, 0, 0], [2*s, 0, 0], [3*s, 0, 0]]) for s in (0.7, 1.1)]
    maps = [(1 + np.tanh(2 * (2.5 - np.linalg.norm(x[:, None] - x[None, :], axis=2)))) / 2 for x in states]
    selected = [m[trainer.rows, trainer.cols] for m in maps]
    for state in states:
        trainer.probCalc(state)
    np.testing.assert_allclose(trainer.Pi / trainer.NFrames, np.mean(selected, axis=0))
    np.testing.assert_allclose(trainer.PiPj / trainer.NFrames, np.mean([np.outer(v, v) for v in selected], axis=0))
    assert np.isfinite(trainer.getPearson())
    assert np.isfinite(trainer.getLambdas().toarray()).all()
    seq = tmp_path / "seq.txt"
    seq.write_text("1 A1\n2 A1\n3 B1\n4 B1\n")
    initial = trainer.createInitialLambda(seq, tmp_path / "parameters")
    np.testing.assert_array_equal(initial, initial.T)
    np.testing.assert_allclose(np.diag(initial), -0.2)
    np.testing.assert_array_equal(pd.read_csv(tmp_path / "parameters/lambda_0").values, initial)


def test_full_training_reloading_target_resets_statistics(tmp_path):
    path = tmp_path / "target.npy"
    state = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    target = (1 + np.tanh(2 * (2.5 - np.linalg.norm(state[:, None] - state[None, :], axis=2)))) / 2
    np.save(path, target)
    trainer = FullTraining(path, reduce=False)
    trainer.probCalc(state)
    trainer.getHiCexp(path, norm=False)
    assert trainer.NFrames == 0
    np.testing.assert_array_equal(trainer.Pi, 0)
    trainer.probCalc(state)
    np.testing.assert_allclose(trainer.getLambdas().toarray(), 0, atol=1e-13)


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_well_conditioned_training_has_known_covariance_update(tmp_path, mode):
    params = tmp_path / "ic.dat"
    np.savetxt(params, [-0.2, -0.3])
    trainer = type_trainer(tmp_path, ["A1", "A1", "B1", "B1"],
                           IClist=params, dinit=1, dend=2)
    count = 2 if mode == "IC" else 3
    mean = np.arange(count) * 0.1 + 0.3
    samples = np.concatenate([mean + np.eye(count) * 0.1, mean - np.eye(count) * 0.1])
    covariance = np.cov(samples, rowvar=False, bias=True)
    gradient = np.arange(1, count + 1) * 0.01
    trainer.Nframes = len(samples)
    target = np.zeros((4, 4))
    if mode == "IC":
        for offset, (average, experimental) in enumerate(zip(mean, mean + gradient), 1):
            rows, cols = np.arange(4 - offset), np.arange(offset, 4)
            trainer.Pold[rows, cols] = trainer.Pold[cols, rows] = average * len(samples)
            target[rows, cols] = target[cols, rows] = experimental
        trainer.PiPj_IC = samples.T @ samples
        initial = np.loadtxt(params)
    else:
        trainer.Pold_type[np.triu_indices(2)] = mean * len(samples)
        trainer.PiPj_type = samples.T @ samples
        target[:2, :2] = mean[0] + gradient[0]
        target[:2, 2:] = target[2:, :2] = mean[1] + gradient[1]
        target[2:, 2:] = mean[2] + gradient[2]
        initial = trainer.lambdas_old[np.triu_indices(2)].copy()
    path = tmp_path / "target.npy"
    np.save(path, target)
    updated = getattr(trainer, f"get_lambdas_{mode}")(path, damp=0.2, write_error=False, require_full_rank=True)
    actual = updated if mode == "IC" else updated.values[np.triu_indices(2)]
    np.testing.assert_allclose(actual, initial - 0.2 * np.linalg.solve(covariance, gradient), atol=1e-12)


def test_covariance_inverse_omits_moment_cancellation_modes():
    mean = np.array([1.0, 0.5])
    moments = np.outer(mean, mean) + np.diag([1e-12, 1e-16])
    inverse = _covariance_pseudoinverse(moments, mean)
    expected = np.diag([1 / (moments[0, 0] - 1), 0])
    np.testing.assert_allclose(inverse, expected)
    # A relative-only covariance cutoff would invert the spurious second mode.
    assert np.linalg.pinv(moments - np.outer(mean, mean))[1, 1] > 1e15
    with pytest.raises(ValueError, match="covariance rank 1/2"):
        _covariance_pseudoinverse(moments, mean, require_full_rank=True)


@pytest.mark.parametrize("moments, mean, message", [
    ([[np.nan]], [0], "finite"),
    ([[0.2]], [np.inf], "finite"),
    ([[0.1]], [0.5], "positive semidefinite"),
    ([[1, 0.2], [0.3, 1]], [0, 0], "symmetric"),
])
def test_invalid_training_moments_fail_explicitly(moments, mean, message):
    with pytest.raises(ValueError, match=message):
        _covariance_pseudoinverse(moments, mean)


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_required_covariance_rank_fails_before_update_or_output(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    params = tmp_path / "ic.dat"
    np.savetxt(params, [-0.2, -0.3])
    trainer = type_trainer(tmp_path, ["A1", "A1", "B1", "B1"],
                           IClist=params, dinit=1, dend=2)
    positions = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    getattr(trainer, f"prob_calculation_{mode}")(positions)
    path = tmp_path / "target.npy"
    np.save(path, trainer.get_HiC_sim())
    with pytest.raises(ValueError, match="Insufficient sampling.*covariance rank"):
        getattr(trainer, f"get_lambdas_{mode}")(path, require_full_rank=True)
    assert not hasattr(trainer, "lambdas_new")
    assert not list(tmp_path.glob("tolerance_and_pearson*"))


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_training_update_requires_samples(tmp_path, mode):
    trainer = type_trainer(tmp_path, ["A1", "A1", "B1", "B1"])
    with pytest.raises(ValueError, match="at least one frame"):
        getattr(trainer, f"get_lambdas_{mode}")(tmp_path / "not_read.npy")


def test_single_type_table_runs_force_and_fixed_point_training(tmp_path):
    table = tmp_path / "one_type.csv"
    table.write_text("A1\n-0.2\n")
    sequence = tmp_path / "sequence.txt"
    sequence.write_text("1 A1\n2 A1\n3 A1\n")
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.saveFolder(str(tmp_path / "simulation"))
    positions = np.array([[0, 0, 0], [1.2, 0, 0], [2.4, 0, 0]])
    sim.loadStructure(positions.copy())
    sim.type_list_letter = ["A1"] * 3
    sim.diff_types = {"A1"}
    sim.addCustomTypes(TypesTable=table)
    sim.createSimulation()
    energy = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    expected = -0.2 * np.sum((1 + np.tanh(3.22 * (1.78 - np.array([1.2, 1.2, 2.4])))) / 2)
    assert energy == pytest.approx(expected, rel=1e-6)
    trainer = CustomMiChroMTraining(sequence, table)
    assert trainer.header_types == ["A1"]
    trainer.prob_calculation_types(positions)
    trainer.prob_calculation_types(positions * 1.2)
    path = tmp_path / "target.npy"
    np.save(path, trainer.get_HiC_sim())
    updated = trainer.get_lambdas_types(path, write_error=False, require_full_rank=True)
    assert list(updated.columns) == ["A1"]
    np.testing.assert_allclose(updated.values, [[-0.2]], atol=1e-13)


@pytest.mark.parametrize("separator", [",", "\t", " ", "   ", ";"])
def test_parameter_table_delimiters_are_consistent_across_consumers(tmp_path, separator):
    table = tmp_path / "parameters.txt"
    values = np.array([[-0.2, -0.3], [0, -0.4]])
    table.write_text(separator.join(["A1", "B1"]) + "\n" + "\n".join(
        separator.join(str(value) for value in row) for row in values) + "\n")
    result = read_parameter_table(table)
    assert list(result.columns) == ["A1", "B1"]
    np.testing.assert_array_equal(result.values, values)
    sequence = tmp_path / "sequence.txt"
    sequence.write_text("1 A1\n2 B1\n")
    trainer = CustomMiChroMTraining(sequence, table)
    np.testing.assert_array_equal(trainer.lambdas_old, [[-0.2, -0.3], [-0.3, -0.4]])
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.loadStructure([[0, 0, 0], [1.5, 0, 0]])
    sim.type_list_letter = ["A1", "B1"]
    sim.diff_types = {"A1", "B1"}
    sim.addCustomTypes(TypesTable=table)
    np.testing.assert_allclose(sim.forceDict["CustomTypes"].getTabulatedFunction(0).getFunctionParameters()[2],
                               [-0.2, -0.3, -0.3, -0.4])


def test_adam_reads_single_column_parameter_without_resniffing_label(tmp_path):
    table = tmp_path / "one_type.csv"
    table.write_text("A1\n-0.2\n")
    trainer = AdamTraining(update_storagePath=tmp_path / "adam")
    trainer.NFrames = 1
    trainer.Pi = trainer.phi_exp = np.array([[0.3]])
    trainer.mask = np.array([[False]])
    # With only one locus, the existing long-range error diagnostic is 0/0;
    # the parameter load/update itself must still preserve its one column.
    with np.errstate(invalid="ignore"):
        updated = trainer.getLamb(table)
    assert list(updated.columns) == ["A1"]
    np.testing.assert_array_equal(updated.values, [[-0.2]])
