"""Late force registration must preserve the physical model and context state."""

import numpy as np
import openmm
import pytest
from openmm import unit

from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.Integrators import ActiveBrownianIntegrator


XYZ = np.array([[0, 0, 0], [1.1, 0, 0], [2.2, 0, 0], [3.3, 0, 0]])


def system(tmp_path, *, active=False):
    sim = MiChroM(verbose=False)
    kwargs = {"integrator": ActiveBrownianIntegrator(temperature=0.2)} if active else {}
    sim.setup(platform="CPU", **kwargs)
    sim.properties["Threads"] = "1"
    sim.saveFolder(str(tmp_path))
    sim.loadStructure(XYZ)
    if active:
        sim.addCorrelatedNoise([0, 1, 0, 2])
    return sim


def physical_state(sim):
    state = sim.context.getState(getEnergy=True, getForces=True)
    return (
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
    )


def assert_same_physics(first, second):
    energy_a, force_a = physical_state(first)
    energy_b, force_b = physical_state(second)
    np.testing.assert_allclose(energy_a, energy_b, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(force_a, force_b, rtol=1e-7, atol=1e-7)


def exclusions(force):
    return {tuple(sorted(force.getExclusionParticles(i))) for i in range(force.getNumExclusions())}


@pytest.mark.parametrize("factory", [
    "addFlatBottomHarmonic", "addCylindricalConfinement", "addSphericalConfinementLJ",
])
def test_confinement_has_finite_force_at_the_center(tmp_path, factory):
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.saveFolder(tmp_path)
    sim.loadStructure([[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
    getattr(sim, factory)()
    sim.createSimulation()
    energy, forces = physical_state(sim)
    assert np.isfinite(energy) and np.isfinite(forces).all()
    np.testing.assert_array_equal(forces[1], 0)
    sim.run(1, report=False)
    assert np.isfinite(sim.getPositions()).all()


@pytest.mark.parametrize("factory", ["addIdealChromosome", "addMultiChainIC"])
def test_analytic_ic_without_bond_exclusions(tmp_path, factory):
    sim = system(tmp_path)
    # The only interacting pair is (0,3); d=1 must not contribute 0/log(1).
    sim.setPositions([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]])
    getattr(sim, factory)()
    sim.createSimulation()
    energy, forces = physical_state(sim)
    gamma = -0.030 / np.log(3) - 0.351 / 3 - 3.727 / 9
    assert energy == pytest.approx(gamma * 0.5 * (1 + np.tanh(3.22 * 0.78)))
    assert np.isfinite(forces).all()
    np.testing.assert_allclose(forces[1:3], 0, atol=1e-7)


@pytest.mark.parametrize("factory", ["addIdealChromosome", "addMultiChainIC"])
def test_analytic_ic_rejects_singular_separation(tmp_path, factory):
    sim = system(tmp_path)
    with pytest.raises(ValueError, match="dinit"):
        getattr(sim, factory)(dinit=1)


def test_late_passive_force_energy_is_not_counted_twice(tmp_path):
    sim = system(tmp_path)
    sim.addHarmonicBonds()
    sim.createSimulation()
    sim.addAdditionalForce(sim.addFlatBottomHarmonic, nRad=0.1, kR=2)
    energies = sim.getForces()["Values"]
    assert energies["HarmonicBond"] == pytest.approx(3 * 15 * 0.1**2)
    assert energies["FlatBottomHarmonic"] == pytest.approx(2 * (1.55**2 + 0.45**2))
    assert energies.iloc[:-1].sum() == pytest.approx(energies.iloc[-1])


@pytest.mark.parametrize("late", [True, False])
def test_multi_chain_ic_reports_each_chain_energy_once(tmp_path, late):
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU")
    sim.saveFolder(tmp_path)
    square = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]])
    sim.loadStructure(np.vstack((square, square * 1.5 + 5)))
    sim.setChains([(0, 3, False), (4, 7, False)])
    sim.addMultiChainIC(chainIndex=0)
    if late:
        sim.createSimulation()
        sim.addAdditionalForce(sim.addMultiChainIC, chainIndex=1)
    else:
        sim.addMultiChainIC(chainIndex=1)
        sim.createSimulation()
    assert sim.forceDict["IdealChromosomeChain0"].getForceGroup() == 31
    assert sim.forceDict["IdealChromosomeChain1"].getForceGroup() != 31
    energies = sim.getForces()["Values"]
    assert energies.iloc[0] < energies.iloc[1] < 0
    assert energies.iloc[:-1].sum() == pytest.approx(energies.iloc[-1])


@pytest.mark.parametrize("late", [True, False])
def test_custom_nonzero_group_is_preserved(tmp_path, late):
    sim = system(tmp_path)
    sim.addHarmonicBonds()

    def custom_confinement():
        sim.addFlatBottomHarmonic()
        sim.forceDict["FlatBottomHarmonic"].setForceGroup(7)

    if late:
        sim.createSimulation()
        with pytest.warns(UserWarning, match="user defined"):
            sim.addAdditionalForce(custom_confinement)
    else:
        custom_confinement()
        sim.createSimulation()
    assert sim.forceDict["FlatBottomHarmonic"].getForceGroup() == 7


def test_setup_cannot_silently_replace_an_initialized_system(tmp_path):
    sim = system(tmp_path)
    sim.addHarmonicBonds()
    sim.createSimulation()
    original_system = sim.system
    with pytest.raises(ValueError, match="new MiChroM"):
        sim.setup(platform="CPU")
    assert sim.system is original_system and sim._isForceDictEqualSystemForces()
    sim.run(1, report=False)
    assert sim.simulation.currentStep == 1


@pytest.mark.parametrize("active", [False, True])
def test_late_soft_core_matches_initial_force_and_preserves_state(tmp_path, active):
    early = system(tmp_path / "early", active=active)
    early.addHarmonicBonds()
    early.addRepulsiveSoftCore(cutoffDistance=2.7)
    early.createSimulation()

    late = system(tmp_path / "late", active=active)
    late.addHarmonicBonds()
    late.createSimulation()
    velocity = np.arange(12).reshape(4, 3) * 0.001
    late.context.setVelocities(velocity)
    late.context.setTime(0.07)
    late.context.setStepCount(7)
    previous = late.context.getState(getPositions=True, getVelocities=True)
    late.addAdditionalForce(late.addRepulsiveSoftCore, cutoffDistance=2.7)

    expected = early.forceDict["RepulsiveSoftCore"]
    actual = late.forceDict["RepulsiveSoftCore"]
    assert exclusions(actual) == exclusions(expected) == {(0, 1), (1, 2), (2, 3)}
    assert actual.getNonbondedMethod() == expected.getNonbondedMethod() == actual.CutoffNonPeriodic
    assert actual.getCutoffDistance() == expected.getCutoffDistance() == 2.7 * unit.nanometer
    assert_same_physics(early, late)
    after = late.context.getState(getPositions=True, getVelocities=True)
    np.testing.assert_array_equal(after.getPositions(asNumpy=True)._value, previous.getPositions(asNumpy=True)._value)
    np.testing.assert_array_equal(after.getVelocities(asNumpy=True)._value, previous.getVelocities(asNumpy=True)._value)
    assert after.getTime() == previous.getTime()
    assert late.context.getStepCount() == 7
    if active:
        assert late.forceDict["ActiveForce"].getForceGroup() == 0
        assert actual.getForceGroup() != 0
        amplitude = late.context.getState(getForces=True, groups={0}).getForces(asNumpy=True)._value
        np.testing.assert_allclose(amplitude, [[0, 0, 0], [1, 1, 1], [0, 0, 0], [2, 2, 2]])


def custom_force(sim):
    force = openmm.CustomNonbondedForce("1/r")
    for _ in XYZ:
        force.addParticle([])
    force.setCutoffDistance(3.0)
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.addExclusion(1, 0)  # Already contains a backbone exclusion, in reverse order.
    force.addExclusion(0, 2)  # A caller-supplied additional exclusion must survive.
    sim.forceDict["Custom"] = force


def test_existing_custom_exclusions_are_not_duplicated(tmp_path):
    sims = []
    for late in (False, True):
        sim = system(tmp_path / str(late))
        sim.addHarmonicBonds()
        sim.bondsForException.extend([(1, 0), (0, 1)])
        if late:
            sim.createSimulation()
            with pytest.warns(UserWarning, match="user defined"):
                sim.addAdditionalForce(lambda: custom_force(sim))
        else:
            custom_force(sim)
            sim.createSimulation()
        force = sim.forceDict["Custom"]
        sim._configureNonbondedForce(force)
        assert force.getNumExclusions() == 4
        assert exclusions(force) == {(0, 1), (1, 2), (2, 3), (0, 2)}
        assert force.getNonbondedMethod() == force.CutoffNonPeriodic
        sims.append(sim)
    assert_same_physics(*sims)


def nonbonded_force(sim):
    force = openmm.NonbondedForce()
    for _ in XYZ:
        force.addParticle(0.1, 0.3, 0.2)
    force.setCutoffDistance(3.0)
    force.setNonbondedMethod(force.CutoffPeriodic)
    force.addException(1, 0, 0.01, 0.3, 0.2)
    force.addException(0, 2, 0.005, 0.3, 0.1)
    sim.forceDict["Electrostatics"] = force


def test_nonbonded_exceptions_match_initial_creation(tmp_path):
    sims = []
    for late in (False, True):
        sim = system(tmp_path / str(late))
        sim.addHarmonicBonds()
        if late:
            sim.createSimulation()
            with pytest.warns(UserWarning, match="user defined"):
                sim.addAdditionalForce(lambda: nonbonded_force(sim))
        else:
            nonbonded_force(sim)
            sim.createSimulation()
        force = sim.forceDict["Electrostatics"]
        sim._configureNonbondedForce(force)
        assert force.getNumExceptions() == 4
        assert force.getNonbondedMethod() == force.CutoffNonPeriodic
        for index in range(force.getNumExceptions()):
            i, j, charge, sigma, epsilon = force.getExceptionParameters(index)
            if tuple(sorted((i, j))) in {(0, 1), (1, 2), (2, 3)}:
                assert charge == 0 * unit.elementary_charge**2
                assert epsilon == 0 * unit.kilojoule_per_mole
            else:
                assert charge == 0.005 * unit.elementary_charge**2
                assert epsilon == 0.1 * unit.kilojoule_per_mole
        sims.append(sim)
    assert_same_physics(*sims)


@pytest.mark.parametrize("factory,name", [(custom_force, "Custom"), (nonbonded_force, "Electrostatics")])
def test_late_bonds_refresh_existing_exclusions_without_resetting_method(tmp_path, factory, name):
    early = system(tmp_path / "early")
    early.addHarmonicBonds()
    factory(early)
    early.createSimulation()
    # Explicit post-initialization changes to an existing force remain the user's choice.
    early.forceDict[name].setNonbondedMethod(early.forceDict[name].NoCutoff)
    early.context.reinitialize(preserveState=True)

    late = system(tmp_path / "late")
    factory(late)
    late.createSimulation()
    late.forceDict[name].setNonbondedMethod(late.forceDict[name].NoCutoff)
    late.context.reinitialize(preserveState=True)
    late.addAdditionalForce(late.addHarmonicBonds)
    assert late.forceDict[name].getNonbondedMethod() == late.forceDict[name].NoCutoff
    assert_same_physics(early, late)


def test_duplicate_force_rejection_preserves_registered_object(tmp_path):
    sim = system(tmp_path)
    sim.addHarmonicBonds()
    sim.addRepulsiveSoftCore()
    sim.createSimulation()
    force = sim.forceDict["RepulsiveSoftCore"]
    energy, forces = physical_state(sim)
    with pytest.raises(ValueError, match="No new force"):
        sim.addAdditionalForce(sim.addRepulsiveSoftCore)
    assert sim.forceDict["RepulsiveSoftCore"] is force
    assert sim._isForceDictEqualSystemForces()
    after_energy, after_forces = physical_state(sim)
    assert after_energy == energy
    np.testing.assert_array_equal(after_forces, forces)


def test_multiple_force_registration_restores_dictionary_and_bonds(tmp_path):
    sim = system(tmp_path)
    sim.createSimulation()

    def multiple():
        sim.addHarmonicBonds()
        sim.addRepulsiveSoftCore()

    with pytest.warns(UserWarning, match="user defined"):
        with pytest.raises(ValueError, match="multiple"):
            sim.addAdditionalForce(multiple)
    assert sim.forceDict == {}
    assert sim.bondsForException == []
    assert sim._isForceDictEqualSystemForces()


@pytest.mark.parametrize("change", ["alias", "replace", "remove"])
def test_invalid_callback_preserves_existing_force_registration(tmp_path, change):
    sim = system(tmp_path)
    sim.addHarmonicBonds()
    sim.createSimulation()
    original = sim.forceDict.copy()

    def invalid():
        if change == "alias":
            sim.forceDict["Alias"] = sim.forceDict["HarmonicBond"]
        else:
            sim.addRepulsiveSoftCore()
            if change == "replace":
                sim.forceDict["HarmonicBond"] = openmm.CustomBondForce("r")
            else:
                del sim.forceDict["HarmonicBond"]

    with pytest.warns(UserWarning, match="user defined"):
        with pytest.raises(ValueError, match="alias|remove or replace"):
            sim.addAdditionalForce(invalid)
    assert sim.forceDict == original
    assert sim._isForceDictEqualSystemForces()


def test_late_api_requires_initialized_context(tmp_path):
    sim = system(tmp_path)
    with pytest.raises(ValueError, match="Create the simulation"):
        sim.addAdditionalForce(sim.addRepulsiveSoftCore)
    assert sim.forceDict == {}
