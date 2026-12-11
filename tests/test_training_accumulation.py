"""Independent covariance accumulation and invalid Adam update regressions."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from OpenMiChroM.Optimization import (
    AdamTraining, CustomMiChroMTraining, FullTraining, _covariance_pseudoinverse,
)


def custom(tmp_path):
    sequence = tmp_path / "seq.txt"
    sequence.write_text("1 A1\n2 A1\n3 A1\n4 A1\n")
    table = tmp_path / "types.csv"
    table.write_text("A1\n-0.2\n")
    ic = tmp_path / "ic.dat"
    ic.write_text("-0.3\n")
    return CustomMiChroMTraining(sequence, table, IClist=ic, dinit=3, dend=3)


XYZ = np.column_stack((np.arange(4) * 1.1, np.zeros((4, 2))))


@pytest.mark.parametrize("mode", ["IC", "types"])
@pytest.mark.parametrize("count", [10, 100, 1000])
@pytest.mark.parametrize("aggregated", [False, True])
def test_repeated_frames_have_no_resolved_covariance(tmp_path, mode, count, aggregated):
    trainer = custom(tmp_path)
    for _ in range(count):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ)
    if aggregated:
        # The documented HDF5/replica workflow loads raw sums into a new trainer.
        restored = custom(tmp_path)
        restored.Nframes = trainer.Nframes
        restored.Pold = trainer.Pold.copy()
        restored.Pold_type = trainer.Pold_type.copy()
        setattr(restored, "PiPj_" + ("IC" if mode == "IC" else "type"),
                getattr(trainer, "PiPj_" + ("IC" if mode == "IC" else "type")).copy())
        trainer = restored
    target = tmp_path / "target.npy"
    np.save(target, np.ones((4, 4)))
    with pytest.raises(ValueError, match="covariance rank 0/1"):
        getattr(trainer, f"get_lambdas_{mode}")(
            target, write_error=False, require_full_rank=True)
    assert not hasattr(trainer, "lambdas_new")
    result = getattr(trainer, f"get_lambdas_{mode}")(target, write_error=False)
    np.testing.assert_array_equal(np.asarray(result), [-0.3] if mode == "IC" else [[-0.2]])


@pytest.mark.parametrize("count", [1, 10, 1000])
def test_full_training_constant_frames_do_not_invert_roundoff(tmp_path, count):
    target = tmp_path / "target.npy"
    np.save(target, np.ones((4, 4)))
    trainer = FullTraining(target, reduce=False)
    for _ in range(count):
        trainer.probCalc(XYZ)
    np.testing.assert_array_equal(trainer.getLambdas().toarray(), np.zeros((4, 4)))


@pytest.mark.parametrize("repeats", [1, 10, 100])
def test_full_training_matches_centered_reference_and_sample_duplication(tmp_path, repeats):
    target = tmp_path / "target.npy"
    np.save(target, np.full((4, 4), 0.5))
    trainer = FullTraining(target, reduce=False)
    trainer.getHiCexp(target, norm=False)
    states = np.random.default_rng(47).normal(size=(12, 4, 3))
    observables = []
    for state in states:
        distance = np.linalg.norm(state[:, None] - state[None, :], axis=-1)
        contacts = (1 + np.tanh(trainer.mi * (trainer.rc - distance))) / 2
        observables.append(contacts[trainer.rows, trainer.cols])
    samples = np.asarray(observables)
    centered = samples - samples.mean(axis=0)
    covariance = centered.T @ centered / len(samples)
    expected = np.linalg.solve(covariance, trainer.values - samples.mean(axis=0))
    for _ in range(repeats):
        for state in states:
            trainer.probCalc(state)
    actual = trainer.getLambdas().toarray()[trainer.rows, trainer.cols]
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_custom_training_matches_centered_scalar_reference(tmp_path, mode):
    trainer = custom(tmp_path)
    samples = []
    for spacing in (0.4, 0.6, 0.8, 1.0):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ * spacing)
        samples.append(trainer.P[0, 3] if mode == "IC" else
                       trainer.P[~np.eye(4, dtype=bool)].mean())
    target = tmp_path / "target.npy"
    np.save(target, np.full((4, 4), 0.5))
    variance = np.mean(np.square(np.asarray(samples) - np.mean(samples)))
    initial = -0.3 if mode == "IC" else -0.2
    result = getattr(trainer, f"get_lambdas_{mode}")(
        target, damp=0.01, write_error=False, require_full_rank=True)
    np.testing.assert_allclose(np.asarray(result).ravel(),
                               [initial - 0.01 * (0.5 - np.mean(samples)) / variance],
                               rtol=1e-12, atol=1e-12)


def adam(tmp_path):
    target = tmp_path / "target.npy"
    np.save(target, np.full((4, 4), 0.5))
    table = tmp_path / "lambda.csv"
    pd.DataFrame(np.full((4, 4), -0.2), columns=list("ABCD")).to_csv(table, index=False)
    trainer = AdamTraining(update_storagePath=tmp_path / "adam", updateNeeded=True)
    trainer.getHiCexp(target, norm=False)
    return trainer, table


@pytest.mark.parametrize("method", ["classic", "qh"])
def test_adam_fixed_and_filtered_pairs_ignore_old_momentum(tmp_path, method):
    trainer, table = adam(tmp_path)
    trainer.method = method
    trainer.probCalc(XYZ)
    trainer.getLamb(table)
    assert trainer.m_dw[0, 3] and trainer.m_dw[0, 1]

    # Resume with a new neighbor cutoff and freeze the (3, 0) interaction.
    trainer = AdamTraining(update_storagePath=trainer.adamStorage, updateNeeded=True, method=method)
    trainer.getHiCexp(tmp_path / "target.npy", norm=False, neighbors=1)
    trainer.probCalc(XYZ)
    weights = trainer.getLamb(table, fixedPoints=[(np.int64(3), 0)]).values
    frozen = np.eye(4, dtype=bool) | np.eye(4, k=1, dtype=bool) | np.eye(4, k=-1, dtype=bool)
    frozen[3, 0] = frozen[0, 3] = True
    np.testing.assert_array_equal(weights[frozen], -0.2)
    np.testing.assert_array_equal(weights, weights.T)
    assert np.all(weights[~frozen] != -0.2)
    restored = AdamTraining(update_storagePath=trainer.adamStorage, updateNeeded=True)
    for state in (trainer, restored):
        np.testing.assert_array_equal(state.m_dw[frozen], 0)
        np.testing.assert_array_equal(state.v_dw[frozen], 0)
    # Fixed interactions are still measured, but never fitted.
    trainer.reset_Pi()
    trainer.probCalc(XYZ)
    np.testing.assert_array_equal(trainer.getLamb(table).values[frozen], -0.2)
    assert trainer.phi_sim[0, 3] == trainer.Pi[0, 3] > 0
    assert trainer.phi_sim[0, 1] == 0


@pytest.mark.parametrize("mode", ["IC", "types"])
@pytest.mark.parametrize("invalid", ["smaller", "larger", "nan", "coefficient", "damp"])
def test_custom_rejects_invalid_fit_before_diagnostics(tmp_path, monkeypatch, mode, invalid):
    monkeypatch.chdir(tmp_path)
    trainer = custom(tmp_path)
    for spacing in (0.6, 1.0):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ * spacing)
    size = {"smaller": 3, "larger": 5}.get(invalid, 4)
    target = np.full((size, size), 0.5)
    if invalid == "nan":
        target[0, 3] = np.nan
    if invalid == "coefficient":
        if mode == "IC":
            np.savetxt(trainer.IClist, [np.inf])
        else:
            trainer.lambdas_old[0, 0] = np.inf
    np.save("map.npy", target)
    with pytest.raises(ValueError, match="finite|sequence"):
        getattr(trainer, f"get_lambdas_{mode}")("map.npy", damp=np.nan if invalid == "damp" else 1e-6)
    assert not hasattr(trainer, "lambdas_new")
    assert not (tmp_path / f"tolerance_and_pearson_{mode}").exists()


def test_pearson_is_read_only_and_preserves_rng(tmp_path):
    trainer = custom(tmp_path)
    trainer.prob_calculation_IC(XYZ)
    target = np.full((4, 4), 0.5)
    target[0, 3] = target[3, 0] = 0.0009
    np.save(tmp_path / "map.npy", target)
    trainer.get_HiC_exp(tmp_path / "map.npy")
    before = trainer.expHiC.copy()
    state = random.getstate()
    assert np.isfinite(trainer.get_Pearson())
    np.testing.assert_array_equal(trainer.expHiC, before)
    assert random.getstate() == state


@pytest.mark.parametrize("first, other", [("types", "IC"), ("IC", "types")])
def test_custom_rejects_mixed_observables_before_mutation(tmp_path, first, other):
    trainer = custom(tmp_path)
    getattr(trainer, f"prob_calculation_{first}")(XYZ)
    original = trainer.P.copy()
    with pytest.raises(ValueError, match="separate"):
        getattr(trainer, f"prob_calculation_{other}")(XYZ * 2)
    with pytest.raises(ValueError, match="separate"):
        getattr(trainer, f"get_lambdas_{other}")(tmp_path / "not_read.npy")
    assert trainer.Nframes == 1
    np.testing.assert_array_equal(trainer.Pold, original)
    np.testing.assert_array_equal(trainer.P, original)


@pytest.mark.parametrize("invalid", ["zero_frames", "nan_contacts", "inf_weights", "nan_target"])
def test_invalid_adam_update_does_not_change_or_persist_optimizer_state(tmp_path, invalid):
    trainer, table = adam(tmp_path)
    if invalid != "zero_frames":
        trainer.probCalc(XYZ)
    if invalid == "nan_contacts":
        trainer.Pi[0, 3] = np.nan
    elif invalid == "inf_weights":
        pd.DataFrame(np.full((4, 4), np.inf), columns=list("ABCD")).to_csv(table, index=False)
    elif invalid == "nan_target":
        trainer.phi_exp[0, 3] = np.nan
    with pytest.raises(ValueError, match="frame|finite"):
        trainer.getLamb(table)
    assert trainer.t == 1
    assert trainer.m_dw is None and trainer.v_dw is None
    assert not list(Path(trainer.adamStorage).iterdir())


def test_adam_overflow_is_rejected_before_optimizer_state_changes(tmp_path):
    trainer, table = adam(tmp_path)
    trainer.NFrames = 1
    trainer.Pi[:] = 1e200
    with pytest.raises(ValueError, match="finite"):
        trainer.getLamb(table)
    assert trainer.t == 1
    assert trainer.m_dw is None and trainer.v_dw is None
    assert not list(Path(trainer.adamStorage).iterdir())


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_covariance_rejects_invalid_sample_counts(count):
    with pytest.raises(ValueError, match="sample count"):
        _covariance_pseudoinverse([[0.3]], [0.5], sample_count=count)


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_external_moment_changes_do_not_use_stale_centered_covariance(tmp_path, mode):
    trainer = custom(tmp_path)
    for _ in range(10):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ)
    # Replacing public sums with a different, informative distribution must
    # not retain the old zero centered covariance, even at the same count.
    mean, variance = 0.3, 0.02
    if mode == "IC":
        trainer.Pold[:] = mean * trainer.Nframes
        trainer.PiPj_IC[:] = (mean**2 + variance) * trainer.Nframes
    else:
        trainer.Pold_type[:] = mean * trainer.Nframes
        trainer.PiPj_type[:] = (mean**2 + variance) * trainer.Nframes
    target = tmp_path / "target.npy"
    np.save(target, np.full((4, 4), 0.5))
    with pytest.warns(RuntimeWarning, match="modified outside sampling"):
        updated = getattr(trainer, f"get_lambdas_{mode}")(
            target, damp=0.01, write_error=False, require_full_rank=True)
    initial = -0.3 if mode == "IC" else -0.2
    np.testing.assert_allclose(np.asarray(updated).ravel(), [initial - 0.01 * 0.2 / variance])


@pytest.mark.parametrize("mode", ["IC", "types"])
def test_reset_public_accumulators_starts_new_centered_sample(tmp_path, mode):
    trainer = custom(tmp_path)
    for spacing in (0.5, 1.5):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ * spacing)
    trainer.Nframes = 0
    trainer.Pold.fill(0)
    trainer.Pold_type.fill(0)
    trainer.PiPj_IC.fill(0)
    trainer.PiPj_type.fill(0)
    for _ in range(10):
        getattr(trainer, f"prob_calculation_{mode}")(XYZ)
    target = tmp_path / "target.npy"
    np.save(target, np.ones((4, 4)))
    with pytest.raises(ValueError, match="covariance rank 0/1"):
        getattr(trainer, f"get_lambdas_{mode}")(
            target, write_error=False, require_full_rank=True)


def test_adam_rejected_second_step_preserves_saved_moments(tmp_path):
    trainer, table = adam(tmp_path)
    trainer.probCalc(XYZ)
    trainer.getLamb(table)
    iteration, moment, velocity = trainer.t, trainer.m_dw.copy(), trainer.v_dw.copy()
    saved = {p.name: p.read_bytes() for p in Path(trainer.adamStorage).iterdir()}
    trainer.Pi[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        trainer.getLamb(table)
    assert trainer.t == iteration
    np.testing.assert_array_equal(trainer.m_dw, moment)
    np.testing.assert_array_equal(trainer.v_dw, velocity)
    assert {p.name: p.read_bytes() for p in Path(trainer.adamStorage).iterdir()} == saved


def test_full_training_strict_rank_and_raw_aggregate_path(tmp_path):
    target = tmp_path / "target.npy"
    np.save(target, np.ones((4, 4)))
    sampled = FullTraining(target, reduce=False)
    for _ in range(100):
        sampled.probCalc(XYZ)
    restored = FullTraining(target, reduce=False)
    restored.Pi = sampled.Pi.copy()
    restored.PiPj = sampled.PiPj.copy()
    restored.NFrames = sampled.NFrames
    for trainer in (sampled, restored):
        with pytest.raises(ValueError, match="covariance rank 0/3"):
            trainer.getLambdas(require_full_rank=True)
        np.testing.assert_array_equal(trainer.getLambdas().toarray(), np.zeros((4, 4)))


def test_centered_accumulation_resolves_small_real_variance_without_clipping(tmp_path):
    trainer = custom(tmp_path)
    samples = []
    for _ in range(50):
        for offset in (-1e-8, 1e-8):
            positions = XYZ.copy()
            positions[3, 0] = trainer.r_cut + offset
            trainer.prob_calculation_IC(positions)
            samples.append(trainer.P[0, 3])
    # This variance is below the raw second-moment subtraction precision but
    # remains resolvable when computed directly from centered observables.
    precise = np.asarray(samples, dtype=np.longdouble)
    mean = precise.mean()
    variance = np.square(precise - mean).mean()
    target = tmp_path / "target.npy"
    np.save(target, np.full((4, 4), 0.5 + 1e-8))
    actual = trainer.get_lambdas_IC(target, damp=1e-12, write_error=False, require_full_rank=True)
    expected = -0.3 - 1e-12 * (np.longdouble(0.5 + 1e-8) - mean) / variance
    np.testing.assert_allclose(actual, [float(expected)], rtol=1e-11)
    restored = custom(tmp_path)
    restored.Nframes, restored.Pold, restored.PiPj_IC = trainer.Nframes, trainer.Pold.copy(), trainer.PiPj_IC.copy()
    with pytest.raises(ValueError, match="covariance rank 0/1"):
        restored.get_lambdas_IC(target, write_error=False, require_full_rank=True)


def test_single_parameter_adam_restart_preserves_matrix_shape(tmp_path):
    trainer = AdamTraining(update_storagePath=tmp_path, updateNeeded=True)
    first = trainer._update(np.array([[-0.2]]), np.array([[0.1]]))
    restored = AdamTraining(update_storagePath=tmp_path, updateNeeded=True)
    assert restored.m_dw.shape == restored.v_dw.shape == (1, 1)
    np.testing.assert_allclose(restored._update(first, np.array([[-0.2]])),
                               trainer._update(first, np.array([[-0.2]])), rtol=0, atol=0)


@pytest.mark.parametrize("stage", ["iteration.txt", "moment.txt", "velocity.txt"])
def test_adam_checkpoint_staging_failure_preserves_previous_generation(tmp_path, monkeypatch, stage):
    import builtins
    trainer, table = adam(tmp_path)
    trainer.probCalc(XYZ)
    trainer.getLamb(table)
    folder = Path(trainer.adamStorage)
    saved = {p.name: p.read_bytes() for p in folder.iterdir()}
    iteration, moment, velocity = trainer.t, trainer.m_dw.copy(), trainer.v_dw.copy()
    real_open = builtins.open

    def fail_staging(file, mode="r", *args, **kwargs):
        path = Path(file)
        if mode == "w" and path.name == stage and path.parent.name.startswith(".adam-stage-"):
            raise OSError("injected staging failure")
        return real_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", fail_staging)
        with pytest.raises(OSError, match="staging failure"):
            trainer.getLamb(table)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == saved
    assert trainer.t == iteration
    np.testing.assert_array_equal(trainer.m_dw, moment)
    np.testing.assert_array_equal(trainer.v_dw, velocity)
    restored = AdamTraining(update_storagePath=folder, updateNeeded=True)
    assert restored.t == iteration
    np.testing.assert_array_equal(restored.m_dw, moment)
    np.testing.assert_array_equal(restored.v_dw, velocity)


@pytest.mark.parametrize("publication", ["moment.txt", "velocity.txt", "iteration.txt"])
@pytest.mark.parametrize("after_replace", [False, True])
def test_adam_partial_checkpoint_publication_blocks_restart(tmp_path, monkeypatch, publication, after_replace):
    import os
    trainer, table = adam(tmp_path)
    trainer.probCalc(XYZ)
    trainer.getLamb(table)
    folder = Path(trainer.adamStorage)
    iteration, moment, velocity = trainer.t, trainer.m_dw.copy(), trainer.v_dw.copy()
    real_replace = os.replace

    def fail_publication(source, destination):
        if Path(destination).name == publication:
            if after_replace:
                real_replace(source, destination)
            raise OSError("injected publication failure")
        return real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_publication)
        with pytest.raises(OSError, match="publication failure"):
            trainer.getLamb(table)
    assert trainer.t == iteration
    np.testing.assert_array_equal(trainer.m_dw, moment)
    np.testing.assert_array_equal(trainer.v_dw, velocity)
    assert (folder / ".checkpoint-in-progress").exists()
    assert not list(folder.glob(".adam-stage-*"))
    with pytest.raises(RuntimeError, match="checkpoint is incomplete or in use"):
        AdamTraining(update_storagePath=folder, updateNeeded=True)
    with pytest.raises(RuntimeError, match="checkpoint is incomplete or in use"):
        trainer.getLamb(table)


def test_adam_existing_legacy_checkpoint_remains_readable(tmp_path):
    (tmp_path / "iteration.txt").write_text("5")
    np.savetxt(tmp_path / "moment.txt", [[0.1, 0.2], [0.3, 0.4]])
    np.savetxt(tmp_path / "velocity.txt", [[0.01, 0.02], [0.03, 0.04]])
    trainer = AdamTraining(update_storagePath=tmp_path, updateNeeded=True)
    assert trainer.t == 5
    np.testing.assert_array_equal(trainer.m_dw, [[0.1, 0.2], [0.3, 0.4]])
    np.testing.assert_array_equal(trainer.v_dw, [[0.01, 0.02], [0.03, 0.04]])
    assert not (tmp_path / ".checkpoint-in-progress").exists()


def test_adam_checkpoint_reader_excludes_concurrent_writer(tmp_path, monkeypatch):
    trainer, table = adam(tmp_path)
    trainer.probCalc(XYZ)
    trainer.getLamb(table)
    real_loadtxt = np.loadtxt

    def read_with_competing_writer(*args, **kwargs):
        with pytest.raises(RuntimeError, match="checkpoint is incomplete or in use"):
            trainer._saveParams(3, trainer.m_dw, trainer.v_dw)
        return real_loadtxt(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "loadtxt", read_with_competing_writer)
        restored = AdamTraining(update_storagePath=trainer.adamStorage, updateNeeded=True)
    assert restored.t == trainer.t


@pytest.mark.parametrize("broken", ["missing_iteration", "invalid_iteration", "missing_velocity"])
def test_adam_incomplete_legacy_checkpoint_is_not_silently_restarted(tmp_path, broken):
    (tmp_path / "iteration.txt").write_text("5" if broken != "invalid_iteration" else "broken")
    np.savetxt(tmp_path / "moment.txt", [[0.1]])
    np.savetxt(tmp_path / "velocity.txt", [[0.01]])
    if broken == "missing_iteration":
        (tmp_path / "iteration.txt").unlink()
    elif broken == "missing_velocity":
        (tmp_path / "velocity.txt").unlink()
    with pytest.raises(ValueError, match="[Cc]heckpoint"):
        AdamTraining(update_storagePath=tmp_path, updateNeeded=True)
