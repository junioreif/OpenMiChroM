"""Exercise tutorial batch-script contracts without launching simulations/jobs."""

from pathlib import Path
import runpy
import shlex
import sys

import h5py
import numpy as np
import pandas as pd
import pytest

import OpenMiChroM.ChromDynamics as dynamics
import OpenMiChroM.Optimization as optimization


SCRIPTS = Path(__file__).resolve().parents[1] / "Tutorials/MiChroM_Optimization/scripts"
FITTERS = ["runOpt.py", "aries/run_opt_step_types.py"]


@pytest.fixture
def batch_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sequence = tmp_path / "sequence.txt"
    sequence.write_text("1 A1\n2 B1\n3 A1\n")
    tables = tmp_path / "lambdas"
    tables.mkdir()
    pd.DataFrame([[-.2, -.3], [-.3, -.4]], columns=["A1", "B1"]).to_csv(tables / "lambda_0", index=False)
    target = tmp_path / "contact_probability.npy"
    np.save(target, [[1, .2, .3], [.2, 1, .4], [.3, .4, 1]])
    instances = []

    class Training:
        def __init__(self, *, ChromSeq, TypesTable, **kwargs):
            assert Path(ChromSeq) == sequence
            assert Path(TypesTable) == tables / "lambda_0"
            self.size = 3
            self.Pold = np.zeros((3, 3))
            self.Pold_type = np.zeros((2, 2))
            self.PiPj_type = np.zeros((3, 3))
            self.Nframes = 0
            self.calls = []
            instances.append(self)

        def get_lambdas_types(self, **kwargs):
            self.calls.append(kwargs)
            return pd.DataFrame([[-.11, -.12], [-.12, -.13]], columns=["A1", "B1"])

        def calc_phi_sim_types(self):
            return np.full((2, 2), .3)

        def calc_phi_exp_types(self):
            return np.full((2, 2), .4)

        def get_HiC_sim(self):
            return np.full((3, 3), .3)

        def prob_calculation_types(self, positions):
            self.Nframes += 1

    monkeypatch.setattr(optimization, "CustomMiChroMTraining", Training)
    return sequence, tables, target, instances


def run_fitter(monkeypatch, name, case, replicas=()):
    sequence, tables, target, _ = case
    script = SCRIPTS / name
    monkeypatch.setattr(sys, "argv", [str(script), "0", str(tables), str(sequence), str(target),
                                     *map(str, replicas)])
    runpy.run_path(str(script), run_name="__main__")


@pytest.mark.parametrize("name", FITTERS)
def test_batch_fitters_preserve_target_combine_replicas_and_update_once(tmp_path, monkeypatch, batch_case, name):
    _, tables, target, instances = batch_case
    original_target = target.read_bytes()
    replicas = []
    for number in (1, 2):
        suffix = f"0_{number}" if name.startswith("aries/") else str(number)
        folder = tmp_path / f"output_{suffix}"
        folder.mkdir()
        replicas.append(folder)
        for field, shape in [("Pold", (3, 3)), ("Pold_type", (2, 2)), ("PiPj_type", (3, 3))]:
            with h5py.File(folder / f"{field}_{suffix}.h5", "w") as handle:
                handle[field] = np.full(shape, number)
        with h5py.File(folder / f"Nframes_{suffix}.h5", "w") as handle:
            handle["Nframes"] = number + 1

    run_fitter(monkeypatch, name, batch_case, replicas)
    trainer = instances[-1]
    assert trainer.Nframes == 5
    for name_ in ("Pold", "Pold_type", "PiPj_type"):
        np.testing.assert_array_equal(getattr(trainer, name_), 3)
    assert len(trainer.calls) == 1
    call = trainer.calls[0]
    assert Path(call["exp_map"]) == target
    assert call["require_full_rank"] is True
    assert call["damp"] == (3e-7 if name.startswith("aries/") else 1e-6)
    np.testing.assert_array_equal(pd.read_csv(tables / "lambda_1").values, [[-.11, -.12], [-.12, -.13]])
    assert target.read_bytes() == original_target


@pytest.mark.parametrize("name", FITTERS)
@pytest.mark.parametrize("invalid", ["counts", "nan", "negative", "asymmetric", "rectangular", "wrong_beads", "raw_text"])
def test_batch_fitters_reject_invalid_targets_before_fitting(monkeypatch, batch_case, name, invalid):
    _, tables, target, instances = batch_case
    values = np.load(target)
    if invalid == "counts":
        values *= 10
    elif invalid == "nan":
        values[0, 1] = np.nan
    elif invalid == "negative":
        values[0, 1] = -.1
    elif invalid == "asymmetric":
        values[0, 1] = .9
    elif invalid == "rectangular":
        values = values[:2]
    elif invalid == "wrong_beads":
        values = values[:2, :2]
    if invalid == "raw_text":
        target = target.with_suffix(".dense")
        np.savetxt(target, values)
        batch_case = (*batch_case[:2], target, instances)
    else:
        np.save(target, values)
    with pytest.raises(ValueError, match="probability|bead count"):
        run_fitter(monkeypatch, name, batch_case)
    assert not any(instance.calls for instance in instances)
    assert not (tables / "lambda_1").exists()


def test_generic_simulation_passes_current_table_and_writes_replica_suffix(tmp_path, monkeypatch, batch_case):
    sequence, tables, _, instances = batch_case
    output = tmp_path / "output_2"

    class Simulation:
        def __init__(self, **kwargs):
            pass

        def saveFolder(self, folder):
            self.folder = folder
            Path(folder).mkdir()

        def createSpringSpiral(self, **kwargs):
            return np.zeros((3, 3))

        def getPositions(self):
            return np.zeros((3, 3))

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(dynamics, "MiChroM", Simulation)
    script = SCRIPTS / "runSim.py"
    monkeypatch.setattr(sys, "argv", [str(script), "2", str(sequence), str(tables / "lambda_0"), str(output)])
    runpy.run_path(str(script), run_name="__main__")
    assert instances[-1].Nframes == 5000
    for field in ("Pold", "Pold_type", "PiPj_type", "Nframes"):
        assert (output / f"{field}_2.h5").is_file()


def test_launcher_argument_contracts():
    launcher = (SCRIPTS / "aries/run_types.sh").read_text().splitlines()
    command = next(line for line in launcher if line.startswith("sbatch "))
    assert shlex.split(command) == ["sbatch", "run_opt_sim_step_types.slurm", "$sequence", "$iteration", "$probability_target"]
    receiver = (SCRIPTS / "aries/run_opt_sim_step_types.slurm").read_text()
    assert "sequence=$1" in receiver and "iteration=$2" in receiver and "probability_target=$3" in receiver
    generic = (SCRIPTS / "runCreatelambda.slurm").read_text()
    assert "probability_target=../iteration_0/contact_probability.npy" in generic
    command = next(line for line in generic.splitlines() if line.startswith("python runOpt.py "))
    assert shlex.split(command)[2:6] == ["0", "../input/", "../input/seq_chr10_100k.txt", "$probability_target"]
