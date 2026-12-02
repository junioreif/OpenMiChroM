"""The reduced tutorials must reject invalid scientific state, not repair it."""
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.optimize import curve_fit
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parents[1] / "Tutorials"


def cell_source(path, cell_id):
    notebook = json.loads((ROOT / path).read_text())
    return "".join(next(c for c in notebook["cells"] if c.get("id") == cell_id)["source"])


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_ic_fit_rejects_nonfinite_parameters(fast, invalid):
    code = cell_source("MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb", "577c66fd06c6")
    namespace = dict(np=np, plt=plt, curve_fit=curve_fit,
                     lambdas_ic=np.full(198, invalid), TUTORIAL_FAST=fast)
    try:
        with pytest.raises(ValueError, match="non-finite"):
            exec(code, namespace)
    finally:
        plt.close("all")


@pytest.mark.parametrize("fast", [False, True])
def test_ic_fit_uses_finite_values_without_substitution(fast):
    code = cell_source("MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb", "577c66fd06c6")
    x = np.arange(3, 201)
    values = -0.2 / np.log(x) - 0.4 / x**2 - 0.3 / x
    namespace = dict(np=np, plt=plt, curve_fit=curve_fit, lambdas_ic=values, TUTORIAL_FAST=fast)
    try:
        exec(code, namespace)
        np.testing.assert_array_equal(namespace["y"], values)
        np.testing.assert_allclose(namespace["popt"], [0.2, 0.4, 0.3], atol=1e-8)
    finally:
        plt.close("all")


def test_active_notebook_rejects_silently_missing_force():
    code = cell_source("Active_Chromosome_Dynamics/Active_Polymer_Tutorial.ipynb", "362ea429bc0a")
    sim = SimpleNamespace(N=3, forceDict={}, addCorrelatedNoise=lambda **kwargs: None)
    with pytest.raises(AssertionError, match="active force"):
        exec(code, {"sim": sim, "np": np})


@pytest.mark.parametrize("fast,expected_steps", [(True, 60), (False, 530000)])
def test_staged_active_run_keeps_steps_without_stale_progress(fast, expected_steps):
    """A short collapse reporter must not keep reporting during production."""
    path = "Active_Chromosome_Dynamics/Active_Polymer_Tutorial.ipynb"
    calls = []
    sim = SimpleNamespace(createSimulation=lambda: None, run=lambda **kwargs: calls.append(kwargs),
                          getPositions=lambda: np.zeros((10, 3)))
    namespace = dict(sim=sim, np=np, TUTORIAL_FAST=fast, n=10)
    exec(cell_source(path, "911faa67f73b"), namespace)
    exec(cell_source(path, "f46669fe4dbc"), namespace)
    assert sum(call["nsteps"] for call in calls) == expected_steps
    assert all(call["report"] is False for call in calls)


def test_optimization_uses_one_normalized_target(tmp_path, monkeypatch):
    """Raw counts and missing entries must not leak into either fit target."""
    path = "MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb"
    raw_path = ROOT / "optimization_data/chr10_first512_100k.dense.gz"
    raw = np.loadtxt(raw_path)
    assert np.isnan(raw).any() and np.nanmax(raw) > 1
    monkeypatch.chdir(tmp_path)
    namespace = dict(np=np, plt=plt, mpl=matplotlib, Path=Path,
                     normalize=normalize, dense_path=raw_path, FULL_CHROMOSOME=False)
    try:
        exec(cell_source(path, "0634acace1ec"), namespace)
        target = np.load(namespace["probability_path"])
        assert np.isfinite(target).all()
        assert np.all((target >= 0) & (target <= 1))
        np.testing.assert_array_equal(target, target.T)
        np.testing.assert_array_equal(target, namespace["r"])
        np.testing.assert_array_equal(np.loadtxt(raw_path), raw)
        notebook = json.loads((ROOT / path).read_text())
        sources = ["".join(cell["source"]) for cell in notebook["cells"]
                   if cell["cell_type"] == "code"]
        for method in ("get_lambdas_types", "get_lambdas_IC"):
            fit_cell, = [source for source in sources if f".{method}(" in source]
            assert f".{method}(exp_map=probability_path" in fit_cell
        comparison_cells = [source for source in sources if "dense_exp =" in source]
        assert len(comparison_cells) == 2
        assert all("dense_exp = np.load(probability_path)" in source
                   for source in comparison_cells)
    finally:
        plt.close("all")


@pytest.mark.parametrize("cell_id,trainer_name,parameter_name", [
    ("6bf839f44dae", "inversion", "lambdas"),
    ("6f4747b4d832", "inversion_ic", "lambdas_ic"),
])
def test_reduced_optimization_explicitly_skips_underdetermined_updates(
    cell_id, trainer_name, parameter_name, capsys,
):
    calls = []
    trainer = SimpleNamespace(get_HiC_exp=lambda path: calls.append(path))
    namespace = {trainer_name: trainer, "TUTORIAL_FAST": True, "probability_path": "target.npy"}
    exec(cell_source("MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb", cell_id), namespace)
    assert namespace[parameter_name] is None
    assert calls == ["target.npy"]
    assert "skipped" in capsys.readouterr().out


def test_reduced_optimization_writes_no_parameter_files(tmp_path, monkeypatch, capsys):
    path = "MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb"
    monkeypatch.chdir(tmp_path)
    for cell_id, name in (("b7ae4d07fb22", "lambdas"), ("3306d770569b", "lambdas_ic")):
        code = cell_source(path, cell_id)
        save_block = code[code.index(f"if {name} is not None:"):]
        exec(save_block, {name: None, "np": np})
    namespace = {"lambdas_ic": None, "np": np}
    exec(cell_source(path, "577c66fd06c6"), namespace)
    assert not list(tmp_path.iterdir())
    assert "popt" not in namespace and "y" not in namespace
    assert "fit skipped" in capsys.readouterr().out
    exec(cell_source(path, "6d1fc7e26919"), {"lambdas": None})
    assert "update was skipped" in capsys.readouterr().out


@pytest.mark.parametrize("cell_id,trainer_name,method", [
    ("6bf839f44dae", "inversion", "get_lambdas_types"),
    ("6f4747b4d832", "inversion_ic", "get_lambdas_IC"),
])
def test_production_tutorial_requires_informative_covariance(cell_id, trainer_name, method):
    calls = []
    def update(**kwargs):
        calls.append(kwargs)
        return np.zeros(198)
    trainer = SimpleNamespace(**{method: update})
    namespace = {trainer_name: trainer, "TUTORIAL_FAST": False, "probability_path": "target.npy"}
    exec(cell_source("MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb", cell_id), namespace)
    assert calls[0]["require_full_rank"] is True


def test_full_inversion_plots_the_actual_training_target():
    from OpenMiChroM.Optimization import AdamTraining

    path = "Full_Inversion_Optimization/Tutorial_Full_Inversion_Optimization.ipynb"
    dense_path = ROOT / "optimization_data/chr10_first512_100k.dense.gz"
    namespace = dict(np=np, plt=plt, mpl=matplotlib, AdamTraining=AdamTraining,
                     dense_path=dense_path, FULL_CHROMOSOME=False)
    try:
        exec(cell_source(path, "3a452a60f947"), namespace)
        opt = AdamTraining(mu=3.22, rc=1.78, eta=0.01, it=1)
        opt.getHiCexp(dense_path)
        np.testing.assert_array_equal(namespace["r"], opt.expHiC)
        namespace["opt2"] = opt
        exec(cell_source(path, "130fc6dd0e17"), namespace)
        np.testing.assert_array_equal(namespace["r"], opt.expHiC)
    finally:
        plt.close("all")


def test_ic_contact_plot_uses_actual_genomic_separations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "iteration_ic_0").mkdir()
    target = tmp_path / "target.npy"
    np.save(target, np.eye(8))
    trainer = SimpleNamespace(dinit=3, calc_phi_sim_IC=lambda: np.full(5, .1),
                              calc_phi_exp_IC=lambda: np.full(5, .2),
                              get_HiC_sim=lambda: np.eye(8))
    fig, axes = plt.subplots()
    namespace = dict(np=np, plt=plt, mpl=matplotlib, inversion_ic=trainer,
                     probability_path=target, lambdas_ic=None)
    try:
        code = cell_source("MiChroM_Optimization/Tutorial_MiChroM_Optimization.ipynb", "3306d770569b")
        exec(code, namespace)
        assert len(axes.lines) == 2
        for line in axes.lines:
            np.testing.assert_array_equal(line.get_xdata(), np.arange(3, 8))
    finally:
        plt.close("all")
