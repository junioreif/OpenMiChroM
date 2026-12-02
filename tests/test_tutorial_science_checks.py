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
