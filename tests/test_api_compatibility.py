import ast
import importlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import OpenMiChroM
from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.CndbTools import CndbTools, cndbTools
from OpenMiChroM.Optimization import AdamTraining, CustomMiChroMTraining


@pytest.mark.parametrize(
    "module_name",
    [
        "OpenMiChroM",
        "OpenMiChroM.ChromDynamics",
        "OpenMiChroM.CndbTools",
        "OpenMiChroM.Converters",
        "OpenMiChroM.CustomReporter",
        "OpenMiChroM.Integrators",
        "OpenMiChroM.Optimization",
        "OpenMiChroM._cndb_stream",
    ],
)
def test_public_modules_import(module_name):
    assert importlib.import_module(module_name) is not None


def test_package_documentation_and_conda_recipe_versions_agree():
    root = Path(__file__).resolve().parents[1]
    conf = (root / "docs/source/conf.py").read_text()
    recipe = (root / "meta.yaml").read_text()
    assert re.search(r"^release = ['\"]([^'\"]+)", conf, re.MULTILINE).group(1) == OpenMiChroM.__version__
    assert re.search(r'\{% set version = "([^"]+)"', recipe).group(1) == OpenMiChroM.__version__


def test_analysis_namespace_can_load_without_openmm():
    code = """
import sys
sys.modules["openmm"] = sys.modules["simtk"] = None
from OpenMiChroM import CndbTools, cndbTools, convert
assert CndbTools is cndbTools and callable(convert)
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)


def test_cndbtools_class_capitalization_alias_is_backward_compatible():
    assert CndbTools is cndbTools
    assert OpenMiChroM.CndbTools is cndbTools
    assert OpenMiChroM.cndbTools is cndbTools


@pytest.mark.parametrize("platform,prop", [
    ("CUDA", "CudaDeviceIndex"), ("HIP", "HipDeviceIndex"), ("OpenCL", "OpenCLDeviceIndex"),
])
@pytest.mark.parametrize("kwargs,expected", [
    ({}, None), ({"gpu": "1"}, "1"), ({"deviceIndex": 2}, "2"),
    ({"gpu": "1", "deviceIndex": "0"}, "0"), ({"deviceIndex": "0,1"}, "0,1"),
])
def test_setup_respects_gpu_device_selection(monkeypatch, platform, prop, kwargs, expected):
    import openmm

    # Test property construction without needing a GPU or creating a Context.
    monkeypatch.setattr(openmm.Platform, "getPlatformByName", staticmethod(lambda name: name))
    sim = MiChroM(verbose=False)
    sim.setup(platform=platform, **kwargs)
    if expected is None:
        assert prop not in sim.properties  # OpenMM chooses automatically.
    else:
        assert sim.properties[prop] == expected


def test_cpu_setup_does_not_receive_gpu_properties():
    sim = MiChroM(verbose=False)
    sim.setup(platform="CPU", gpu="1", deviceIndex="2")
    assert sim.properties == {}


def test_converter_functions_are_available_from_the_package_namespace():
    converter_module = importlib.import_module("OpenMiChroM.Converters")
    names = (
        "convert",
        "ndb_to_cndb",
        "cndb_to_ndb",
        "ndb_to_pdb",
        "pdb_to_ndb",
        "ndb_to_spw",
        "spw_to_ndb",
        "gro_to_ndb",
        "csv_to_ndb",
    )

    assert all(getattr(OpenMiChroM, name) is getattr(converter_module, name) for name in names)


def test_adam_getpars_deprecated_wrapper_matches_supported_method(tmp_path):
    matrix = np.array(
        [
            [1.0, 4.0, 2.0, 1.0],
            [4.0, 1.0, 3.0, 1.0],
            [2.0, 3.0, 1.0, 2.0],
            [1.0, 1.0, 2.0, 1.0],
        ]
    )
    hic_path = tmp_path / "hic.npy"
    np.save(hic_path, matrix)
    supported = AdamTraining(update_storagePath=tmp_path / "supported")
    deprecated = AdamTraining(update_storagePath=tmp_path / "deprecated")

    supported.getHiCexp(hic_path, neighbors=1)
    with pytest.warns(DeprecationWarning, match="getHiCexp"):
        deprecated.getPars(hic_path, neighbors=1)

    np.testing.assert_allclose(deprecated.expHiC, supported.expHiC, rtol=0, atol=0)
    np.testing.assert_allclose(deprecated.Pi, supported.Pi, rtol=0, atol=0)
    assert deprecated.NFrames == supported.NFrames == 0


def test_training_normalization_wrappers_preserve_identical_numerical_behavior(tmp_path):
    matrix = np.array(
        [
            [np.nan, 4.0, 2.0],
            [4.0, np.inf, 1.0],
            [2.0, 1.0, 0.0],
        ]
    )
    expected = np.array(
        [
            [1.0, 1.0, 0.5],
            [1.0, 1.0, 1.0],
            [0.5, 1.0, 1.0],
        ]
    )
    adam = AdamTraining(update_storagePath=tmp_path / "adam")
    custom = CustomMiChroMTraining.__new__(CustomMiChroMTraining)

    np.testing.assert_allclose(adam.normalize_matrix(matrix.copy()), expected)
    np.testing.assert_allclose(custom.normalize_matrix(matrix.copy()), expected)


def test_no_duplicate_method_definitions_in_first_party_modules():
    package_dir = Path(OpenMiChroM.__file__).parent
    duplicates = []
    for path in package_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            names = [child.name for child in node.body if isinstance(child, ast.FunctionDef)]
            duplicates.extend(
                f"{path.name}:{node.name}.{name}" for name in names if names.count(name) > 1
            )
    assert sorted(set(duplicates)) == []
