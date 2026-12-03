"""Console-script layout checks without requiring a Windows runner."""
import importlib.util
from pathlib import Path
import sys

import pytest

_spec = importlib.util.spec_from_file_location("validate_cli_platforms", Path(__file__).resolve().parents[1] / "scripts" / "validate.py")
validate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate)


@pytest.mark.parametrize("name", ["openmichrom-convert", "openmichrom-test"])
@pytest.mark.parametrize("directory", ["Scripts", "bin"])
def test_windows_launcher_is_executed_directly(tmp_path, name, directory):
    launcher = tmp_path / directory / f"{name}.exe"
    launcher.parent.mkdir()
    launcher.touch()
    assert validate.installed_cli_command(tmp_path, name, windows=True) == [str(launcher)]


def test_unix_launcher_uses_validation_interpreter(tmp_path):
    launcher = tmp_path / "bin" / "openmichrom-test"
    launcher.parent.mkdir()
    launcher.touch()
    assert validate.installed_cli_command(tmp_path, "openmichrom-test", windows=False) == [sys.executable, str(launcher)]


@pytest.mark.parametrize("windows", [True, False])
def test_missing_launcher_is_a_failure(tmp_path, windows):
    with pytest.raises(SystemExit, match="missing openmichrom-test CLI"):
        validate.installed_cli_command(tmp_path, "openmichrom-test", windows=windows)
