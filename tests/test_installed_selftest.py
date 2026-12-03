"""The installed-package smoke runner must work without repository fixtures."""

from collections import Counter
import importlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import urllib.request

import openmm
import pytest


GROUPS = ("simulation", "training", "cndb", "converters", "stream", "variants", "loops")
THREAD_ENV = ("OPENMM_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
              "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@pytest.fixture
def runner():
    return importlib.import_module("OpenMiChroM.test")


def install_checks(monkeypatch, runner, *, fail=None):
    seen = []

    def check(name):
        def execute(root, platform, threads):
            assert Path(root).is_dir()
            assert platform in {"CPU", "Reference", "CUDA", "OpenCL"}
            assert threads > 0
            seen.append(name)
            (Path(root) / f"{name}.txt").write_text("temporary check output")
            if name == fail:
                raise RuntimeError("intentional self-test failure")
        return execute

    monkeypatch.setattr(runner, "_CHECKS", {name: check(name) for name in GROUPS})
    return seen


def test_list_contains_all_groups_without_running_checks(runner, monkeypatch, capsys):
    monkeypatch.setattr(runner, "run", lambda *args, **kwargs: pytest.fail("--list must not execute checks"))
    assert runner.main(["--list"]) == 0
    output = capsys.readouterr().out
    assert all(name in output for name in GROUPS)
    assert tuple(runner._CHECKS) == GROUPS


def test_cli_default_routes_all_groups_on_one_cpu_thread(runner, monkeypatch):
    calls = []

    def successful(tests=None, **kwargs):
        calls.append((tests, kwargs))
        return True

    monkeypatch.setattr(runner, "run", successful)
    assert runner.main([]) == 0
    assert calls == [(None, {"platform": "CPU", "threads": 1, "verbose": False})]


def test_repeatable_selection_runs_only_requested_groups(runner, monkeypatch):
    seen = install_checks(monkeypatch, runner)
    assert runner.main(["--only", "loops", "--only", "training", "--only", "loops",
                        "--platform", "Reference", "--threads", "2"]) == 0
    assert Counter(seen) == {"loops": 1, "training": 1}
    seen.clear()
    assert runner.run("cndb") is True
    assert seen == ["cndb"]


@pytest.mark.parametrize("args", [
    ["--only", "unknown"], ["--threads", "0"], ["--threads", "-1"],
    ["--threads", "1.5"], ["--platform", "invalid"], ["--unknown"],
])
def test_invalid_cli_arguments_return_usage_error(runner, args):
    with pytest.raises(SystemExit) as exc:
        runner.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("kwargs", [
    {"tests": []}, {"tests": ["unknown"]}, {"threads": 0}, {"threads": True},
    {"threads": 1.5}, {"platform": "invalid"},
])
def test_invalid_library_arguments_raise_without_execution(runner, monkeypatch, kwargs):
    seen = install_checks(monkeypatch, runner)
    with pytest.raises(ValueError):
        runner.run(**kwargs)
    assert not seen


@pytest.mark.parametrize("verbose", [False, True])
def test_failure_is_not_hidden_by_a_later_success(runner, monkeypatch, capsys, verbose):
    seen = install_checks(monkeypatch, runner, fail="simulation")
    args = ["--only", "simulation", "--only", "cndb"] + (["--verbose"] if verbose else [])
    assert runner.main(args) == 1
    assert seen == ["simulation", "cndb"]
    captured = capsys.readouterr()
    assert "intentional self-test failure" in captured.out + captured.err


@pytest.mark.parametrize("failure", [None, "simulation"])
def test_library_call_restores_environment_and_leaves_cwd_untouched(
    runner, monkeypatch, tmp_path, failure,
):
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("existing user content")
    for i, key in enumerate(THREAD_ENV):
        if i % 2:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, "3")
    before_env = dict(os.environ)
    install_checks(monkeypatch, runner, fail=failure)
    assert runner.run(["simulation"], threads=1) is (failure is None)
    assert Path.cwd() == tmp_path
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_text() == "existing user content"
    assert dict(os.environ) == before_env


def test_all_real_groups_work_from_empty_directory_without_external_network(
    runner, monkeypatch, tmp_path, capsys,
):
    monkeypatch.chdir(tmp_path)
    before_threads = {key: os.environ.get(key) for key in THREAD_ENV}
    original_connect = socket.socket.connect

    def loopback_only(sock, address):
        if isinstance(address, tuple):
            assert address[0] in {"127.0.0.1", "localhost", "::1"}, "Self-tests must not download data"
        return original_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    assert runner.run(platform="CPU", threads=1, verbose=True) is True
    output = capsys.readouterr().out
    assert all(name in output for name in GROUPS)
    assert Path.cwd() == tmp_path and not list(tmp_path.iterdir())
    # Scientific dependency imports may initialize their own runtime flags;
    # the runner must restore every thread limit that it temporarily changes.
    assert {key: os.environ.get(key) for key in THREAD_ENV} == before_threads


def test_reference_platform_runs_real_simulation_without_substitution(runner, monkeypatch):
    original = openmm.Context.__init__
    used = []

    def record(context, *args, **kwargs):
        original(context, *args, **kwargs)
        used.append(context.getPlatform().getName())

    monkeypatch.setattr(openmm.Context, "__init__", record)
    assert runner.run(["simulation"], platform="Reference", threads=1) is True
    assert used and set(used) == {"Reference"}


def test_stream_stays_on_loopback_with_user_proxy_and_restores_settings(runner, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(key, "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "example.org")
    monkeypatch.setenv("NO_PROXY", "example.net")
    monkeypatch.setattr(urllib.request, "_opener", None)
    before = dict(os.environ)
    assert runner.run(["stream"], platform="CPU", threads=1) is True
    assert dict(os.environ) == before
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("platform", ["CUDA", "OpenCL"])
def test_unavailable_requested_gpu_fails_without_cpu_fallback(runner, monkeypatch, platform):
    original = openmm.Platform.getPlatformByName
    requested = []

    def missing(name):
        requested.append(name)
        if name == platform:
            raise RuntimeError(f"{name} deliberately unavailable")
        return original(name)

    monkeypatch.setattr(openmm.Platform, "getPlatformByName", missing)
    assert runner.run(["simulation"], platform=platform, threads=1) is False
    assert platform in requested
    assert "CPU" not in requested and "Reference" not in requested


@pytest.mark.parametrize("mode, expected", [("list", 0), ("bad_args", 2), ("failure", 1)])
def test_module_entrypoint_preserves_exit_status(runner, tmp_path, mode, expected):
    environment = os.environ.copy()
    package_root = str(Path(runner.__file__).resolve().parents[1])
    environment["PYTHONPATH"] = package_root + os.pathsep + environment.get("PYTHONPATH", "")
    if mode == "failure":
        # Exercise the __main__ footer with a deterministic failed OpenMM
        # platform lookup, regardless of which accelerators the host provides.
        script = (
            "import openmm, runpy, sys\n"
            "def unavailable(name):\n"
            "    raise RuntimeError('intentional entrypoint failure')\n"
            "openmm.Platform.getPlatformByName = unavailable\n"
            "sys.argv = ['OpenMiChroM.test', '--only', 'simulation']\n"
            "runpy.run_module('OpenMiChroM.test', run_name='__main__')\n"
        )
        command = [sys.executable, "-c", script]
    else:
        command = [sys.executable, "-m", "OpenMiChroM.test"]
        command += ["--list"] if mode == "list" else ["--threads", "0"]
    result = subprocess.run(command, cwd=tmp_path, env=environment, text=True,
                            capture_output=True, timeout=45)
    assert result.returncode == expected, result.stdout + result.stderr
    if mode == "failure":
        assert "intentional entrypoint failure" in result.stdout + result.stderr
    assert not list(tmp_path.iterdir())
