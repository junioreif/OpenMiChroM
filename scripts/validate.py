#!/usr/bin/env python3
"""Run repeatable offline OpenMiChroM validation from the repository root."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_stage(name: str, command: list[str], *, cwd: Path = REPO_ROOT, env=None) -> None:
    print(f"\n=== {name} ===", flush=True)
    print("$ " + " ".join(command), flush=True)
    process = subprocess.run(command, cwd=cwd, env=env)
    if process.returncode:
        raise SystemExit(f"FAILED: {name} (exit {process.returncode})")
    print(f"PASS: {name}", flush=True)


def installed_cli_command(install: Path, name: str, *, windows: bool | None = None) -> list[str]:
    """Locate pip --target console scripts without treating Windows launchers as Python."""
    windows = os.name == "nt" if windows is None else windows
    if windows:
        # pip installation schemes can place target scripts in either directory.
        candidates = [install / directory / f"{name}.exe" for directory in ("Scripts", "bin")]
        for candidate in candidates:
            if candidate.is_file():
                return [str(candidate)]
    else:
        candidates = [install / "bin" / name]
        if candidates[0].is_file():
            return [sys.executable, str(candidates[0])]
    raise SystemExit(f"FAILED: installed wheel is missing {name} CLI; checked: {candidates}")


def package_smoke(temporary: Path) -> None:
    dist = temporary / "dist"
    install = temporary / "wheel-install"
    run_stage(
        "source and wheel build",
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(dist)],
    )
    wheels = sorted(dist.glob("*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"FAILED: expected one wheel in {dist}, found {len(wheels)}")
    wheel_bytes = wheels[0].stat().st_size
    if wheel_bytes > 1024 * 1024:
        raise SystemExit(f"FAILED: package wheel is {wheel_bytes:,} bytes; the lightweight wheel limit is 1 MiB")
    print(f"Wheel size: {wheel_bytes:,} bytes (runtime dependencies are separate)", flush=True)
    with zipfile.ZipFile(wheels[0]) as wheel:
        members = set(wheel.namelist())
    required_members = {
        "OpenMiChroM/test.py",
        "OpenMiChroM/share/MiChroM.ff",
        "OpenMiChroM/_cndb_stream/py.typed",
        "OpenMiChroM/_cndb_stream/embedded_writer.py",
        "OpenMiChroM/_structural_io/converters.py",
        "OpenMiChroM/_cndb_stream/_vendor/hdf5_indexed_reader/LICENSE",
    }
    missing = required_members - members
    if missing:
        raise SystemExit(f"FAILED: wheel is missing package data: {sorted(missing)}")
    if any(member.startswith("tests/") for member in members):
        raise SystemExit("FAILED: wheel unexpectedly contains the repository test package")
    run_stage(
        "isolated wheel install",
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--quiet",
            "--no-deps",
            "--target",
            str(install),
            str(wheels[0]),
        ],
    )
    smoke = (
        "import OpenMiChroM, OpenMiChroM.ChromDynamics, OpenMiChroM.CndbTools; "
        "import OpenMiChroM.Converters, OpenMiChroM.Extrusion_Bonds, "
        "OpenMiChroM.StructuralVariants; "
        "import OpenMiChroM.CustomReporter, OpenMiChroM.Integrators, "
        "OpenMiChroM.Optimization, OpenMiChroM._cndb_stream; "
        "from pathlib import Path; from importlib.metadata import version; "
        "import os; assert Path(OpenMiChroM.__file__).resolve().is_relative_to(Path(os.environ['PYTHONPATH']).resolve()); "
        "from OpenMiChroM.CndbTools import CndbTools; "
        "assert version('OpenMiChroM') == OpenMiChroM.__version__; "
        "assert callable(CndbTools.open) and callable(CndbTools.convert); "
        "assert callable(OpenMiChroM.apply_structural_variant); "
        "assert callable(OpenMiChroM.LoopExtrusionManager); "
        "print(OpenMiChroM.__version__)"
    )
    smoke_env = {**os.environ, "PYTHONPATH": str(install)}
    run_stage("installed-wheel public imports", [sys.executable, "-c", smoke], cwd=temporary, env=smoke_env)
    converter_cli = installed_cli_command(install, "openmichrom-convert")
    example = REPO_ROOT / "tests/fixtures/test_0_step20000.ndb"
    run_stage(
        "installed-wheel converter CLI",
        [*converter_cli, str(example), "classic.cndb"],
        cwd=temporary,
        env=smoke_env,
    )
    round_trip = """
import sys
import h5py
import numpy as np
from OpenMiChroM import CndbTools, ndb_to_cndb
ndb_to_cndb(sys.argv[1], "indexed.cndb", indexed=True)
with h5py.File("indexed.cndb") as h5:
    assert "_index" in h5 and "_index_offset" in h5.attrs
with CndbTools.open("classic.cndb") as classic, CndbTools.open("indexed.cndb") as indexed:
    first = classic.xyz(frames=[1], beadSelection=range(2))
    np.testing.assert_allclose(first[0, 0], [77.999, -1.480, 6.516], atol=1e-4)
    np.testing.assert_array_equal(first, indexed.xyz(frames=[1], beadSelection=range(2)))
"""
    run_stage(
        "installed-wheel classic and indexed CNDB round trip",
        [sys.executable, "-c", round_trip, str(example)], cwd=temporary, env=smoke_env,
    )
    science_smoke = """
import h5py
import numpy as np
from OpenMiChroM import CndbTools, FullTraining
from OpenMiChroM.ChromDynamics import MiChroM
from OpenMiChroM.Integrators import ActiveBrownianIntegrator
from OpenMiChroM.Optimization import CustomMiChroMTraining
from pathlib import Path

np.save("target.npy", np.ones((4, 4)))
trainer = FullTraining("target.npy")
trainer.probCalc(np.arange(12, dtype=float).reshape(4, 3))
assert trainer.NFrames == 1
Path("sequence.txt").write_text("1 A1\\n2 A1\\n3 A1\\n")
Path("types.csv").write_text("A1\\n-0.2\\n")
types = CustomMiChroMTraining("sequence.txt", "types.csv")
for spacing in (0.7, 1.2):
    types.prob_calculation_types([[0, 0, 0], [spacing, 0, 0], [2 * spacing, 0, 0]])
np.save("fixed-point.npy", types.get_HiC_sim())
update = types.get_lambdas_types("fixed-point.npy", write_error=False, require_full_rank=True)
np.testing.assert_allclose(update, [[-0.2]], atol=1e-12)
sim = MiChroM(verbose=False)
sim.setup(platform="CPU", integrator=ActiveBrownianIntegrator())
sim.loadStructure([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
sim.addCorrelatedNoise([1, 1, 1])
assert sim.forceDict["ActiveForce"].getNumParticles() == 3
expected = np.arange(6, dtype=">f4").reshape(2, 3)
with h5py.File("endian.cndb", "w") as handle:
    replica = handle.create_group("replica")
    replica.create_dataset("types", data=[0, 1])
    replica.create_group("spatial_position").create_dataset("t_1", data=expected)
with CndbTools.open("endian.cndb") as reader:
    np.testing.assert_array_equal(reader.xyz(frames=[1])[0], expected)
"""
    run_stage(
        "installed-wheel training, active force and byte-order checks",
        [sys.executable, "-c", science_smoke], cwd=temporary, env=smoke_env,
    )
    selftest_cli = installed_cli_command(install, "openmichrom-test")
    run_stage(
        "installed-wheel integrated checks (all groups)",
        [sys.executable, "-m", "OpenMiChroM.test"], cwd=temporary, env=smoke_env,
    )
    run_stage(
        "installed-wheel test selection CLI",
        [*selftest_cli, "--only", "cndb", "--only", "converters"],
        cwd=temporary, env=smoke_env,
    )


def _check_opencl_gpu(platform_index: int, device_index: int, expected_name: str) -> None:
    """OpenCL also runs on CPUs. Verify the actual context's device via its ICD."""
    import ctypes as ct
    from ctypes.util import find_library

    path = find_library("OpenCL")
    if not path:
        raise RuntimeError("Cannot verify OpenCL GPU device type: OpenCL runtime not found")
    lib = (ct.WinDLL if os.name == "nt" else ct.CDLL)(path)
    ptr, uint, ulong, size = ct.c_void_p, ct.c_uint, ct.c_uint64, ct.c_size_t
    lib.clGetPlatformIDs.argtypes = [uint, ct.POINTER(ptr), ct.POINTER(uint)]
    lib.clGetDeviceIDs.argtypes = [ptr, ulong, uint, ct.POINTER(ptr), ct.POINTER(uint)]
    lib.clGetDeviceInfo.argtypes = [ptr, uint, size, ptr, ct.POINTER(size)]

    def check(code):
        if code:
            raise RuntimeError(f"Unable to query OpenCL device type (OpenCL error {code})")

    def handles(query, *args):
        count = uint()
        check(query(*args, 0, None, ct.byref(count)))
        items = (ptr * count.value)()
        check(query(*args, count, items, None))
        return items

    platform = handles(lib.clGetPlatformIDs)[platform_index]
    device = handles(lib.clGetDeviceIDs, platform, 0xffffffff)[device_index]  # CL_DEVICE_TYPE_ALL
    length = size()
    check(lib.clGetDeviceInfo(device, 0x102B, 0, None, ct.byref(length)))  # CL_DEVICE_NAME
    name = ct.create_string_buffer(length.value)
    check(lib.clGetDeviceInfo(device, 0x102B, length, name, None))
    device_type = ulong()
    check(lib.clGetDeviceInfo(device, 0x1000, ct.sizeof(device_type), ct.byref(device_type), None))
    if name.value.decode().strip() != expected_name.strip() or not device_type.value & 4:  # CL_DEVICE_TYPE_GPU
        raise RuntimeError(f"Selected OpenCL device is not a verified GPU: {expected_name}")


def _check_dynamics(context, integrator) -> None:
    import numpy as np
    from openmm import unit

    def read():
        state = context.getState(positions=True, energy=True, forces=True)
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        forces = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not (np.isfinite(xyz).all() and np.isfinite(forces).all()
                and np.isfinite([energy, kinetic]).all() and np.any(forces != 0)):
            raise RuntimeError("GPU smoke test produced nonfinite values or zero forces")
        return xyz

    start_xyz = read()
    start_step = context.getStepCount()
    integrator.step(10)
    if context.getStepCount() != start_step + 10 or np.array_equal(start_xyz, read()):
        raise RuntimeError("GPU smoke test did not advance particle coordinates and step count")


def gpu_smoke(platform_name: str = "CUDA") -> None:
    import openmm as mm

    if platform_name not in ("CUDA", "OpenCL"):
        raise ValueError(f"Unsupported GPU backend: {platform_name}")
    requested = mm.Platform.getPlatformByName(platform_name)
    system = mm.System()
    system.addParticle(1)
    system.addParticle(1)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 1.0, 100.0)
    system.addForce(bond)
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, requested, {"Precision": "single"})
    actual = context.getPlatform()
    if actual.getName() != platform_name:
        raise RuntimeError(f"Expected {platform_name}; got {actual.getName()}")
    name = actual.getPropertyValue(context, "DeviceName")
    if platform_name == "OpenCL":
        platform_index = int(actual.getPropertyValue(context, "OpenCLPlatformIndex"))
        indices = actual.getPropertyValue(context, "DeviceIndex").split(",")
        names = name.split(",") if len(indices) > 1 else [name]
        if len(names) != len(indices):
            raise RuntimeError(f"Cannot verify OpenCL device list: {name}")
        for index, device_name in zip(indices, names):
            _check_opencl_gpu(platform_index, int(index), device_name)
    context.setPositions([[0, 0, 0], [1.25, 0, 0]])
    context.setVelocities([[0, 0, 0], [0, 0, 0]])
    _check_dynamics(context, integrator)
    print(f"PASS: {platform_name} GPU dynamics on {name} (10 steps)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fast", "complete"), nargs="?", default="fast")
    parser.add_argument(
        "--network",
        action="store_true",
        help="Include the optional live ENCODE streaming test.",
    )
    parser.add_argument("--public-sources", action="store_true",
                        help="Also test the public NDB, ENCODE and NCBI file servers (implies --network).")
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", dest="gpu_platform", action="store_const", const="CUDA",
                     help="Require a CUDA GPU (alias for --gpu-platform CUDA).")
    gpu.add_argument("--gpu-platform", choices=("CUDA", "OpenCL"),
                     help="Require a short dynamics test on the specified GPU backend.")
    parser.add_argument(
        "--full-science",
        action="store_true",
        help="Use production tutorial step counts (requires --network and can take many hours).",
    )
    parser.add_argument("--notebook-timeout", type=int, default=1800)
    args = parser.parse_args()
    if args.public_sources:
        args.network = True
    if args.full_science and args.mode != "complete":
        parser.error("--full-science is available only in complete mode")
    if args.full_science and not args.network:
        parser.error("--full-science requires --network for external-data tutorial cells")

    # Modest CPU defaults for laptop validation; explicit user settings win.
    for name in ("OPENMM_CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "1")
    # Source archives have no index or object database; do not inspect a parent repository.
    if (REPO_ROOT / ".git").exists():
        run_stage("committed repository size", [sys.executable, "scripts/check_repo_size.py"])
    run_stage("notebook static audit", [sys.executable, "scripts/audit_notebooks.py"])
    run_stage(
        "canonical/docs notebook synchronization",
        [sys.executable, "scripts/sync_tutorials.py", "--check", "--clear-outputs"],
    )

    test_command = [sys.executable, "-m", "pytest", "-q"]
    test_env = dict(os.environ)
    if args.public_sources:
        test_env["OPENMICHROM_RUN_STRUCTURAL_IO_INTEGRATION"] = "1"
    else:
        test_env.pop("OPENMICHROM_RUN_STRUCTURAL_IO_INTEGRATION", None)
    if args.network:
        test_env["OPENMICHROM_RUN_ENCODE_STREAM_TESTS"] = "1"
    else:
        test_env.pop("OPENMICHROM_RUN_ENCODE_STREAM_TESTS", None)
    run_stage(f"{args.mode} pytest suite", test_command, env=test_env)

    notebook_command = [
        sys.executable,
        "scripts/execute_notebooks.py",
        "--mode",
        args.mode,
        "--timeout",
        str(args.notebook_timeout),
    ]
    if args.network:
        notebook_command.append("--allow-network")
    if args.full_science:
        notebook_command.append("--full-science")
    run_stage(f"{args.mode} notebook execution", notebook_command)

    if args.gpu_platform:
        gpu_smoke(args.gpu_platform)

    if args.mode == "complete":
        with tempfile.TemporaryDirectory(prefix="openmichrom-validation-") as temporary_name:
            temporary = Path(temporary_name)
            run_stage(
                "Sphinx documentation (warnings are errors)",
                [
                    sys.executable,
                    "-m",
                    "sphinx",
                    "-W",
                    "--keep-going",
                    "-b",
                    "html",
                    "docs/source",
                    str(temporary / "html"),
                ],
            )
            package_smoke(temporary)

    print(f"\nVALIDATION PASS: mode={args.mode}, network={args.network}, gpu={args.gpu_platform or False}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
