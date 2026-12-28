"""Small, installed-package checks: ``python -m OpenMiChroM.test --help``.

These generated-fixture checks are not a replacement for the development test
suite, tutorial execution, or statistical validation of scientific results.
No repository checkout, pytest, notebook kernel or external download is needed.
"""

import argparse
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
import traceback


_PLATFORMS = ("CPU", "Reference", "CUDA", "OpenCL")
_THREAD_VARIABLES = ("OPENMM_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                     "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def _platform(name, threads):
    import openmm

    # Query the requested platform directly: absence must fail, not fall back.
    selected = openmm.Platform.getPlatformByName(name)
    properties = {"Threads": str(threads)} if name == "CPU" else {}
    return selected, properties


def _new_simulation(root, platform, threads, *, active=False):
    from .ChromDynamics import MiChroM
    from .Integrators import ActiveBrownianIntegrator

    selected, properties = _platform(platform, threads)
    sim = MiChroM(name="installed_check", temperature=1.0, timeStep=0.001, verbose=False)
    integrator = ActiveBrownianIntegrator(temperature=0.2) if active else "langevin"
    # MiChroM.setup's convenience selector does not list Reference. Configure
    # its ordinary state, then bind the explicitly requested platform before
    # any Context is created; nothing is simulated on a fallback platform.
    sim.setup(platform="CPU" if platform == "Reference" else platform, integrator=integrator)
    sim.platform, sim.properties = selected, properties
    sim.integrator.setRandomNumberSeed(2026)
    sim.saveFolder(str(root))
    return sim


def _simulation(root, platform, threads):
    import numpy as np
    from .CndbTools import CndbTools

    sim = _new_simulation(root / "passive", platform, threads)
    positions = np.array([[i * 1.1, 0.15 * (i % 2), 0] for i in range(6)])
    sim.loadStructure(positions)
    sim.type_list_letter = ["A1"] * 6
    sim.diff_types = {"A1"}
    sim.addHarmonicBonds()
    sim.addAngles()
    sim.addRepulsiveSoftCore()
    sim.createSimulation()
    _require(sim.context.getPlatform().getName() == platform, "Unexpected OpenMM platform")
    print("Actual OpenMM platform:", sim.context.getPlatform().getName())
    sim.createReporters(statistics=False, traj=True, outputName="check", interval=1, trajFormat="cndb-hdf5")
    sim.createReporters(statistics=False, traj=True, outputName="native", interval=1)
    try:
        sim.run(3, report=False)
        state = sim.context.getState(getPositions=True, getEnergy=True)
        _require(np.isfinite(state.getPositions(asNumpy=True)._value).all(), "Nonfinite positions")
        _require(np.isfinite(state.getPotentialEnergy()._value), "Nonfinite potential energy")
    finally:
        sim.closeTrajectory()
    with CndbTools().load(root / "passive/check_0.cndb") as trajectory:
        _require(trajectory.format_version == "2.0" and trajectory.indexed, "Expected indexed HDF5")
        _require(trajectory.xyz().shape == (3, 6, 3), "Reporter lost frames or beads")
        with CndbTools.open(root / "passive/native_0.cndb") as native:
            _require(native.format_version == "5.1" and native.types == trajectory.types,
                     "Native reporter lost its format or bead types")
            np.testing.assert_array_equal(native.xyz(), trajectory.xyz())

    active = _new_simulation(root / "active", platform, threads, active=True)
    active.loadStructure([[0, 0, 0], [1.3, 0, 0], [2.7, 0, 0]])
    active.addHarmonicBonds()
    active.addCorrelatedNoise([1, 0, 2])
    active.createSimulation()
    active.addAdditionalForce(active.addFlatBottomHarmonic, kR=1, nRad=0.1)
    amplitudes = active.context.getState(getForces=True, groups={0}).getForces(asNumpy=True)._value
    np.testing.assert_allclose(amplitudes, [[1, 1, 1], [0, 0, 0], [2, 2, 2]])
    active.run(3, report=False)
    state = active.context.getState(getVelocities=True, getPositions=True)
    np.testing.assert_array_equal(state.getVelocities(asNumpy=True)._value[1], 0)
    _require(np.isfinite(state.getPositions(asNumpy=True)._value).all(), "Nonfinite active positions")


def _training(root, platform, threads):
    import numpy as np
    from .Optimization import CustomMiChroMTraining, FullTraining

    sequence, types, ic = root / "sequence.txt", root / "types.csv", root / "ic.txt"
    sequence.write_text("1 A1\n2 A1\n3 A1\n4 A1\n", encoding="utf-8")
    types.write_text("A1\n-0.2\n", encoding="utf-8")
    np.savetxt(ic, [-0.2, -0.1])
    for mode in ("types", "IC"):
        trainer = CustomMiChroMTraining(sequence, types, IClist=ic, dinit=1, dend=2)
        for spacing in (0.8, 1.2):
            positions = np.column_stack((np.arange(4) * spacing, np.zeros((4, 2))))
            getattr(trainer, "prob_calculation_" + mode)(positions)
        target = root / (mode + ".npy")
        np.save(target, trainer.get_HiC_sim())
        updated = getattr(trainer, "get_lambdas_" + mode)(target, write_error=False)
        np.testing.assert_allclose(updated, [[-0.2]] if mode == "types" else [-0.2, -0.1], atol=1e-10)
        if mode == "IC":
            try:
                trainer.get_lambdas_IC(target, write_error=False, require_full_rank=True)
            except ValueError as exc:
                _require("covariance rank" in str(exc), "Unexpected covariance error")
            else:
                raise AssertionError("Two samples cannot resolve two covariance dimensions")

    # A controlled full-rank moment calculation checks an actual nonzero
    # parameter update, separately from the self-target fixed points above.
    trainer = CustomMiChroMTraining(sequence, types, IClist=ic, dinit=1, dend=2)
    samples = np.array([[0.2, 0.4], [0.4, 0.4], [0.3, 0.3], [0.3, 0.5]])
    mean = samples.mean(axis=0)
    trainer.Nframes = len(samples)
    trainer.PiPj_IC = samples.T @ samples
    target = np.zeros((4, 4))
    for offset, value in enumerate(mean, 1):
        row, column = np.arange(4 - offset), np.arange(offset, 4)
        trainer.Pold[row, column] = trainer.Pold[column, row] = len(samples) * value
        target[row, column] = target[column, row] = value + 0.01
    path = root / "controlled.npy"
    np.save(path, target)
    result = trainer.get_lambdas_IC(path, damp=0.1, write_error=False, require_full_rank=True)
    expected = np.array([-0.2, -0.1]) - 0.1 * np.linalg.solve(np.cov(samples, rowvar=False, bias=True), [0.01, 0.01])
    np.testing.assert_allclose(result, expected, atol=1e-12)

    full = FullTraining(path, reduce=False)
    full.probCalc(np.column_stack((np.arange(4), np.zeros((4, 2)))))
    full.probCalc(np.column_stack((np.arange(4) * 1.2, np.zeros((4, 2)))))
    _require(np.isfinite(full.getLambdas().toarray()).all(), "Nonfinite full-training update")


def _tiny_cndb(root):
    import h5py
    import numpy as np
    from ._cndb_stream.embedded_writer import initialize_cndb_header

    coordinates = np.array([[[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 3]],
                            [[0.5, 0, 0], [1.5, 0, 0], [1.5, 2, 0], [0.5, 2, 3]]], dtype=float)
    path = root / "trajectory.cndb"
    with h5py.File(path, "w") as handle:
        initialize_cndb_header(handle, n_beads=4, indexed=False, coordinate_dtype=">f8")
        handle["types"] = np.array([b"A1", b"A2", b"B1", b"B4"])
        handle["loops"] = np.array([[0, 3]], dtype=int)
        for frame, positions in zip((0, 7), coordinates):
            handle.create_dataset(str(frame), data=positions, dtype=">f8")
    return path, coordinates


def _cndb(root, platform, threads):
    import numpy as np
    from .CndbTools import CndbTools

    path, coordinates = _tiny_cndb(root)
    with CndbTools().load(path) as trajectory:
        _require(trajectory.frame_ids == ["0", "7"], "Frame IDs/order changed")
        np.testing.assert_array_equal(trajectory.xyz(), coordinates)
        np.testing.assert_array_equal(trajectory.xyz(beadSelection=[3, 0, 3]), coordinates[:, [3, 0, 3]])
        expected_rg = np.sqrt(np.mean(np.sum((coordinates - coordinates.mean(axis=1, keepdims=True)) ** 2, axis=2), axis=1))
        np.testing.assert_allclose(trajectory.compute_RG(coordinates), expected_rg)
        distance = np.linalg.norm(coordinates[:, :, None] - coordinates[:, None, :], axis=-1)
        expected = ((1 + np.tanh(3.22 * (1.78 - distance))) / 2).mean(axis=0)
        np.testing.assert_allclose(trajectory.traj2HiC(coordinates), expected)
    for version in ("4.1", "5.0", "5.1"):
        copy = CndbTools.repack(path, root / f"archive-{version}.cndb", version=version)
        with CndbTools.open(copy) as archive:
            _require(archive.format_version == version, "Wrong archive version")
            _require(archive.frame_ids == ["0", "7"], "Archive changed frame IDs")
            np.testing.assert_array_equal(archive.xyz(), coordinates)
    together = CndbTools.combine({(1, 1, "A"): path, (1, 1, "B"): root / "archive-5.0.cndb"},
                                 root / "combined.cndb")
    name = "replica1_chr1_copyB"
    _require(CndbTools.catalog(together)[1]["trajectory"] == name, "Wrong chromosome copy")
    single = CndbTools.extract(together, root / "single.cndb", trajectory=name)
    np.testing.assert_array_equal(CndbTools.read_frame(single, 7), coordinates[1])


def _converters(root, platform, threads):
    import numpy as np
    from .CndbTools import CndbTools
    from .Converters import cndb_to_ndb, ndb_to_cndb, ndb_to_pdb, pdb_to_ndb, ndb_to_spw, spw_to_ndb

    source, coordinates = _tiny_cndb(root)
    ndb = cndb_to_ndb(source, root / "source.ndb", resolution=50_000)
    types = ["A1", "A2", "B1", "B4"]
    routes = [(ndb, types)]
    pdb = ndb_to_pdb(ndb, root / "structure.pdb")
    routes.append((pdb_to_ndb(pdb, root / "pdb_roundtrip.ndb"), types))
    spw = ndb_to_spw(ndb, root / "spacewalk.spw")
    # SpaceWalk has no chromatin-type field: its documented import value is NA.
    routes.append((spw_to_ndb(spw, root / "spw_roundtrip.ndb"), ["NA"] * 4))
    for index, (converted, expected_types) in enumerate(routes):
        final = ndb_to_cndb(converted, root / ("roundtrip_" + str(index) + ".cndb"))
        with CndbTools().load(final) as trajectory:
            np.testing.assert_allclose(trajectory.xyz(), coordinates, atol=1e-3)
            _require(trajectory.ChromSeq == expected_types, "Unexpected converted chromatin types")
            _require(trajectory.frame_ids == ["0", "7"], "Converter changed frame IDs")


@contextmanager
def _range_server(path):
    """Serve one generated file on loopback only, with bounded range requests."""
    payload = path.read_bytes()
    _require(len(payload) < 1024 * 1024, "Unexpectedly large streaming fixture")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(3)

        def do_GET(self):
            if self.path != "/trajectory.cndb":
                self.send_error(404)
                return
            if len(requests) >= 64:
                self.send_error(503, "Self-test request limit reached")
                return
            match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if match is None:
                self.send_error(416, "A bounded byte range is required")
                return
            start, stop = map(int, match.groups())
            if not 0 <= start <= stop or start >= len(payload):
                self.send_error(416)
                return
            # HTTP ranges may extend beyond EOF; return the available suffix.
            stop = min(stop, len(payload) - 1)
            requests.append((start, stop))
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{stop}/{len(payload)}")
            self.send_header("Content-Length", str(stop - start + 1))
            self.end_headers()
            self.wfile.write(payload[start:stop + 1])

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    # Keep this check local even when the caller has configured an HTTP proxy.
    previous_proxy = {name: os.environ.get(name) for name in ("no_proxy", "NO_PROXY")}
    try:
        for name in previous_proxy:
            os.environ[name] = "127.0.0.1,localhost"
        yield f"http://127.0.0.1:{server.server_port}/trajectory.cndb", requests
    finally:
        for name, value in previous_proxy.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        _require(not thread.is_alive(), "Local range server failed to stop")


def _stream(root, platform, threads):
    import numpy as np
    from .CndbTools import CndbTools
    from ._cndb_stream.index import build_index
    from ._cndb_stream.embedded_writer import write_embedded_index

    path, coordinates = _tiny_cndb(root)
    write_embedded_index(path)
    index = root / "index.json"
    build_index(path, output_index_path=index)
    with _range_server(path) as (url, requests):
        with CndbTools.from_remote(url, index_path=index, timeout=3) as trajectory:
            np.testing.assert_array_equal(trajectory.xyz(beadSelection=[3, 0, 3]), coordinates[:, [3, 0, 3]])
            _require(trajectory.frame_ids == ["0", "7"], "Stream changed frame IDs")
        sidecar_requests = len(requests)
        # CNDB 2.0 also opens without a sidecar: resolve its embedded index
        # remotely, then fetch the same non-monotonic subset with duplicates.
        with CndbTools.from_remote(url, timeout=3, use_index_cache=False) as trajectory:
            np.testing.assert_array_equal(trajectory.xyz(beadSelection=[3, 0, 3]), coordinates[:, [3, 0, 3]])
            _require(trajectory.frame_ids == ["0", "7"], "Embedded index changed frame IDs")
        _require(0 < len(requests) <= 64, "HTTP Range path was not exercised")
        _require(all(stop - start + 1 < path.stat().st_size for start, stop in requests),
                 "Streaming fetched the entire CNDB instead of partial ranges")
        print(f"HTTP ranges: sidecar {sidecar_requests}; embedded {len(requests) - sidecar_requests}")
    for version, count in (("4.1", 3), ("5.0", 2), ("5.1", 2)):
        # Leave enough space after the directory to exercise partial HTTP reads.
        archive = root / f"remote-{version}.cndb"
        sample = np.tile(coordinates, (1, 1024, 1))
        with CndbTools.writer(archive, version=version, types=["A1"] * sample.shape[1],
                              n_frames=2) as out:
            out.write(0, sample[0])
            out.write(7, sample[1])
        with _range_server(archive) as (url, requests):
            xyz = CndbTools.read_frame(url, 7, start=2, stop=102)
            np.testing.assert_array_equal(xyz, sample[1, 2:102])
            _require(len(requests) == count, f"Unexpected CNDB {version} request count")


def _variants(root, platform, threads):
    import numpy as np
    from .StructuralVariants import apply_structural_variant, write_locus_matrix, read_locus_matrix

    raw = np.arange(25, dtype=float).reshape(5, 5)
    matrix = raw + raw.T
    original = matrix.copy()
    maps = {"deletion": [0, 3, 4], "inversion": [0, 2, 1, 3, 4], "duplication": [0, 1, 2, 1, 2, 3, 4]}
    for kind, expected in maps.items():
        result = apply_structural_variant(matrix, kind, 1, 3)
        np.testing.assert_array_equal(result.index_map, expected)
        np.testing.assert_array_equal(result.matrix, matrix[np.ix_(expected, expected)])
    np.testing.assert_array_equal(matrix, original)
    forward, reverse = np.arange(5), np.arange(5) + 10
    inverted = apply_structural_variant(matrix, "inversion", 1, 3, forward_motifs=forward, reverse_motifs=reverse)
    np.testing.assert_array_equal(inverted.forward_motifs[1:3], reverse[1:3][::-1])
    path = root / "matrix.csv"
    write_locus_matrix(path, matrix)
    reloaded, labels = read_locus_matrix(path)
    np.testing.assert_array_equal(reloaded, matrix)
    _require(len(labels) == len(matrix), "Locus labels were lost")


def _loops(root, platform, threads):
    import numpy as np
    import openmm
    from .Extrusion_Bonds import LoopBondUpdater, LoopExtrusionManager

    def generate():
        return LoopExtrusionManager(np.zeros(20), np.zeros(20), num_steps=4, extruder_count=1, seed=2026).simulate()
    trajectory = generate()
    np.testing.assert_array_equal(trajectory, generate())
    _require(trajectory.shape == (5, 1, 2), "Unexpected loop trajectory dimensions")
    _require(np.all(trajectory[..., 0] < trajectory[..., 1]), "Invalid loop anchor order")
    updater = LoopBondUpdater([[[0, 2]], [[0, 3]]], k_loop=2, r0_loop=1)
    system = openmm.System()
    for _ in range(4):
        system.addParticle(1)
    system.addForce(updater.create_force(openmm))
    integrator = openmm.VerletIntegrator(0.001)
    selected, properties = _platform(platform, threads)
    context = openmm.Context(system, integrator, selected, properties)
    _require(context.getPlatform().getName() == platform, "Unexpected loop OpenMM platform")
    print("Actual OpenMM platform:", context.getPlatform().getName())
    context.setPositions([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    first = context.getState(getEnergy=True).getPotentialEnergy()._value
    updater.set_step(1, context)
    second = context.getState(getEnergy=True).getPotentialEnergy()._value
    np.testing.assert_allclose([first, second], [1, 4], atol=1e-6)
    _require(updater.active_pairs(1) == ((0, 3),), "Loop force was not updated")
    del context, integrator


_CHECKS = {"simulation": _simulation, "training": _training, "cndb": _cndb,
           "converters": _converters, "stream": _stream, "variants": _variants, "loops": _loops}


def _selection(tests):
    if tests is None:
        return list(_CHECKS)
    requested = [tests] if isinstance(tests, str) else list(tests)
    if not requested:
        raise ValueError("Select at least one test group; use None for all groups.")
    if any(not isinstance(name, str) or name not in _CHECKS for name in requested):
        raise ValueError("Unknown test group; choices: " + ", ".join(_CHECKS))
    return list(dict.fromkeys(requested))


def run(tests=None, *, platform="CPU", threads=1, verbose=False):
    """Run selected installed-package checks and return True only if all pass.

    ``tests`` is None (all groups), one group name, or an iterable of names.
    Empty/unknown selections and invalid options raise ValueError. Temporary
    files are removed, the working directory is unchanged, and thread-related
    environment settings are restored. The stream check uses loopback HTTP,
    never an external service. This quick check does not prove scientific
    convergence or replace the full source test suite.
    """
    selected = _selection(tests)
    if platform not in _PLATFORMS:
        raise ValueError("Unknown platform; choices: " + ", ".join(_PLATFORMS))
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    print("OpenMiChroM quick checks (not full scientific validation)")
    print(f"Platform: {platform}; CPU threads: {threads}; groups: {', '.join(selected)}")
    previous = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    all_passed = True
    started = time.perf_counter()
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = str(threads)
        try:
            from threadpoolctl import threadpool_limits
            limits = threadpool_limits(limits=threads)
        except ImportError:
            limits = nullcontext()
        with limits, TemporaryDirectory(prefix="openmichrom-check-") as directory:
            for name in selected:
                root = Path(directory) / name
                root.mkdir()
                before = time.perf_counter()
                captured = io.StringIO()
                try:
                    with redirect_stdout(captured), redirect_stderr(captured):
                        _CHECKS[name](root, platform, threads)
                except Exception as exc:
                    all_passed = False
                    print(f"FAIL {name} ({time.perf_counter() - before:.2f}s): {type(exc).__name__}: {exc}")
                    if verbose:
                        print(captured.getvalue(), end="")
                        traceback.print_exc()
                else:
                    print(f"PASS {name} ({time.perf_counter() - before:.2f}s)")
                    if verbose:
                        print(captured.getvalue(), end="")
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    print(f"{'PASS' if all_passed else 'FAIL'}: {len(selected)} groups checked in {time.perf_counter() - started:.2f}s")
    return all_passed


def _positive_integer(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main(argv=None):
    """Command-line entry point; return 0 on success and 1 on check failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list available check groups and exit")
    parser.add_argument("--only", action="append", choices=tuple(_CHECKS), metavar="GROUP",
                        help="run only this group; repeat to select several")
    parser.add_argument("--platform", choices=_PLATFORMS, default="CPU", help="OpenMM platform (default: CPU; no fallback)")
    parser.add_argument("--threads", type=_positive_integer, default=1, help="CPU threads (default: 1)")
    parser.add_argument("--verbose", action="store_true", help="show check details and failure tracebacks")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(_CHECKS))
        return 0
    return 0 if run(args.only, platform=args.platform, threads=args.threads, verbose=args.verbose) else 1


if __name__ == "__main__":
    raise SystemExit(main())
