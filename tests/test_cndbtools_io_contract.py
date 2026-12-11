import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import h5py
import numpy as np
import pytest

from OpenMiChroM.CndbTools import CndbTools
from OpenMiChroM.CustomReporter import SaveStructure
from OpenMiChroM._cndb_stream import (
    CNDBFormatError,
    CNDBIndexError,
    FrameNotFoundError,
    LegacyCNDBVersionWarning,
    RangeRequestUnsupportedError,
    RemoteAccessError,
    UnsupportedCNDBVersionError,
)
from OpenMiChroM._cndb_stream.index import build_index
from OpenMiChroM._cndb_stream.reader import IndexedCNDB
from OpenMiChroM._cndb_stream.remote import read_range
from OpenMiChroM._cndb_stream.version import CNDB_FORMAT_VERSION


def _make_cndb(path, *, version=CNDB_FORMAT_VERSION, frames=True):
    with h5py.File(path, "w") as handle:
        handle.attrs["format"] = "cndb"
        if version is not None:
            handle.attrs["format_version"] = version
        handle.create_dataset("types", data=np.array([b"A1", b"B1", b"A1", b"B1"]))
        if frames:
            handle.create_dataset("1", data=np.arange(12, dtype=np.float32).reshape(4, 3))
            handle.create_dataset(
                "3", data=(100 + np.arange(12, dtype=np.float32)).reshape(4, 3)
            )


class _RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/redirect.cndb":
            self.send_response(302)
            self.send_header("Location", "/trajectory.cndb")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        payload = self.server.payload
        if self.path == "/missing.cndb":
            self.send_error(404)
            return
        if self.path == "/ignore-range.cndb":
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        range_header = self.headers.get("Range")
        if range_header is None or not range_header.startswith("bytes="):
            self.send_error(400)
            return
        start_text, stop_text = range_header[6:].split("-", 1)
        start, stop = int(start_text), int(stop_text)
        selected = payload[start : stop + 1]
        declared_stop = stop
        if self.path == "/eof-clipped.cndb":
            declared_stop = min(stop, len(payload) - 1)
        if self.path == "/truncated.cndb":
            selected = selected[:-1]

        self.server.requests.append((self.path, start, stop, len(selected)))
        self.send_response(206)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{declared_stop}/{len(payload)}")
        self.send_header("Content-Length", str(len(selected)))
        self.end_headers()
        self.wfile.write(selected)


@contextmanager
def _range_server(payload):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    server.daemon_threads = True
    server.payload = payload
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_load_distinguishes_pathlike_unusual_local_name_and_http_url(tmp_path, monkeypatch):
    unusual = tmp_path / "archive:trajectory.cndb"
    _make_cndb(unusual)

    with CndbTools().load(unusual) as tools:
        assert tools.is_remote is False
        assert tools.xyz(frames=1).shape == (1, 4, 3)

    monkeypatch.chdir(tmp_path)
    relative = "https:local-trajectory.cndb"
    _make_cndb(relative)
    with CndbTools().load(relative) as tools:
        assert tools.is_remote is False

    with pytest.raises(ValueError, match="scheme"):
        CndbTools.from_remote("ftp://example.org/trajectory.cndb")
    with pytest.raises(ValueError, match="host"):
        CndbTools.from_remote("https://")


def test_missing_corrupt_and_structurally_invalid_local_inputs(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        CndbTools().load(tmp_path / "missing.cndb")

    corrupt = tmp_path / "corrupt.cndb"
    corrupt.write_bytes(b"not hdf5")
    with pytest.raises(CNDBFormatError, match="Could not open"):
        CndbTools().load(corrupt)

    no_types = tmp_path / "no-types.cndb"
    with h5py.File(no_types, "w") as handle:
        handle.attrs["format"] = "cndb"
        handle.attrs["format_version"] = CNDB_FORMAT_VERSION
        handle["1"] = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(CNDBFormatError, match="types"):
        CndbTools().load(no_types)


@pytest.mark.parametrize("version", [None, "0.9"])
def test_legacy_local_versions_are_supported_with_warning(tmp_path, version):
    path = tmp_path / "legacy.cndb"
    _make_cndb(path, version=version)

    with pytest.warns(LegacyCNDBVersionWarning):
        tools = CndbTools().load(path)
    assert tools.format_status.startswith("legacy")
    tools.close()


@pytest.mark.parametrize(
    ("version", "error"),
    [("next", CNDBFormatError), ("3.0.0", UnsupportedCNDBVersionError)],
)
def test_malformed_and_future_local_versions_fail(tmp_path, version, error):
    path = tmp_path / "unsupported.cndb"
    _make_cndb(path, version=version)

    tools = CndbTools()
    with pytest.raises(error):
        tools.load(path)
    assert tools.closed and tools.cndb is None


def test_root_version_without_name_takes_precedence_over_header(tmp_path):
    path = tmp_path / "conflicting.cndb"
    _make_cndb(path, version="3.0.0")
    with h5py.File(path, "r+") as handle:
        del handle.attrs["format"]
        handle.create_group("Header").attrs["format_version"] = CNDB_FORMAT_VERSION
    with pytest.raises(UnsupportedCNDBVersionError):
        CndbTools().load(path)


def test_msd_matches_direct_displacements_for_offset_float32_trajectory():
    xyz = np.full((1024, 2, 3), 20, dtype=np.float32)
    xyz[1::2, 0, 0] += 0.125
    xyz[:, 1] += np.random.default_rng(12).normal(size=(1024, 3))
    original = xyz.copy()
    msd = CndbTools().compute_MSD(xyz)
    np.testing.assert_array_equal(xyz, original)
    np.testing.assert_allclose(msd[0], np.arange(1024) % 2 * 0.125**2, atol=1e-11)
    np.testing.assert_array_equal(msd[:, 0], 0)
    positions = xyz[:, 1].astype(float)
    for lag in (1, 17, 512, 1023):
        delta = positions[lag:] - positions[:-lag]
        assert msd[1, lag] == pytest.approx((delta**2).sum(axis=1).mean(), abs=1e-10)


@pytest.mark.parametrize("mixed", [False, True])
def test_flat_prefixed_frames_match_stream_and_survive_conversion(tmp_path, mixed):
    path = tmp_path / "prefixed.cndb"
    _make_cndb(path, frames=mixed)
    with h5py.File(path, "a") as handle:
        for frame in (10, 2):
            handle[f"t_{frame}"] = np.full((4, 3), frame, dtype=np.float32)
    expected = ["1", "t_2", "3", "t_10"] if mixed else ["t_2", "t_10"]
    index_path = tmp_path / "index.json"
    build_index(path, index_path)
    with _range_server(path.read_bytes()) as (_, url), CndbTools.open(path) as local, \
            CndbTools.from_remote(f"{url}/trajectory.cndb", index_path=index_path) as remote:
        assert local.frame_ids == remote.frame_ids == expected
        assert local.Nframes == len(expected)
        np.testing.assert_array_equal(local.xyz(), remote.xyz())
        np.testing.assert_array_equal(local.xyz(frames=[10, "t_2"])[:, 0, 0], [10, 2])
        coords = local.xyz()
    ndb = CndbTools.cndb_to_ndb(path, tmp_path / "frames.ndb")
    with CndbTools.open(ndb) as converted:
        assert converted.frame_ids == [name.removeprefix("t_") for name in expected]
        np.testing.assert_array_equal(converted.xyz(), coords)


def test_xyz_masks_and_invalid_indices_local_and_stream(tmp_path):
    path = tmp_path / "masks.cndb"
    _make_cndb(path)
    index_path = tmp_path / "index.json"
    build_index(path, index_path)
    with _range_server(path.read_bytes()) as (_, url), CndbTools.open(path) as local, \
            CndbTools.from_remote(f"{url}/trajectory.cndb", index_path=index_path) as remote:
        for reader in (local, remote):
            coords = reader.xyz()
            masked = reader.xyz(beadSelection=[True, False, True, False], XYZ=[True, False, True])
            np.testing.assert_array_equal(masked, coords[:, ::2, ::2])
            assert reader.xyz(beadSelection=np.zeros(4, dtype=bool)).shape == (2, 0, 3)
            assert reader.xyz(beadSelection=[]).shape == (2, 0, 3)
            np.testing.assert_array_equal(reader.xyz(beadSelection=[-1, 0, -1]), coords[:, [-1, 0, -1]])
            for invalid in ([2.95], [True, False], [[1]], [2**64 - 1]):
                with pytest.raises(IndexError):
                    reader.xyz(beadSelection=invalid)
                with pytest.raises(IndexError):
                    reader.xyz(XYZ=invalid)


def test_orientation_lags_pairs_and_legacy_weighting():
    reader = CndbTools()
    xyz = np.random.default_rng(7).normal(size=(15, 3))
    region = xyz[3:12]
    u = region[2:] - region[:-2]
    u /= np.linalg.norm(u, axis=1)[:, None]
    for mode in ("pairs", "legacy"):
        lags, result = reader.compute_Orientation_OP(xyz, 3, 12, 2, normalization=mode)
        vectors = u if mode == "pairs" else u[1:]
        expected = []
        for lag in range(len(vectors)):
            dots = [a @ b for a, b in zip(vectors, vectors[lag:])]
            expected.append(sum(dots) / (len(dots) if mode == "pairs" else len(region)-lag))
        np.testing.assert_array_equal(lags, np.arange(len(vectors)) + int(mode == "legacy"))
        np.testing.assert_allclose(result, expected)
    np.testing.assert_allclose(reader.compute_Orientation_OP(xyz, normalization="pairs")[1][0], 1)


def test_orientation_fft_short_record_and_original_filter():
    from scipy.signal import butter, lfilter

    n = 735
    wave = np.cos(2 * np.pi * 23 * np.arange(n) / n)
    reader = CndbTools()
    f, amplitude = reader.compute_FFT_from_Oij(wave, None, None)
    assert f[np.argmax(amplitude)] == pytest.approx(23 / n)
    assert amplitude.max() == pytest.approx(0.5)
    assert np.isfinite(reader.compute_FFT_from_Oij(wave)[1]).all()
    b, a = butter(2, np.array([1, 100]) / (n // 2), btype="bandpass")
    expected = np.abs(np.fft.fft(lfilter(b, a, wave))[:n // 2]) / n
    np.testing.assert_allclose(reader.compute_FFT_from_Oij(wave, 1, 100, 2)[1], expected, atol=1e-12)


def test_empty_dataset_missing_frame_and_invalid_ranges(tmp_path):
    empty = tmp_path / "empty.cndb"
    _make_cndb(empty, frames=False)
    with CndbTools().load(empty) as tools:
        assert tools.Nframes == 0
        assert tools.xyz().shape == (0, 4, 3)

    path = tmp_path / "frames.cndb"
    _make_cndb(path)
    with CndbTools().load(path) as tools:
        np.testing.assert_array_equal(tools.xyz(frames=None)[1, 0], [100, 101, 102])
        with pytest.raises(FrameNotFoundError):
            tools.xyz(frames=[2])
        with pytest.raises(IndexError):
            tools.xyz(frames=[1], beadSelection=[4])
        with pytest.raises(IndexError):
            tools.xyz(frames=[1], XYZ=[3])


def test_deterministic_http_stream_reads_only_requested_coordinate_range(tmp_path):
    path = tmp_path / "trajectory.cndb"
    index_path = tmp_path / "trajectory.index.json"
    _make_cndb(path)
    build_index(path, index_path)
    payload = path.read_bytes()

    with _range_server(payload) as (server, base_url):
        with CndbTools().load(
            f"{base_url}/trajectory.cndb",
            index_path=index_path,
        ) as tools:
            coords = tools.xyz(frames=[1], beadSelection=range(1, 3))
            np.testing.assert_array_equal(
                coords,
                np.arange(12, dtype=np.float32).reshape(4, 3)[None, 1:3],
            )
            assert tools.is_remote is True
            assert tools.stream_data_bytes_read == 24
            assert tools.stream_data_bytes_read < len(payload)
        assert tools._stream_backend.traj.closed is True
        assert len(server.requests) == 1
        assert server.requests[0][3] == 24


def test_redirect_ignored_range_truncation_and_unavailable_remote_are_explicit(tmp_path):
    path = tmp_path / "trajectory.cndb"
    _make_cndb(path)
    payload = path.read_bytes()

    with _range_server(payload) as (_, base_url):
        assert read_range(f"{base_url}/redirect.cndb", 0, 8) == payload[:8]
        assert (
            read_range(
                f"{base_url}/eof-clipped.cndb", len(payload) - 4, len(payload) + 8
            )
            == payload[-4:]
        )
        with pytest.raises(RangeRequestUnsupportedError, match="200 OK"):
            read_range(f"{base_url}/ignore-range.cndb", 0, 8)
        with pytest.raises(RemoteAccessError, match="expected exactly"):
            read_range(f"{base_url}/truncated.cndb", 0, 8)
        with pytest.raises(RemoteAccessError, match="HTTP 404"):
            read_range(f"{base_url}/missing.cndb", 0, 8)


def test_remote_index_and_cndb_versions_are_validated_before_reads(tmp_path):
    path = tmp_path / "trajectory.cndb"
    _make_cndb(path)
    index = build_index(path)

    future_index = tmp_path / "future-index.json"
    future_payload = dict(index, version="9.0")
    future_index.write_text(json.dumps(future_payload), encoding="utf-8")
    with pytest.raises(CNDBIndexError, match="index version"):
        IndexedCNDB(h5_path=path, index_path=future_index)

    future_format = tmp_path / "future-format.json"
    format_payload = dict(index, cndb_format_version="3.0.0")
    future_format.write_text(json.dumps(format_payload), encoding="utf-8")
    with pytest.raises(UnsupportedCNDBVersionError):
        IndexedCNDB(h5_path=path, index_path=future_format)


def test_classic_cndb_reporter_writes_authoritative_format_metadata(tmp_path):
    reporter = SaveStructure(
        filePrefix="metadata",
        indexed=False,
        metadata=False,
        reportInterval=10,
        mode="cndb",
        folder=tmp_path,
        chains=[(0, 1, False)],
        typeListLetter=["A1", "B1"],
    )
    reporter.close()

    with h5py.File(tmp_path / "metadata_0.cndb", "r") as handle:
        assert handle.attrs["format"] == "cndb"
        assert handle.attrs["format_version"] == CNDB_FORMAT_VERSION
