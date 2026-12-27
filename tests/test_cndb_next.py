"""CNDB layout, transport and scientific round-trip regressions."""
import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError, UnsupportedCNDBVersionError
from OpenMiChroM._cndb_stream.embedded_writer import write_embedded_index
from OpenMiChroM._cndb_stream.http_file import RangeFile, download_url
from OpenMiChroM._structural_io import detect_structural_file
from tests.test_cndbtools_stream import _serve_directory


@pytest.mark.parametrize("fault", ["once", "twice", "revision", "budget"])
def test_range_retry_is_bounded_and_pins_revision(monkeypatch, fault):
    from http.client import RemoteDisconnected
    from io import BytesIO
    from OpenMiChroM._cndb_stream import http_file
    from OpenMiChroM._cndb_stream.exceptions import RemoteAccessError

    sent = []

    class Connection:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

        def request(self, method, path, headers):
            sent.append(headers)

        def getresponse(self):
            if len(sent) == 2 or (len(sent) == 3 and fault == "twice"):
                raise RemoteDisconnected("Connection retired")
            initial = len(sent) == 1
            response = BytesIO(b"CNDB5\r\n\x1a" if initial else b"xyz")
            response.status = 206
            response.getheader = {
                "Content-Range": "bytes 0-7/11" if initial else "bytes 8-10/11",
                "ETag": '"changed"' if not initial and fault == "revision" else '"original"',
            }.get
            return response

    monkeypatch.setattr(http_file, "HTTPConnection", Connection)
    limit = 2 if fault == "budget" else 6
    with RangeFile("http://example.org/sim", page_size=8, request_limit=limit) as handle:
        if fault == "once":
            assert handle.fetch(8, 11) == b"xyz" and handle.bytes_read == 11
        else:
            with pytest.raises(RemoteDisconnected if fault == "twice" else RemoteAccessError):
                handle.fetch(8, 11)
        assert handle.requests == len(sent) == min(limit, 3)
        for headers in sent[1:]:
            assert headers["If-Match"] == '"original"' and headers["Range"] == "bytes=8-10"


def make_sample(path, nested=False, dtype="<f4"):
    xyz = np.arange(81, dtype=dtype).reshape(3, 9, 3)
    xyz[0, 1] = np.nan
    with h5py.File(path, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        group = h5.create_group("replica2_chr5") if nested else h5
        group["types"] = [b"A1", b"B1", b"A2"] * 3
        group["genomic_position"] = np.arange(18, dtype=np.int64).reshape(-1, 2) + 100000001
        group["time"] = [1, 22, 50]
        group["loops"] = [[1, 5]]
        group.attrs["units"] = "nm"
        ds = group.create_group("spatial_position") if nested else group
        for i, key in enumerate((0, 4, 123)):
            ds[("t_" if nested else "") + str(key)] = xyz[i]
    return xyz


@pytest.mark.parametrize("version", ["1.0", "2.1", "3.0", "4.0"])
@pytest.mark.parametrize("nested", [False, True])
def test_local_and_remote_versions(tmp_path, version, nested):
    source = tmp_path / "source.cndb"
    xyz = make_sample(source, nested, ">f8")
    name = "replica2_chr5" if nested else None
    path = source if version == "1.0" else CndbTools.repack(
        source, tmp_path / "new.cndb", version=version)
    with h5py.File(source) as original, h5py.File(path) as actual:
        a, b = original[name or "/"], actual[name or "/"]
        for key in ("time", "types", "loops", "genomic_position"):
            np.testing.assert_array_equal(a[key][:], b[key][:])
        assert b.attrs["units"] == "nm"
    with _serve_directory(tmp_path) as base:
        url = base + "/" + path.name
        for address in (path, url):
            detected = detect_structural_file(address)
            assert detected.format_version == version
            assert detected.frame_count == 3
            assert detected.has_embedded_index == (version == "2.1")
        for reader in (CndbTools.open(path, trajectory=name), CndbTools.open(url, trajectory=name),
                       CndbTools.from_remote(url, trajectory=name), CndbTools().load(url, trajectory=name)):
            with reader:
                if reader.is_remote:
                    stats = reader.stream_stats()
                    assert stats["index_lookup_s"] >= 0
                    assert not stats["index_cache_hit"]
                    assert stats["bytes_read"] == sum(stats[key + "_bytes_read"]
                                                      for key in ("metadata", "data", "index"))
                assert reader.format_version == version and reader.indexed == (version == "2.1")
                assert reader.frame_ids == (["t_0", "t_4", "t_123"] if nested else ["0", "4", "123"])
                assert reader.genomic_positions[0, 0] == 100000001
                actual = reader.xyz(frames=[123, 0, 123], beadSelection=[1, 5, 0, 5])
                np.testing.assert_array_equal(actual, xyz[[2, 0, 2]][:, [1, 5, 0, 5]])
        for source in (url, path):
            region = CndbTools.read_frame(source, 123, trajectory=name, start=2, stop=6)
            np.testing.assert_array_equal(region, xyz[2, 2:6])
        with CndbTools.open(url, trajectory=name, frames=[123]) as reader:
            assert reader.Nframes == 1
            np.testing.assert_array_equal(reader.xyz(frames=[123])[0], xyz[2])


def test_preserve_inputs_and_reject_stale_indices(tmp_path):
    src = tmp_path / "data.cndb"
    make_sample(src)
    before = src.read_bytes()
    with pytest.raises(FileExistsError):
        CndbTools.repack(src, src, version="3.0")
    assert src.read_bytes() == before
    for version, name in (("3.0", "frame_ids"), ("2.1", "_cndb_offsets")):
        path = CndbTools.repack(src, tmp_path / version, version=version)
        with h5py.File(path, "r+") as h:
            h[name][1] = h[name][0]
        with pytest.raises(CNDBFormatError):
            CndbTools.open(path)
    with h5py.File(src, "r+") as h:
        h["4"].attrs["units"] = "nm"
    dest = tmp_path / "bad.cndb"
    with pytest.raises(CNDBFormatError, match="per-frame"):
        CndbTools.repack(src, dest, version="3.0")
    assert not dest.exists()


def test_cloud_share_urls():
    assert download_url("https://www.dropbox.com/scl/fi/k/f?rlkey=key&dl=0") == (
        "https://www.dropbox.com/scl/fi/k/f?rlkey=key&dl=1")
    assert download_url("https://drive.google.com/file/d/abc-1/view?resourcekey=xyz") == (
        "https://drive.google.com/uc?export=download&id=abc-1&resourcekey=xyz")
    assert download_url("https://1drv.ms/u/s!a?e=z") == "https://1drv.ms/u/s!a?e=z&download=1"
    for url in ("https://other.host/example?X-Sig=ab%2Bcd", "https://drive.google.com.other/file/d/abc/view"):
        assert download_url(url) == url
    with pytest.raises(ValueError):
        download_url("https://user:password@other.host/path")


def test_detached_directory_bound_to_etag(tmp_path, monkeypatch):
    from tests.test_cndbtools_stream import _RangeRequestHandler
    path = tmp_path / "archive.cndb"
    expected = make_sample(path, True)
    write_embedded_index(path)
    tag = '"revision-1"'
    end_headers = _RangeRequestHandler.end_headers

    def tagged(handler):
        handler.send_header("ETag", tag)
        end_headers(handler)

    monkeypatch.setattr(_RangeRequestHandler, "end_headers", tagged)
    with _serve_directory(tmp_path) as base:
        url = base + "/archive.cndb"
        target = tmp_path / "frames.cndi"
        name = "replica2_chr5"
        CndbTools.build_remote_index(url, target, trajectory=name)
        opts = dict(trajectory=name, directory_url=base + "/frames.cndi")
        with CndbTools.open(url, **opts) as tool:
            assert tool.indexed and tool.Nframes == 3
            assert tool.stream_index_bytes_read >= target.stat().st_size
            np.testing.assert_array_equal(tool.xyz(frames=123)[0], expected[2])
        tag = '"revision-2"'
        with pytest.raises(CNDBFormatError, match="another file revision"):
            CndbTools.open(url, **opts)


def test_future_major_and_external_files_are_rejected(tmp_path):
    path = tmp_path / "future.cndb"
    make_sample(path)
    with h5py.File(path, "r+") as handle:
        handle.attrs["format_version"] = "5.0"
    with pytest.raises(UnsupportedCNDBVersionError):
        CndbTools.open(path)
    with h5py.File(path, "r+") as handle:
        handle.attrs["format_version"] = "2.1"
        handle["1"] = h5py.ExternalLink("other.h5", "/xyz")
    with _serve_directory(tmp_path) as base:
        with CndbTools.open(base + "/future.cndb") as tool:
            with pytest.raises(CNDBFormatError, match="hard link"):
                tool.xyz(frames=1)


def test_range_identity_and_probe_budget(tmp_path, monkeypatch):
    from OpenMiChroM._cndb_stream.exceptions import RemoteAccessError
    from tests.test_cndbtools_stream import _RangeRequestHandler
    make_sample(tmp_path / "example.cndb")
    agents = []
    send_head = _RangeRequestHandler.send_head

    def check_client(request):
        agents.append(request.headers.get("User-Agent"))
        return send_head(request)

    monkeypatch.setattr(_RangeRequestHandler, "send_head", check_client)
    with _serve_directory(tmp_path) as base:
        with RangeFile(base + "/example.cndb", request_limit=1) as stream:
            with pytest.raises(RemoteAccessError, match="budget"):
                stream.fetch(0, 8)
    assert agents == ["OpenMiChroM/CNDB"]
