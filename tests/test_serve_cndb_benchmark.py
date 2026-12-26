import http.client
import os
import threading
from urllib.parse import urlsplit

import pytest

from OpenMiChroM._cndb_stream.exceptions import RangeRequestUnsupportedError
from OpenMiChroM._cndb_stream.http_file import RangeFile
from scripts.serve_cndb_benchmark import MAX_RANGE, serve

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Unix scratch server")
DATA = b"\x89HDF\r\n\x1a\n" + bytes(range(200))


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.cndb").write_bytes(DATA)
    (tmp_path / "other.cndb").write_bytes(DATA)
    with serve(["test.cndb"]) as (server, url):
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            yield url
        finally:
            server.shutdown()
            thread.join()


def test_range_reader_and_snapshot(endpoint, tmp_path, capsys):
    with RangeFile(endpoint + "test.cndb", page_size=64) as reader:
        assert reader.etag and reader.size == len(DATA)
        sock = reader.connection.sock
        assert reader.fetch(190, 290) == DATA[190:]
        assert reader.connection.sock is sock
        (tmp_path / "test.cndb").write_bytes(DATA + b"changed")
        with pytest.raises(RangeRequestUnsupportedError, match="412"):
            reader.fetch(0, 64)
    assert urlsplit(endpoint).path not in capsys.readouterr().err


def test_requires_authorized_bounded_ranges(endpoint):
    parts = urlsplit(endpoint)
    assert parts.hostname == "127.0.0.1"
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=3)

    def get(path, **headers):
        conn.request("GET", path, headers=headers)
        with conn.getresponse() as response:
            response.read()
            return response.status

    try:
        for path in ("/test.cndb", parts.path + "../test.cndb", parts.path + "other.cndb"):
            assert get(path, Range="bytes=0-9") == 404
        path = parts.path + "test.cndb"
        assert get(path) == 416
        for value in ("0-", "-10", "0-1,3-4", "999-1000", "4-1", f"0-{MAX_RANGE}"):
            assert get(path, Range="bytes=" + value) == 416
        assert get(path, **{"If-Match": '"bad"', "Range": "bytes=0-9"}) == 412
    finally:
        conn.close()


def test_only_regular_basenames(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.cndb").write_bytes(DATA)
    (tmp_path / "link.cndb").symlink_to("test.cndb")
    (tmp_path / "dir.cndb").mkdir()
    for name in ("../test.cndb", "dir.cndb", "link.cndb", "other.txt"):
        with pytest.raises((ValueError, OSError)), serve([name]):
            pytest.fail("Invalid file allowed")
