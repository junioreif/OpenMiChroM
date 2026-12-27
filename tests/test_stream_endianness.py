"""Coordinate values must not depend on the HDF5 dataset's byte order."""

import json

import h5py
import numpy as np
import pytest

from OpenMiChroM.CndbTools import CndbTools
from OpenMiChroM._cndb_stream import IndexedCNDB
from OpenMiChroM._cndb_stream.index import build_index
from OpenMiChroM._cndb_stream.embedded_writer import write_embedded_index
from OpenMiChroM._cndb_stream.embedded import LimitedMetadataRangeFile
from OpenMiChroM._cndb_stream.exceptions import CNDBIndexError
from tests.test_cndbtools_stream import _serve_directory


def _make_file(path, dtype, *, nested=True, compressed=False):
    expected = np.array([[1.25, -2.5, 3.75], [4.5, 5.125, -6.25],
                         [7.5, 8.25, 9.125]], dtype=dtype)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(format="cndb", format_version="1.0.0")
        group = handle.create_group("replica1") if nested else handle
        group.create_dataset("types", data=[0, 1, 0])
        frames = group.create_group("spatial_position") if nested else group
        options = dict(chunks=(2, 3), compression="gzip", shuffle=True,
                       fletcher32=True) if compressed else {}
        frames.create_dataset("1", data=expected, **options)
        frames.create_dataset("2", data=(expected + 0.5).astype(dtype), **options)
    return expected


def _frame(index, nested):
    return (index["trajectories"]["replica1"] if nested else index)["frames"]["1"]


@pytest.mark.parametrize("dtype", [">f4", ">f8", "<f4", "<f8"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_local_coordinates_keep_file_byte_order(tmp_path, dtype, nested, compressed):
    source, sidecar = tmp_path / "coordinates.cndb", tmp_path / "index.json"
    expected = _make_file(source, dtype, nested=nested, compressed=compressed)
    index = build_index(source, sidecar)
    assert _frame(index, nested)["dtype"] == np.dtype(dtype).str
    with IndexedCNDB(h5_path=source, index_path=sidecar) as reader:
        np.testing.assert_array_equal(reader.get_coordinates(1, start=1, stop=3), expected[1:])
    with CndbTools.open(source) as reader:
        np.testing.assert_array_equal(reader.xyz(frames=[1])[0], expected)


@pytest.mark.parametrize("dtype", [">f4", ">f8"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("compressed", [False, True])
def test_embedded_http_coordinates_keep_byte_order_with_cached_index(
    tmp_path, dtype, nested, compressed,
):
    source = tmp_path / "coordinates.cndb"
    expected = _make_file(source, dtype, nested=nested, compressed=compressed)
    write_embedded_index(source)
    cache = tmp_path / "object-offsets.json.gz"
    with _serve_directory(tmp_path) as url:
        for cache_hit in (False, True):
            with IndexedCNDB.from_embedded_index(h5_url=f"{url}/{source.name}",
                                                index_cache_path=cache) as reader:
                assert reader.index_cache_hit is cache_hit
                np.testing.assert_array_equal(reader.get_coordinates(1, 1, 3), expected[1:])
                np.testing.assert_array_equal(reader.get_coordinates(2, 0, 1), expected[:1] + 0.5)
                assert reader.prefetch_frame_metadata([1])["1"]["dtype"] == dtype


@pytest.mark.parametrize("dtype", [">f4", ">f8", "<f4"])
def test_legacy_local_sidecar_recovers_byte_order_from_hdf5_header(tmp_path, dtype):
    source, sidecar = tmp_path / "coordinates.cndb", tmp_path / "index.json"
    expected = _make_file(source, dtype)
    index = build_index(source)
    for frame in index["trajectories"]["replica1"]["frames"].values():
        frame["dtype"] = np.dtype(dtype).name  # Metadata emitted before 2.0.
    sidecar.write_text(json.dumps(index))
    with IndexedCNDB(h5_path=source, index_path=sidecar) as reader:
        np.testing.assert_array_equal(reader.get_coordinates(1), expected)
        assert reader.data_bytes_read == expected.nbytes


def test_moved_index_rejects_stale_cache(tmp_path):
    source, cache = tmp_path / "coords.cndb", tmp_path / "cache.json.gz"
    _make_file(source, "<f4")
    write_embedded_index(source)
    with _serve_directory(tmp_path) as base:
        url = f"{base}/{source.name}"
        with CndbTools.open(url, index_cache_path=cache) as first:
            assert not first.stream_index_cache_hit
        original = cache.read_bytes()
        _make_file(source, ">f8")
        with h5py.File(source, "a") as h5:
            h5["extra"] = np.arange(2048)
        write_embedded_index(source)
        with pytest.raises(CNDBIndexError, match="index has moved"):
            CndbTools.open(url, index_cache_path=cache)
        with CndbTools.open(url, index_cache_path=cache, use_index_cache=False) as fresh:
            assert not fresh.stream_index_cache_hit
            assert fresh.xyz(frames=[1])[0, 0, 0] == 1.25
        assert cache.read_bytes() == original


def test_remote_sidecar_never_guesses_missing_byte_order(tmp_path):
    source, sidecar = tmp_path / "coordinates.cndb", tmp_path / "index.json"
    expected = _make_file(source, ">f4")
    index = build_index(source, sidecar)
    with _serve_directory(tmp_path) as url:
        with IndexedCNDB(h5_url=f"{url}/{source.name}", index_url=f"{url}/{sidecar.name}") as reader:
            np.testing.assert_array_equal(reader.get_coordinates(1), expected)
        _frame(index, True)["dtype"] = "float32"
        sidecar.write_text(json.dumps(index))
        with IndexedCNDB(h5_url=f"{url}/{source.name}", index_url=f"{url}/{sidecar.name}") as reader:
            np.testing.assert_array_equal(reader.get_coordinates(1), expected)
            assert reader.data_bytes_read == expected.nbytes
            assert 0 < reader.metadata_bytes_read <= 1024 * 1024
            metadata_bytes = reader.metadata_bytes_read
            np.testing.assert_array_equal(reader.get_coordinates(1), expected)
            assert reader.metadata_bytes_read == metadata_bytes


def test_legacy_remote_sidecar_fails_safely_if_header_cannot_be_resolved(tmp_path):
    source, sidecar = tmp_path / "coordinates.cndb", tmp_path / "index.json"
    _make_file(source, ">f4")
    index = build_index(source)
    _frame(index, True).update(dtype="float32", path="/missing/dataset")
    sidecar.write_text(json.dumps(index))
    with _serve_directory(tmp_path) as url:
        with IndexedCNDB(h5_url=f"{url}/{source.name}", index_url=f"{url}/{sidecar.name}") as reader:
            with pytest.raises(CNDBIndexError, match="bounded HDF5 header recovery failed"):
                reader.get_coordinates(1)
            assert reader.data_bytes_read == 0


@pytest.mark.parametrize("limit", ["bytes", "requests", "time"])
def test_legacy_remote_header_recovery_is_bounded(monkeypatch, limit):
    reader = LimitedMetadataRangeFile("http://127.0.0.1/not-contacted")
    def unexpected_read(*args, **kwargs):
        pytest.fail("The budget must be enforced before a network request")
    monkeypatch.setattr(reader._reader, "read_range", unexpected_read)
    if limit == "bytes":
        reader._reader.bytes_read = 1024 * 1024
    elif limit == "requests":
        reader.requests = 128
    else:
        reader.deadline = 0
    with pytest.raises(CNDBIndexError, match="read budget"):
        reader.read(1)
