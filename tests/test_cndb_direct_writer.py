"""Incremental, lossless CNDB 4.0 creation."""
from functools import partial

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.layout import remote_catalog

writer = partial(CndbTools.writer, version="4.0")


@pytest.mark.parametrize("name,dtype", [(None, "<f4"), ("chr1", ">f8")])
def test_contiguous_writer(tmp_path, name, dtype):
    path = tmp_path / "run.cndb"
    xyz = np.arange(18, dtype=dtype).reshape(2, 3, 3)
    xyz[1, 1, 0] = np.nan
    labels = np.array([1, 2, 3], dtype=np.int16) if name else ["A1", "B2", "Δ"]
    pos = np.arange(6, dtype=np.int64).reshape(3, 2) + 10**10
    with writer(path, types=labels, n_frames=2, trajectory=name, genomic_positions=pos) as frames:
        frames.write(np.int64(0), xyz[0])
        frames.write(2**63 - 1, xyz[1])
        assert not path.exists()
    with pytest.raises(ValueError, match="closed"):
        frames.write(12, xyz[0])
    with h5py.File(path) as h:
        assert h.attrs["format"] == "cndb" and h.attrs["format_version"] == "4.0"
        assert remote_catalog(h) == ([name] if name else None)
        group = h[name or "/"]
        for key in ("frame_ids", "coordinates"):
            ds = group[key]
            assert ds.chunks is None and ds.compression is None and ds.id.get_offset() is not None
            assert ds.id.get_storage_size() == ds.nbytes
        assert group["frame_ids"].dtype == np.dtype("<i8")
        assert group["frame_ids"].id.get_offset() < group["coordinates"].id.get_offset()
        if name:
            assert group["types"].dtype == labels.dtype
            np.testing.assert_array_equal(group["types"][:], labels)
        else:
            np.testing.assert_array_equal(group["types"].asstr(encoding="utf-8")[:], labels)
        np.testing.assert_array_equal(group["genomic_position"][:], pos)
        assert group["coordinates"].dtype == xyz.dtype
        assert group["coordinates"][1].tobytes() == xyz[1].tobytes()
    with CndbTools().load(path, trajectory=name) as reader:
        assert reader.format_version == "4.0"
        assert reader.frame_ids == ["0", str(2**63 - 1)]
        np.testing.assert_array_equal(reader.xyz(frames=[2**63 - 1, 0]), xyz[::-1])


@pytest.mark.parametrize("key,frame,error", [
    (4, np.zeros((1, 3)), ValueError), (3, np.zeros((1, 3)), ValueError),
    (2**63, np.zeros((1, 3)), ValueError), (6.2, np.zeros((1, 3)), TypeError),
    (6, np.zeros((3, 1)), ValueError), (6, np.zeros((1, 3), dtype="f4"), TypeError),
])
def test_invalid_frame_does_not_publish(tmp_path, key, frame, error):
    with pytest.raises(error):
        with writer(tmp_path / "run", types=[b"A1"], n_frames=2) as frames:
            frames.write(4, np.zeros((1, 3)))
            frames.write(key, frame)
    assert not list(tmp_path.iterdir())


def test_no_partial_output_or_replacement(tmp_path):
    path = tmp_path / "run"
    xyz = np.zeros((1, 3))
    with pytest.raises(ValueError, match="received 0"):
        with writer(path, types=["A1"], n_frames=1):
            pass
    with pytest.raises(TypeError, match="float32"):
        with writer(path, types=["A1"], n_frames=1, dtype="float32") as frames:
            frames.write(1, xyz)
    with pytest.raises(ValueError, match="More frames"):
        with writer(path, types=["A1"], n_frames=1) as frames:
            frames.write(1, xyz)
            frames.write(2, xyz)
    with pytest.raises(RuntimeError):
        with writer(path, types=["A1"], n_frames=1) as frames:
            frames.write(1, xyz)
            raise RuntimeError("cancelled")
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        with writer(path, types=["A1"], n_frames=1) as first:
            first.write(2, xyz)
            with writer(path, types=["A1"], n_frames=1) as second:
                second.write(1, xyz)
    with h5py.File(path) as h:
        assert h["frame_ids"][0] == 1
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("dtype", ["<f4", ">f8"])
def test_one_range_per_frame_or_interval_after_open(tmp_path, dtype):
    from tests.test_cndbtools_stream import _serve_directory
    path = tmp_path / "arbitrary-name"
    frames = np.arange(3*4980*3, dtype=dtype).reshape(3, 4980, 3)
    with writer(path, types=["A1"] * 4980, n_frames=3) as handle:
        for key, xyz in zip((11, 13, 10007), frames):
            handle.write(key, xyz)
    with _serve_directory(tmp_path) as url:
        # No S3 client, filename extension or local index.
        link = url + "/arbitrary-name?key=example%2Bvalue"
        with CndbTools().load(link) as reader:
            assert reader.format_version == "4.0"
            for i, selection in ((2, None), (0, range(1700, 1800))):
                before = reader.stream_stats()
                actual = reader.xyz(frames=[reader.frame_ids[i]], beadSelection=selection)[0]
                after = reader.stream_stats()
                assert after["http_requests"] - before["http_requests"] == 1
                assert after["bytes_read"] - before["bytes_read"] == actual.nbytes
                expected = frames[i] if selection is None else frames[i, selection]
                np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(CndbTools.read_frame(link, 13, start=-4), frames[1, -4:])


def test_direct_layout_cannot_just_relabel_compressed_cube(tmp_path):
    from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
    path = tmp_path / "invalid.cndb"
    with h5py.File(path, "x") as h:
        h.attrs.update(format="cndb", format_version="4.0")
        h["frame_ids"] = np.array([1, 2], dtype="i8")
        h.create_dataset("coordinates", data=np.zeros((2, 5, 3)), compression="gzip")
    with pytest.raises(CNDBFormatError, match="contiguous"):
        CndbTools.read_frame(path, 1)
