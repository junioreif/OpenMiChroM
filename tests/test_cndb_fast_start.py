"""The opt-in binary prefix accelerates one-shot reads but remains ordinary HDF5."""
import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError, FrameNotFoundError
from OpenMiChroM._cndb_stream.http_file import RangeFile
from OpenMiChroM._structural_io import detect_structural_file
from tests.test_cndbtools_stream import _serve_directory


@pytest.mark.parametrize("name,dtype", [(None, ">f8"), ("replica2_chr1", "<f4")])
def test_fast_start_has_two_http_requests(tmp_path, name, dtype, monkeypatch):
    data = np.arange(3 * 4980 * 3, dtype=dtype).reshape(3, -1, 3)
    path = tmp_path / "server.cndb"
    with CndbTools.writer(path, types=["A1"] * 4980, n_frames=3,
                          trajectory=name, fast_start=True) as writer:
        for i, key in enumerate((40, 90, 140)):
            writer.write(key, data[i])
    with h5py.File(path) as h5:
        assert h5.userblock_size == 16384
        np.testing.assert_array_equal(h5[name or "/"]["coordinates"][:], data)
    local, info = CndbTools.read_frame(path, 40, trajectory=name, return_stats=True)
    assert local.tobytes() == data[0].tobytes()
    assert info == {"http_requests": 0, "bytes_read": 0}
    calls = []
    original = RangeFile.fetch

    def record(stream, start, stop):
        calls.append((start, stop))
        return original(stream, start, stop)

    monkeypatch.setattr(RangeFile, "fetch", record)
    with _serve_directory(tmp_path) as base:
        url = base + "/" + path.name
        for source in (url, path):
            assert detect_structural_file(source).format_version == "4.0"
            with CndbTools.open(source, trajectory=name) as reader:
                np.testing.assert_array_equal(reader.xyz(frames=[90])[0], data[1])
        for frame, sl in ((140, slice(70, 170)), (40, slice(None)), (90, slice(-4, None))):
            calls.clear()
            actual, info = CndbTools.read_frame(url, frame, trajectory=name, start=sl.start,
                                                stop=sl.stop, return_stats=True)
            assert actual.tobytes() == data[(frame - 40)//50, sl].tobytes()
            assert len(calls) == 2
            assert calls[0][0] == 0
            assert calls[1][1] - calls[1][0] == actual.nbytes
            assert info == {"http_requests": 2, "bytes_read": 32768 + actual.nbytes}
        with pytest.raises(FrameNotFoundError):
            CndbTools.read_frame(url, 70, trajectory=name)
        with path.open("r+b") as f:
            f.seek(27)
            old = f.read(1)
            f.seek(27)
            f.write(bytes([old[0] ^ 1]))
        with pytest.raises(CNDBFormatError, match="checksum"):
            CndbTools.read_frame(url, 90, trajectory=name)


def test_fast_start_repack_preserves_ids_and_endianness(tmp_path):
    path = tmp_path / "old.cndb"
    with h5py.File(path, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        for name in ("chr1", "chr2"):
            group = h5.create_group(name)
            group["types"] = [b"A1", b"B1"]
            sp = group.create_group("spatial_position")
            for fid in [0, 4, 8]:
                sp["t_" + str(fid)] = np.full((2, 3), fid + int(name[-1]), dtype=">f4")
    output = CndbTools.repack(path, tmp_path / "new.cndb", version="4.0", fast_start=True)
    with _serve_directory(tmp_path) as url:
        for key in (4, "t_4"):
            read = CndbTools.read_frame(url + "/" + output.name, key, trajectory="chr2")
            np.testing.assert_array_equal(read, np.full((2, 3), 6))
            assert read.dtype == np.dtype(">f4")
        with pytest.raises(ValueError, match="trajectory"):
            CndbTools.read_frame(url + "/" + output.name, 4)


def test_fast_start_cannot_renumber_or_publish_irregular_frames(tmp_path):
    path = tmp_path / "error.cndb"
    with pytest.raises(ValueError, match="evenly spaced"):
        with CndbTools.writer(path, types=["A1"], n_frames=3, fast_start=True) as writer:
            for key in [0, 2, 9]:
                writer.write(key, np.zeros((1, 3)))
    assert not path.exists()
    with pytest.raises(ValueError, match="only for CNDB 4"):
        CndbTools.repack("unused", path, version="3.0", fast_start=True)
