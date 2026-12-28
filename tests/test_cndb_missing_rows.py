"""Missing-row hints must never alter coordinates or source annotations."""
from contextlib import closing

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools as C
from OpenMiChroM._cndb_stream.access import open_paged
from OpenMiChroM._cndb_stream.binary import BinarySeries
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError


def counts(path, trajectory=None):
    with closing(open_paged(path, remote=False, trajectory=trajectory, annotations=False)) as reader:
        return reader.entry["missing_coordinate_rows"]


@pytest.mark.parametrize("version", ["5.0", "5.1"])
@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_count_only_full_triplets_including_late_missing_rows(tmp_path, version, dtype):
    path = tmp_path / "two-tiles.cndb"
    dense = np.arange(1601 * 3, dtype=dtype).reshape(-1, 3)
    sparse = dense.copy()
    sparse[0] = [np.nan, 1, np.nan]
    sparse[1] = [np.nan, np.nan, np.inf]
    sparse[2] = [0, -0.0, -np.inf]
    sparse[800] = np.nan
    sparse[801] = -np.nan
    sparse[-1] = np.nan
    sparse.view(dtype.replace("f", "u"))[-1, 1] |= 15  # non-default NaN payload
    expected = sparse.tobytes()
    with C.writer(path, types=["A1"] * len(dense), version=version) as writer:
        writer.write(1, dense)
        writer.write(8, sparse)
        writer.write(50, sparse)
    assert counts(path) == 6
    assert sparse.tobytes() == C.read_frame(path, 8).tobytes() == expected


def test_counts_in_mixed_assembly_and_extracted_trajectory(tmp_path):
    sources = {}
    for chromosome, version in enumerate(("5.0", "5.1"), 1):
        path = tmp_path / version
        with C.writer(path, types=["A1"] * 3, version=version) as writer:
            writer.write(1, np.ones((3, 3)))
            data = np.zeros((3, 3))
            data[:chromosome - 1] = np.nan
            writer.write(3, data)
        sources[(1, str(chromosome))] = path
    mixed = C.combine(sources, tmp_path / "mixed")
    for key, expected in [("replica1_chr1", 0), ("replica1_chr2", 1)]:
        assert counts(mixed, key) == expected
        assert counts(C.extract(mixed, tmp_path / key, trajectory=key)) == expected


def test_repack_preserves_annotations_and_recomputes_per_track_counts(tmp_path):
    source = tmp_path / "source.cndb"
    with h5py.File(source, "w") as h5:
        h5.attrs.update(format="cndb", format_version="2.0", missing_coordinate_rows=1)
        for i in range(2):
            group = h5.create_group(f"replica1_chr{i + 1}")
            group["types"] = [b"A1", b"B1"]
            group.attrs["units"] = "nm"
            frames = group.create_group("spatial_position")
            frames["1"] = np.ones((2, 3))
            data = np.zeros((2, 3))
            data[:i] = np.nan
            frames["2"] = data
    native = C.repack(source, tmp_path / "native", version="5.0")
    adaptive = C.repack(native, tmp_path / "adaptive", version="5.1")
    restored = C.repack(adaptive, tmp_path / "restored", version="4.0")
    for key, expected in [("replica1_chr1", 0), ("replica1_chr2", 1)]:
        assert counts(native, key) == counts(adaptive, key) == expected
        with h5py.File(restored) as h5:
            assert h5.attrs["missing_coordinate_rows"] == 1
            assert h5[key].attrs["units"] == "nm"
            assert h5[key].attrs["missing_coordinate_rows"] == expected


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("actual", [0, 1])
def test_restore_overrides_stale_per_track_hdf5_count(tmp_path, nested, actual):
    source = tmp_path / "source"
    name = "replica1_chr1" if nested else "/"
    late = np.zeros((2, 3))
    late[:actual] = np.nan
    with h5py.File(source, "w") as h5:
        h5.attrs.update(format="cndb", format_version="2.0")
        track = h5.create_group(name) if nested else h5
        track.attrs.update(missing_coordinate_rows=1 - actual, units="nm")
        track["types"] = [b"A1", b"B1"]
        frames = track.create_group("spatial_position") if nested else track
        frames["1"] = np.ones((2, 3))
        frames["2"] = late

    native = C.repack(source, tmp_path / "native", version="5.0")
    adaptive = C.repack(native, tmp_path / "adaptive", version="5.1")
    assert counts(adaptive, name) == actual
    restored = C.repack(adaptive, tmp_path / "restored", version="4.0")
    with h5py.File(restored) as result, h5py.File(source) as original:
        assert original[name].attrs["missing_coordinate_rows"] == 1 - actual
        assert result[name].attrs["missing_coordinate_rows"] == actual
        assert result[name].attrs["units"] == "nm"
        assert result[name]["coordinates"][1].tobytes() == late.tobytes()


def test_old_descriptors_are_unknown_and_bad_counts_are_rejected(tmp_path):
    path = tmp_path / "one.cndb"
    with C.writer(path, types=["B2"], version="5.0") as writer:
        writer.write(1, np.zeros((1, 3)))
    with closing(open_paged(path, remote=False, annotations=False)) as reader:
        entry = dict(reader.entry)
        entry.pop("missing_coordinate_rows")
        assert BinarySeries(entry, reader.read, reader.size).missing_coordinate_rows is None
        for bad in (None, False, -1, 2, 1.0, "1"):
            with pytest.raises(CNDBFormatError, match="missing"):
                BinarySeries(dict(entry, missing_coordinate_rows=bad), reader.read, reader.size)
