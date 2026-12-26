"""Compatibility of frame labels, trajectory names and genomic coordinates."""

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.exceptions import CNDBIndexError


def _as_version(source, version):
    if version == "1.0":
        return source
    return CndbTools.repack(source, source.with_name(f"{version}.cndb"), version=version)


@pytest.mark.parametrize("version", ["1.0", "2.1", "3.0", "4.0"])
def test_prefixed_root_frames_and_intervals_survive_ndb_export(tmp_path, version):
    source = tmp_path / "original.cndb"
    intervals = np.array([[10001, 20000], [20001, 45000]])
    xyz = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    with h5py.File(source, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5["types"] = [b"A1", b"B2"]
        h5["genomic_position"] = intervals
        h5["t_12"] = xyz[1]
        h5["t_2"] = xyz[0]

    path = _as_version(source, version)
    with CndbTools().load(path) as tool:
        assert tool.frame_ids == ["t_2", "t_12"]
        np.testing.assert_array_equal(tool.xyz(frames=[12, "t_2"]), xyz[::-1])

    exported = CndbTools.cndb_to_ndb(path, tmp_path / "export.ndb")
    restored = CndbTools.ndb_to_cndb(exported, tmp_path / "restored.cndb")
    with CndbTools.open(restored) as tool:
        assert tool.frame_ids == ["2", "12"]
        np.testing.assert_array_equal(tool.xyz(), xyz)
        np.testing.assert_array_equal(tool.genomic_positions, intervals)


@pytest.mark.parametrize("version", ["1.0", "2.1", "3.0", "4.0"])
def test_numeric_trajectory_names_are_not_root_frames(tmp_path, version):
    source = tmp_path / "replicas.cndb"
    with h5py.File(source, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        for name in ("1", "2"):
            group = h5.create_group(name)
            group["types"] = [b"A1", b"B2"]
            group.create_group("spatial_position")["t_7"] = np.full((2, 3), float(name))

    path = _as_version(source, version)
    with pytest.raises((CNDBIndexError, ValueError), match="trajectory"):
        CndbTools.open(path)
    for name in ("1", "2"):
        with CndbTools.open(path, trajectory=name) as tool:
            assert tool.current_trajectory == name
            assert tool.frame_ids == ["t_7"]
            np.testing.assert_array_equal(tool.xyz(frames=7), np.full((1, 2, 3), float(name)))


@pytest.mark.parametrize("version", ["2.1", "3.0", "4.0"])
def test_discover_many_trajectories_with_bounded_remote_reads(tmp_path, version):
    from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
    from OpenMiChroM._structural_io import detect_structural_file
    from tests.test_cndbtools_stream import _serve_directory

    source = tmp_path / "original.cndb"
    names = [f"replica{i}_chr1" for i in range(100)]
    with h5py.File(source, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        for name in names:
            group = h5.create_group(name)
            group["types"] = np.full(2048, b"A1")
            group.create_group("spatial_position")["1"] = np.ones((2048, 3), dtype="f4")

    path = _as_version(source, version)
    with _serve_directory(tmp_path) as base:
        url = base + "/" + path.name
        detected = detect_structural_file(url)
        assert detected.direct_streaming_supported
        assert detected.trajectories == names
        with CndbTools().load(url, trajectory=names[-1]) as reader:
            assert reader.trajectories == names
            assert reader._stream_backend.traj.file.requests < 48
        with h5py.File(path, "r+") as h5:
            h5.attrs["_cndb_trajectories"] = np.bytes_('["../outside"]')
        with pytest.raises(CNDBFormatError, match="catalog"):
            CndbTools().load(url, trajectory=names[-1])


def test_counting_dense_numeric_frames_does_not_walk_remote_link_tree(tmp_path):
    from tests.test_cndbtools_stream import _serve_directory

    source = tmp_path / "original.cndb"
    with h5py.File(source, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        group = h5.create_group("replica1_chr1")
        group["types"] = [b"A1"]
        frames = group.create_group("spatial_position")
        for i in range(2048):
            frames[str(i)] = np.full((1, 3), i, dtype="f4")
    path = _as_version(source, "2.1")
    with _serve_directory(tmp_path) as base:
        with CndbTools().load(base + "/" + path.name, trajectory="replica1_chr1") as reader:
            assert reader.Nframes == 2048
            assert reader._stream_backend.traj.file.requests < 20
            assert reader.xyz(frames=1999)[0, 0, 0] == 1999
