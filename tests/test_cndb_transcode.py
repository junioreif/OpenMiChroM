"""Native repacking is lossless and reads the root directory once per pass."""
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream import archive, binary, metadata, transcode
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
from OpenMiChroM._cndb_stream.repack import repack_cndb


@pytest.mark.parametrize("convert", [CndbTools.repack, repack_cndb])
def test_both_entry_points_transcode_both_directions(tmp_path, convert):
    source = tmp_path / "source"
    xyz = np.arange(27, dtype="<f8").reshape(3, 3, 3)
    xyz[0, 1] = np.nan
    xyz[2, 2, 0] = -0.0
    intervals = np.arange(6).reshape(3, 2)
    ids = [0, 7, 2**53 + 1]
    types = ["A1", "B1", "B2"]
    with CndbTools.writer(source, types=types, genomic_positions=intervals, version="5.0") as out:
        for label, frame in zip(ids, xyz):
            out.write(label, frame)
    for version in ("5.1", "5.0"):
        target = tmp_path / version
        assert convert(source, target, version=version) == target
        with CndbTools.open(target) as result:
            assert result.format_version == version
            assert result.frame_ids == list(map(str, ids))
            assert result.xyz().tobytes() == xyz.tobytes()
            assert result.types == types
            np.testing.assert_array_equal(result.genomic_positions, intervals)
        with pytest.raises(FileExistsError):
            convert(source, target, version=version)
        source = target
    for kwargs in ({"fast_start": True}, {"compression": False}):
        with pytest.raises(ValueError):
            convert(source, tmp_path / "invalid", version="5.1", **kwargs)
        assert not (tmp_path / "invalid").exists()


def test_paged_transcode_reuses_directories_and_verifies_all_tracks(tmp_path, monkeypatch):
    # Exercise descriptor paging with a small, deterministic fixture.
    monkeypatch.setattr(archive, "MAX_CATALOG", 8192)
    entries = {}
    src = tmp_path / "many"
    with src.open("x+b") as stream:
        stream.write(bytes(archive.NATIVE_SIZE))
        for i in range(129):
            tiles = binary.TileWriter(1)
            with tiles.buffer:
                tiles.append(np.full((1, 3), i, dtype="<f4"))
                entry = tiles.finish(stream, [i], "t_", 1, np.dtype("<f4"))
            metadata.write_tree(entry, stream, metadata.group())
            entries[f"replica{i}_chr1"] = entry
        catalog = {"trajectories": entries}
        metadata.write_tree(catalog, stream, metadata.group())
        archive.write_directory(stream, archive.NATIVE, catalog)

    directories = []
    unpack = archive.unpack

    def record(*args, **kwargs):
        result = unpack(*args, **kwargs)
        if "trajectories" in result:
            directories.append(len(result["pages"]))
        return result

    monkeypatch.setattr(archive, "unpack", record)
    converted = repack_cndb(src, tmp_path / "trial", version="5.1")
    # Initial source, write readback, then fresh source and result for verification.
    assert len(directories) == 4 and min(directories) > 1
    for i in (0, 64, 128):
        xyz = CndbTools.read_frame(converted, i, trajectory=f"replica{i}_chr1")
        assert np.all(xyz == i)

    def damage_last(stream, magic, target):
        archive.write_directory(stream, magic, target)
        offset = target["trajectories"]["replica128_chr1"]["offset"] + 8
        stream.seek(offset)
        bad = stream.read(1)[0] ^ 1
        stream.seek(offset)
        stream.write(bytes([bad]))

    monkeypatch.setattr(transcode, "write_directory", damage_last)
    with pytest.raises(CNDBFormatError, match="checksum"):
        CndbTools.repack(src, tmp_path / "bad", version="5.1")
    assert not (tmp_path / "bad").exists()
