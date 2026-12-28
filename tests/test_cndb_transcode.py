"""Native repacking is lossless and reads the root directory once per pass."""
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream import archive, binary, hybrid, metadata, transcode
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


def test_grouped_hdf5_repacking_reuses_directory_per_pass(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    source = tmp_path / "source"
    with h5py.File(source, "w") as h5:
        h5.attrs.update(format="cndb", format_version="2.0")
        for i in range(40):
            track = h5.create_group(f"replica{i}_chr1")
            track["types"] = [b"A1", b"B1"]
            frames = track.create_group("spatial_position")
            for label in (3, 10, 24):
                frames[f"t_{label}"] = np.full((2, 3), i + label, dtype=">f4")

    directories = []
    unpack = archive.unpack

    def record(*args, **kwargs):
        result = unpack(*args, **kwargs)
        if "trajectories" in result:
            directories.append(len(result.get("pages", ())))
        return result

    monkeypatch.setattr(archive, "unpack", record)
    with monkeypatch.context() as limits:
        limits.setattr(archive, "MAX_CATALOG", 6144)
        native = repack_cndb(source, tmp_path / "native", version="5.1")
        restored = repack_cndb(native, tmp_path / "restored", version="4.0")
    packed = repack_cndb(restored, tmp_path / "hybrid", version="4.1")
    # Each output gets a fresh verification pass; only native archives use pages.
    assert len(directories) == 6
    assert min(directories[:4]) > 1 and directories[4:] == [0, 0]
    for path in (native, restored, packed):
        data = CndbTools.read_frame(path, 24, trajectory="replica39_chr1")
        assert data.tobytes() == np.full((2, 3), 63, dtype=">f4").tobytes()

    # Keep a valid HDF5 layout and chunk map, but change the very last frame.
    seal = hybrid.seal

    def change_last(path):
        with h5py.File(path, "r+") as h5:
            h5["replica39_chr1/coordinates"][-1, 0, 0] = 0
        seal(path)

    monkeypatch.setattr(hybrid, "seal", change_last)
    with pytest.raises(CNDBFormatError, match="Coordinate mismatch at replica39_chr1/t_24"):
        repack_cndb(restored, tmp_path / "damaged", version="4.1")
    assert not (tmp_path / "damaged").exists()
