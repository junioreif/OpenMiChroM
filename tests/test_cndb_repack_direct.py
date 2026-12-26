"""Lossless CNDB repacking and physically contiguous 4.0 frame reads."""
import json
import sys

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from scripts import stage_cndb


def test_direct_archive_frontloads_metadata_and_addresses_frames(tmp_path):
    src = tmp_path / "source.cndb"
    names = ["replica1_chr1", "replica2_chr1", "replica3_chr1"]
    n = 2048
    with h5py.File(src, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5.create_group("Header").attrs["genome"] = "hg38"
        for i, name in enumerate(names):
            group = h5.create_group(name)
            group.attrs["units"] = "nm"
            group["types"] = np.full(n, b"A1")
            group["genomic_position"] = np.arange(2 * n).reshape(n, 2)
            positions = group.create_group("spatial_position")
            for frame in (0, 247):
                coordinates = np.full((n, 3), i + frame + 1e-12, dtype=">f8")
                coordinates[0] = [-0.0, np.nan, np.inf]
                positions[f"t_{frame}"] = coordinates

    path = CndbTools.repack(src, tmp_path / "direct.cndb", version="4.0")
    with h5py.File(src) as original, h5py.File(path) as h5, path.open("rb") as raw:
        assert h5.attrs["format_version"] == h5["Header"].attrs["format_version"] == "4.0"
        assert h5["Header"].attrs["genome"] == "hg38"
        assert json.loads(h5.attrs["_cndb_trajectories"]) == names
        start = min(h5[name]["coordinates"].id.get_offset() for name in names)
        for name in names:
            group = h5[name]
            cube = group["coordinates"]
            assert group.attrs["units"] == "nm"
            assert cube.chunks is cube.compression is cube.external is None
            assert not cube.is_virtual and cube.dtype == np.dtype(">f8")
            assert h5py.h5o.get_info(cube.id).addr < start
            for key in ("frame_ids", "types", "genomic_position"):
                ds = group[key]
                assert ds.id.get_offset() + ds.nbytes <= start
                if key != "frame_ids":
                    np.testing.assert_array_equal(ds[:], original[name][key][:])
            assert group["frame_ids"].dtype == np.dtype("<i8")
            assert group["frame_ids"].attrs["prefix"] == "t_"
            assert group["frame_ids"][:].tolist() == [0, 247]
            raw.seek(cube.id.get_offset() + n * 3 * cube.dtype.itemsize)
            expected = original[name]["spatial_position/t_247"][:].tobytes()
            assert raw.read(len(expected)) == expected


@pytest.mark.parametrize("version", ["2.1", "3.0", "4.0"])
def test_repack_flat_round_trip_via_direct(tmp_path, version):
    src = tmp_path / "source.cndb"
    xyz = np.arange(9, dtype=np.float32).reshape(3, 3)
    with h5py.File(src, "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5["types"] = [b"A1", b"B1", b"A2"]
        h5["loops"] = [[1, 3]]
        h5["11"] = xyz
    intermediate = CndbTools.repack(src, tmp_path / "stage.cndb", version=version)
    direct = CndbTools.repack(intermediate, tmp_path / "direct.cndb", version="4.0", compression=False)
    restored = CndbTools.repack(direct, tmp_path / "restored.cndb", version=version)
    with h5py.File(restored) as h5:
        np.testing.assert_array_equal(h5["loops"][:], [[1, 3]])
        if version == "2.1":
            assert "_cndb_offsets" in h5
        elif version == "3.0":
            assert h5["coordinates"].compression == "gzip"
        else:
            assert h5["coordinates"].id.get_offset() is not None
    with CndbTools.open(restored) as reader:
        assert reader.frame_ids == ["11"]
        np.testing.assert_array_equal(reader.xyz()[0], xyz)


def test_direct_cli_and_incompatible_compression(tmp_path, monkeypatch):
    src, dest = tmp_path / "inputs", tmp_path / "outputs"
    src.mkdir()
    with h5py.File(src / "a.cndb", "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5["1"] = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="uncompressed"):
        CndbTools.repack(src / "a.cndb", dest, version="4.0", compression=True)
    assert not dest.exists()
    args = ["stage_cndb.py", str(src), str(dest), "--version", "4.0"]
    monkeypatch.setattr(sys, "argv", args)
    stage_cndb.main()
    assert not dest.exists()
    args.append("--write")
    stage_cndb.main()
    result = json.loads((dest / "manifest.jsonl").read_text())
    assert result["version"] == "4.0" and result["verified"]
