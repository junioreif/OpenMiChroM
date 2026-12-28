"""The unit of assembly is a chromosome copy, never a row in a shared time axis."""
from pathlib import Path
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools as C
from OpenMiChroM._cndb_stream import archive, binary
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
from OpenMiChroM._structural_io import detect_structural_file
from tests.test_cndb_next import make_sample
from tests.test_cndbtools_stream import _serve_directory


def single(path, label=0, ids=(0, 3, 7), version="5.0", n=11, dtype=">f8"):
    with C.writer(path, types=["A1"]*n, n_frames=len(ids), version=version) as out:
        for i in ids:
            out.write(i, np.full((n, 3), label * 10 + i, dtype=dtype))
    return path


def test_diploid_nuclei_and_independent_clocks(tmp_path):
    order = [(f"chr{i}", copy) for i in range(1, 23) for copy in "AB"] + ["X", "Y"]
    patterns = {}
    for replica in (10, 2):
        folder = tmp_path / f"run{replica}"
        folder.mkdir()
        patterns[replica] = folder / "step_{index}.cndb"
        for i in range(46):
            single(folder / f"step_{i}.cndb", replica * 100 + i, (0, replica), n=7 + i)
    result = C.combine(patterns, tmp_path / "nuclei", chromosomes=order)
    info = C.catalog(result)
    assert len(info) == 92
    assert [x["chain_index"] for x in info] == list(range(46))*2
    assert [x["replica"] for x in info] == [2]*46 + [10]*46
    assert [x["chromosome"] for x in info[:46]] == [f"chr{i}" for i in range(1, 23) for _ in "AB"] + ["chrX", "chrY"]
    assert [x["copy"] for x in info[:46]] == list("AB")*22 + [None, None]
    for i, rec in enumerate(info):
        rep = rec["replica"]
        arr = C.read_frame(result, rep, trajectory=rec["trajectory"])
        assert arr.shape == (7 + i%46, 3) and arr.dtype == ">f8"
        assert np.all(arr == (rep*100 + i%46)*10 + rep)
    with _serve_directory(tmp_path) as base:
        url = base + "/nuclei"
        assert C.catalog(url) == info
        x, stats = C.read_frame(url, 2, trajectory="replica2_chr1_copyB", return_stats=True)
        assert np.all(x == 2012) and stats["http_requests"] == 2
    extracted = C.extract(result, tmp_path / "one", trajectory="replica2_chr1_copyB")
    assert C.catalog(extracted) == [info[1]]
    assert C.read_frame(extracted, 2).tobytes() == x.tobytes()


@pytest.mark.parametrize("version", ["1.0", "2.1", "3.0", "4.0", "4.1", "5.0", "5.1"])
def test_mixed_sources_headers_and_restore(tmp_path, version):
    src = tmp_path / "legacy"
    data = make_sample(src, nested=True, dtype=">f8")
    with h5py.File(src, "r+") as h5:
        h5.create_group("Header").attrs["note"] = "simulation α"
        h5.attrs["units"] = "nm"
    p = src if version == "1.0" else C.repack(src, tmp_path / "prev", version=version)
    flat = tmp_path / "flat"
    make_sample(flat)
    original = p.read_bytes()
    output = C.combine({(1, "1"): (p, "replica2_chr5"), (1, "2"): flat}, tmp_path / "group")
    assert p.read_bytes() == original
    assert C.catalog(output)[0]["source_trajectory"] == "replica2_chr5"
    assert C.catalog(output)[0]["chain_index"] is None
    with C.open(output, trajectory="replica1_chr1") as reader:
        assert reader.frame_ids == ["t_0", "t_4", "t_123"]
        assert reader.types == ["A1", "B1", "A2"]*3
        assert reader.genomic_positions[0, 0] == 100000001
    assert C.read_frame(output, 0, trajectory="replica1_chr1").tobytes() == data[0].tobytes()
    one = C.extract(output, tmp_path / "single", trajectory="replica1_chr1")
    restored = C.repack(one, tmp_path / "hdf5", version="4.0")
    with h5py.File(restored) as h5:
        assert h5["Header"].attrs["note"] == "simulation α"
        assert h5.attrs["units"] == "nm"
        chromosome = h5["replica1_chr1"]
        assert chromosome.attrs["units"] == "nm"
        assert chromosome["coordinates"][:].tobytes() == data.tobytes()
        np.testing.assert_equal(chromosome["loops"][:], [[1, 5]])
        np.testing.assert_equal(chromosome["time"][:], [1, 22, 50])


def test_sync_validation_is_atomic(tmp_path):
    a = single(tmp_path / "a")
    b = single(tmp_path / "b", ids=(0, 2, 7))
    files = {(1, "X"): a, (1, "Y"): b}
    out = tmp_path / "result"
    with pytest.raises(ValueError, match="Frame IDs"):
        C.combine(files, out)
    assert not out.exists()
    C.combine(files, out, synchronized=False)
    assert np.all(C.read_frame(out, 2, trajectory="replica1_chrY") == 2)
    with pytest.raises(FileExistsError):
        C.combine(files, out)
    with pytest.raises(ValueError, match="trajectory"):
        C.extract(out, tmp_path / "unknown")
    left, right = tmp_path / "left", tmp_path / "right"
    for path in [left, right]:
        make_sample(path)
    with h5py.File(right, "r+") as f:
        f["time"][1] = 21
    with pytest.raises(ValueError, match="Time"):
        C.combine({(2, 2): left, (2, 1): right}, tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()


def test_collisions_missing_sources_and_invalid_inputs(tmp_path):
    a = single(tmp_path / "a")
    b = single(tmp_path / "b")
    out = tmp_path / "result"
    for sources in [{(1, 1): a, (1, "chr01"): b}, {(1, 1): a, (1, 1, "A"): b},
                    {(1, "X", "A"): a, (1, "chrX", "a"): b}, {(1, 1): a, (1, 2): a},
                    {("replica1", 1): a}, {(1, "../bad"): a}, {}, {(1, 1): "https://invalid.example/a"}]:
        with pytest.raises(ValueError):
            C.combine(sources, out)
    with pytest.raises(FileNotFoundError):
        C.combine({1: tmp_path / "run_{index}.cndb"}, out, chromosomes=[1, 2])
    with pytest.raises(ValueError):
        C.combine({1: a}, out, chromosomes=[1])
    with pytest.raises(FileExistsError):
        C.extract(a, a)
    assert not out.exists()


def test_native_assembly_verifies_without_recompression(tmp_path, monkeypatch):
    src = single(tmp_path / "one")
    def do_not_encode(*args):
        pytest.fail("Native coordinates were re-encoded")
    monkeypatch.setattr(binary, "_encode", do_not_encode)
    output = C.combine({(1, "X"): src}, tmp_path / "good")
    assert C.read_frame(output, 7).tobytes() == C.read_frame(src, 7).tobytes()
    with src.open("r+b") as file:
        _, info = archive.read_directory(file.read(32768), src.stat().st_size)
        addr = info["trajectories"]["/"]["offset"] + 9
        file.seek(addr)
        bad = bytes([file.read(1)[0] ^ 1])
        file.seek(addr)
        file.write(bad)
    with pytest.raises(CNDBFormatError, match="checksum"):
        C.combine({(1, "X"): src}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("version", ["5.0", "5.1"])
def test_segmented_unknown_count_and_remote_boundaries(tmp_path, version):
    rng = np.random.default_rng(915)
    path = tmp_path / "varying"
    xyz = np.zeros((130, 4980, 3), dtype="<f4")
    xyz[65] = rng.normal(size=(4980, 3))
    xyz[72:79] = rng.normal(size=(7, 4980, 3))
    with C.writer(path, types=["A1"]*4980, version=version) as out:
        for i, data in enumerate(xyz):
            out.write(2*i, data)
        assert not path.exists()
    with path.open("rb") as source:
        _, index = archive.read_directory(source.read(32768), path.stat().st_size)
    entry = index["trajectories"]["/"]
    segments = entry["segments"]
    assert "slots" not in entry and len(segments) <= 64 and segments[-1][0] == len(xyz)
    maxima = sum(map(max, zip(*(sizes for _, sizes in segments))))
    assert path.stat().st_size < 0.85 * len(xyz) * maxima
    with C.open(path) as reader:
        np.testing.assert_array_equal(reader.xyz(), xyz)
    with _serve_directory(tmp_path) as base:
        for end, _ in segments:
            for row in [end-1, end]:
                if row < len(xyz):
                    values, stats = C.read_frame(base+"/varying", 2*row, start=1190, stop=1400,
                                                  return_stats=True)
                    assert stats["http_requests"] == 2
                    assert values.tobytes() == xyz[row, 1190:1400].tobytes()
    for malformed in ([], [[0, segments[0][1]]], [[len(xyz)-1, segments[0][1]]], [[1, [0]]]):
        with pytest.raises(CNDBFormatError):
            binary.BinarySeries(dict(entry, segments=malformed), None, path.stat().st_size)


def test_large_directory_fetches_only_one_page(tmp_path):
    rng = np.random.default_rng(7193)
    path = tmp_path / "many"
    entries = {}
    with path.open("x+b") as file:
        file.write(bytes(archive.NATIVE_SIZE))
        for i in range(1800):
            writer = binary.TileWriter(1)
            with writer.buffer:
                writer.append(np.full((1, 3), i, dtype="f4"))
                entry = writer.finish(file, [i], "", 1, np.dtype("<f4"))
            entry["tag"] = rng.bytes(28).hex()
            entries[f"replica{i}_chr1"] = entry
        archive.write_directory(file, archive.NATIVE, {"trajectories": entries})
    with path.open("rb") as file:
        _, index = archive.read_directory(file.read(32768), path.stat().st_size)
    assert len(index["pages"]) > 1
    assert len(C.catalog(path)) == len(entries)
    with _serve_directory(tmp_path) as base:
        url = base + "/many"
        assert C.catalog(url) == C.catalog(path)
        for i in [0, 127, 128, 1799]:
            value, stats = C.read_frame(url, i, trajectory=f"replica{i}_chr1", return_stats=True)
            assert stats["http_requests"] == 3
            assert stats["bytes_read"] == 32768 + index["pages"][i//128][1] + 20
            assert np.all(value == i)
        check = detect_structural_file(url)
        assert check.format_version == "5.0" and len(check.trajectories) == 1800
    with path.open("r+b") as file:
        file.seek(index["pages"][0][0])
        file.write(b"broken")
    with pytest.raises(CNDBFormatError, match="checksum"):
        C.read_frame(path, 1, trajectory="replica1_chr1")
    assert np.all(C.read_frame(path, 1799, trajectory="replica1799_chr1") == 1799)


def test_no_hdf5_dependency(tmp_path):
    code = """
import sys
sys.modules["h5py"] = None
from OpenMiChroM import CndbTools as c
import numpy as np
for i in range(2):
    with c.writer(f"test_{i}", types=["B1"]*7, version="5.0") as w:
        w.write(44, np.full((7, 3), i, dtype="f4"))
c.combine({1:"test_{index}"}, "all", chromosomes=[("chr1","A"),("chr1","B")])
assert len(c.catalog("all")) == 2
c.extract("all", "one", trajectory="replica1_chr1_copyB")
assert np.all(c.read_frame("one", 44) == 1)
c.repack("all", "trial", version="5.1")
assert c.catalog("trial") == c.catalog("all")
c.repack("trial", "back", version="5.0")
assert c.catalog("back") == c.catalog("all")
for path in ("trial", "back"):
    assert np.all(c.read_frame(path, 44, trajectory="replica1_chr1_copyB") == 1)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=tmp_path, env=env)


@pytest.mark.parametrize("count", [None, 2])
def test_writer_defaults_to_adaptive_native(tmp_path, count):
    path = tmp_path / "default.cndb"
    xyz = np.array([[1.0, -0.0, 2.0], [np.nan] * 3], dtype="<f8")
    with C.writer(path, types=["A1", "B1"], n_frames=count) as out:
        out.write(1, xyz)
        out.write(7, xyz[::-1])
    with C.open(path) as result:
        assert result.format_version == "5.1"
        assert result.frame_ids == ["1", "7"]
        assert result.types == ["A1", "B1"]
        assert result.xyz().tobytes() == np.stack([xyz, xyz[::-1]]).tobytes()


def test_unknown_count_errors_and_cleanup(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        with C.writer(tmp_path / "empty", types=["A1"], version="5.0"):
            pass
    assert not (tmp_path / "empty").exists()
    with pytest.raises(TypeError, match="n_frames"):
        with C.writer(tmp_path / "missing", types=["A1"], version="4.0"):
            pass
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("mode", ["cndb", "cndb-hdf5", "cndb5"])
def test_actual_reporter_chain_order(tmp_path, mode):
    pytest.importorskip("openmm")
    from OpenMiChroM.CustomReporter import SaveStructure
    from tests.test_indexed_cndb_writer import _FakeState

    order = [(n, copy) for n in range(1, 23) for copy in ("A", "B")] + ["X", "Y"]
    order.reverse()  # The physical chain order need not match the sorted catalog.
    xyz = np.arange(3*46*9, dtype="f4").reshape(46*9, 3)
    reporter = SaveStructure(filePrefix="nucleus", reportInterval=1, mode=mode, folder=str(tmp_path),
                             chains=[(9*i, 9*i + 8, False) for i in range(46)],
                             typeListLetter=np.array([b"A1"] * len(xyz)), indexed=True)
    try:
        for step in range(3):
            reporter.report(None, _FakeState(xyz + step))
    finally:
        reporter.close()
    result = C.combine({1: tmp_path / "nucleus_{index}.cndb"}, tmp_path / "nucleus.cndb",
                       chromosomes=order)
    records = C.catalog(result)
    assert len(records) == 46
    assert records[0]["trajectory"] == "replica1_chr1_copyA"
    assert [r["chain_index"] for r in records] == list(reversed(range(46)))
    for record in records:
        i = record["chain_index"]
        with C.open(result, trajectory=record["trajectory"]) as reader:
            assert reader.types == ["A1"]*9
            assert reader.frame_ids == ["0", "1", "2"]
            np.testing.assert_equal(reader.xyz(frames=[2])[0], xyz[i*9:(i+1)*9] + 2)


def test_chain_template_detects_unlisted_and_missing_copies(tmp_path):
    pattern = tmp_path / "run[1]_{index}.cndb"
    first = single(tmp_path / "run[1]_0.cndb")
    single(tmp_path / "run[1]_2.cndb")
    out = tmp_path / "combined"
    with pytest.raises(ValueError, match="Unexpected chain file"):
        C.combine({1: pattern}, out, chromosomes=["X"])
    with pytest.raises(FileNotFoundError):
        C.combine({1: pattern}, out, chromosomes=["X", "Y", "Z"])
    assert not out.exists()
    C.combine({(1, "X"): first}, out)
    assert len(C.catalog(out)) == 1


def test_declared_coordinate_units_with_one_unknown(tmp_path):
    inputs = {}
    for i, unit in enumerate(("nanometer", None, "nm", "Å"), 1):
        path = tmp_path / f"chain{i}"
        make_sample(path)
        if unit is not None:
            with h5py.File(path, "r+") as src:
                src.create_group("Header").attrs["coordinate_units"] = unit
        inputs[1, i] = C.extract(path, tmp_path / f"native{i}")
    out = tmp_path / "combined"
    with pytest.raises(ValueError, match="coordinate units"):
        C.combine(inputs, out)
    assert not out.exists()
    inputs[2, 1] = inputs.pop((1, 4))
    C.combine(inputs, out)
    assert len(C.catalog(out)) == 4


def test_oversized_descriptor_batches_are_split_by_size(tmp_path, monkeypatch):
    # Exercise the size cap even for a batch with fewer than 128 tracks.
    monkeypatch.setattr(archive, "MAX_CATALOG", 1024)
    tracks = {f"series{i}": {"note": "x"*520} for i in range(4)}
    with (tmp_path / "pages").open("w+b") as f:
        f.write(bytes(archive.NATIVE_SIZE))
        archive.write_directory(f, archive.NATIVE, {"trajectories": tracks})
        size = f.seek(0, 2)
        f.seek(0)

        def read(offset, length):
            f.seek(offset)
            return f.read(length)

        _, catalog = archive.read_directory(f.read(archive.NATIVE_SIZE), size, read)
        assert len(catalog["pages"]) == len(tracks)
        assert dict(catalog["trajectories"]) == tracks
        with pytest.raises(ValueError, match="descriptor exceeds"):
            archive._paged_directory(f, {"trajectories": {"large": {"note": "x"*1024}}})


def test_no_partial_output_if_input_changes(tmp_path, monkeypatch):
    from OpenMiChroM._cndb_stream.assembly import _Track
    path = single(tmp_path / "a")
    original = _Track.verify

    def verify(track, stream, entry):
        original(track, stream, entry)
        stamp = path.stat().st_mtime_ns
        os.utime(path, ns=(stamp, stamp + 2_000_000_000))

    monkeypatch.setattr(_Track, "verify", verify)
    with pytest.raises(CNDBFormatError, match="changed during assembly"):
        C.extract(path, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [path]
