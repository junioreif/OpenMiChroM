"""Round trips through the fast HDF5 map and HDF5-independent binary format."""
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream import archive, binary
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError, FrameNotFoundError, MissingEmbeddedIndex
from OpenMiChroM._cndb_stream.http_file import RangeFile
from OpenMiChroM._structural_io import detect_structural_file
from tests.test_cndb_next import make_sample
from tests.test_cndbtools_stream import _RangeRequestHandler, _serve_directory


def test_adaptive_signature_and_failed_transcode_leave_no_output(tmp_path):
    trial = tmp_path / "trial"
    data = np.arange(249, dtype="<f4").reshape(83, 3)
    data[1::3] = np.nan
    with CndbTools.writer(trial, version="5.1", types=["B1"] * len(data)) as out:
        out.write(3, data)
    blob = trial.read_bytes()
    assert blob.startswith(archive.ADAPTIVE)
    assert CndbTools.read_frame(trial, 3).tobytes() == data.tobytes()
    with pytest.raises(FileExistsError):
        CndbTools.repack(trial, trial, version="5.0")
    assert trial.read_bytes() == blob
    with pytest.raises(CNDBFormatError, match="signature"):
        archive.read_directory(archive.NATIVE + blob[8:archive.NATIVE_SIZE], len(blob))
    _, directory = archive.read_directory(blob[:archive.NATIVE_SIZE], len(blob))
    offset = directory["trajectories"]["/"]["offset"] + 8
    trial.write_bytes(blob[:offset] + bytes([blob[offset] ^ 1]) + blob[offset + 1:])
    with pytest.raises(CNDBFormatError, match="checksum"):
        CndbTools.repack(trial, tmp_path / "broken", version="5.0")
    assert not (tmp_path / "broken").exists()


@pytest.mark.parametrize("version", ["2.1", "3.0", "4.0", "4.1", "5.0", "5.1"])
def test_legacy_cache_hint_does_not_force_object_map(tmp_path, version, monkeypatch):
    path = tmp_path / "file"
    cache = tmp_path / "old.index.json.gz"
    cache.write_bytes(b"unrelated legacy cache")
    xyz = np.arange(18, dtype="f4").reshape(2, 3, 3)
    source = tmp_path / "old.cndb"
    with h5py.File(source, "w") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5["types"] = [b"A1", b"B1", b"B2"]
        h5["6"], h5["12"] = xyz
    CndbTools.repack(source, path, version=version, fast_start=version == "4.0")
    lengths = []
    send_header = _RangeRequestHandler.send_header

    def record(handler, name, value):
        if name == "Content-Length":
            lengths.append(int(value))
        return send_header(handler, name, value)

    monkeypatch.setattr(_RangeRequestHandler, "send_header", record)
    with _serve_directory(tmp_path) as base:
        url = base + "/file"
        with CndbTools().load(url, index_cache_path=cache) as reader:
            assert reader.format_version == version and not reader.stream_index_cache_hit
            assert reader.types == ["A1", "B1", "B2"]
            np.testing.assert_array_equal(reader.xyz(frames=[12]), xyz[1:])
            assert reader.stream_bytes_read == sum(lengths)
            assert reader.stream_stats()["http_requests"] == len(lengths)
        lengths.clear()
        with CndbTools.open(url, index_cache_path=cache, annotations=False,
                            frames=[12], use_index_cache=False) as reader:
            assert reader.frame_ids == ["12"] and not reader.types
            np.testing.assert_array_equal(reader.xyz(), xyz[1:])
            assert reader.stream_bytes_read == sum(lengths)
            assert reader.stream_stats()["http_requests"] == len(lengths)
        with pytest.raises(MissingEmbeddedIndex, match="paged"):
            CndbTools.from_remote(url, strategy="embedded")
        assert cache.read_bytes() == b"unrelated legacy cache"


@pytest.mark.parametrize("version", ["4.1", "5.0", "5.1"])
@pytest.mark.parametrize("nested", [True, False])
def test_legacy_sparse_ids_without_precision_loss(tmp_path, version, nested):
    path = tmp_path / "source.cndb"
    xyz = make_sample(path, nested, ">f8")
    original = path.read_bytes()
    name = "replica2_chr5" if nested else None
    output = CndbTools.repack(path, tmp_path / "extensionless", version=version)
    assert path.read_bytes() == original
    assert h5py.is_hdf5(output) == (version == "4.1")
    if version == "4.1":
        with h5py.File(output) as h5:
            ds = h5[name or "/"]["coordinates"]
            assert ds.chunks == (1, 9, 3) and ds.compression == "gzip" and ds.shuffle
            assert ds[:].tobytes() == xyz.tobytes()
    with _serve_directory(tmp_path) as base:
        for source in [output, base + "/" + output.name]:
            info = detect_structural_file(source)
            assert info.file_type == "cndb" and info.format_version == version
            assert info.detected_hdf5 == (version == "4.1")
            assert info.has_embedded_index and info.direct_streaming_supported
            assert info.frame_count == 3 and info.bead_count == 9
            with CndbTools.open(source, trajectory=name, frames=[123, 0]) as reader:
                assert reader.format_version == version
                assert reader.frame_ids == (["t_0", "t_123"] if nested else ["0", "123"])
                assert reader.types == ["A1", "B1", "A2"] * 3
                assert reader.genomic_positions[0, 0] == 100000001
                np.testing.assert_equal(reader.xyz(frames=[123, 0]), xyz[[2, 0]])
                with pytest.raises(FrameNotFoundError):
                    reader.xyz(frames=[4])
            result = CndbTools.read_frame(source, 0, trajectory=name, start=1, stop=-2)
            assert result.dtype == xyz.dtype and result.tobytes() == xyz[0, 1:-2].tobytes()
            with pytest.raises(FrameNotFoundError):
                CndbTools.read_frame(source, 1, trajectory=name)


@pytest.mark.parametrize("version", ["4.1", "5.0", "5.1"])
@pytest.mark.parametrize("irregular", [True, False])
def test_traffic_and_corruption(tmp_path, version, irregular, monkeypatch):
    rng = np.random.default_rng(4145)
    ids = (4, 18, 57 if irregular else 32)
    data = rng.normal(size=(3, 4980, 3)).astype("f4")
    output = tmp_path / "trajectory.cndb"
    with CndbTools.writer(output, types=["A1"] * 4980, n_frames=3, trajectory="chr1",
                          version=version) as writer:
        for key, frame in zip(ids, data):
            writer.write(key, frame)
    observed = []
    fetch = RangeFile.fetch

    def record(stream, start, stop):
        payload = fetch(stream, start, stop)
        observed.append((start, len(payload)))
        return payload

    monkeypatch.setattr(RangeFile, "fetch", record)
    expected = 3 if version == "4.1" or irregular else 2
    with _serve_directory(tmp_path) as base:
        url = base + "/" + output.name
        xyz, traffic = CndbTools.read_frame(url, ids[-1], return_stats=True)
        assert xyz.tobytes() == data[-1].tobytes()
        assert len(observed) == expected
        assert traffic == dict(http_requests=expected, bytes_read=sum(k for _, k in observed))
        assert observed[0] == (0, 32768)
        last_position, full_size = observed[-1]
        observed.clear()
        with CndbTools.open(url, annotations=False) as reader:
            assert reader.types == [] and reader.genomic_positions is None
            assert len(observed) == expected - 1
            assert reader.stream_index_bytes_read == sum(k for _, k in observed)
            for key, frame in zip(ids, data):
                before = len(observed)
                actual = reader.xyz(frames=[key], beadSelection=range(20, 120))
                assert actual.tobytes() == frame[20:120].tobytes()
                assert len(observed) == before + 1
                if version in ("5.0", "5.1"):
                    assert observed[-1][1] < full_size // 2
            assert not reader.stream_index_cache_hit
            assert reader.stream_metadata_bytes_read == 0
            assert reader.stream_bytes_read == sum(k for _, k in observed)
        with pytest.raises(ValueError, match="closed"):
            reader.xyz()
    with output.open("r+b") as f:
        f.seek(last_position + 17)
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(CNDBFormatError):
        CndbTools.read_frame(output, ids[-1])


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_native_codec_is_bit_exact(dtype):
    rng = np.random.default_rng(5108)
    sample = np.arange(3 * 1728, dtype=dtype).reshape(-1, 3)
    sample[0] = [-0., np.inf, -np.inf]
    sample[1] = np.nan
    # Arbitrary bits cover NaN payloads, subnormals and the raw fallback.
    noise = np.frombuffer(rng.bytes(sample.nbytes), dtype=dtype).reshape(sample.shape)
    for values in [sample, noise, sample[::-1], np.broadcast_to(noise[0], sample.shape)]:
        payload = binary._encode(values)
        assert len(payload) <= values.nbytes
        result = binary._decode(payload, len(values), values.dtype)
        assert result.dtype == values.dtype and result.tobytes() == values.tobytes()


def test_native_can_run_without_hdf5(tmp_path):
    script = """
import sys
sys.modules['h5py'] = None
from OpenMiChroM import CndbTools
from OpenMiChroM._structural_io import detect_structural_file
import numpy as np
xyz = np.arange(300, dtype='f4').reshape(100, 3)
with CndbTools.writer('a', types=['B1']*100, n_frames=2, version='5.0') as out:
    out.write(2, xyz)
    out.write(20, xyz + 10)
assert detect_structural_file('a').format_version == '5.0'
assert CndbTools.read_frame('a', 20).tobytes() == (xyz+10).tobytes()
with CndbTools().load('a') as reader:
    assert reader.Nframes == 2 and reader.types == ['B1']*100
    assert reader.xyz(frames=[2], beadSelection=[7, 3, 2]).tobytes() == xyz[[7, 3, 2]].tobytes()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    subprocess.run([sys.executable, "-B", "-c", script], check=True, cwd=tmp_path, env=env)


@pytest.mark.parametrize("version", ["4.1", "5.0", "5.1"])
def test_atomic_failures_and_header_damage(tmp_path, version):
    dest = tmp_path / "new.cndb"
    options = dict(types=["B1"], n_frames=2, version=version)
    with pytest.raises(ValueError, match="Expected 2 frames"):
        with CndbTools.writer(dest, **options) as out:
            out.write(1, np.zeros((1, 3)))
    assert not dest.exists()
    with pytest.raises(ValueError, match="closed"):
        out.write(2, np.zeros((1, 3)))
    with CndbTools.writer(dest, **options) as out:
        out.write(1, np.zeros((1, 3)))
        out.write(2, np.ones((1, 3)))
    with pytest.raises(FileExistsError):
        with CndbTools.writer(dest, **options):
            pass
    original = dest.read_bytes()
    for changed in (original[:-1], original[:27] + bytes([original[27] ^ 1]) + original[28:]):
        dest.write_bytes(changed)
        with pytest.raises(CNDBFormatError):
            CndbTools.read_frame(dest, 2)


@pytest.mark.parametrize("nested", [False, True])
def test_binary_returns_to_hdf5_with_scientific_metadata(tmp_path, nested):
    src = tmp_path / "a.cndb"
    expected = make_sample(src, nested, ">f4")
    with h5py.File(src, "r+") as h5:
        h5.create_group("Header").attrs.update(author="Ação", title="Δ")
        h5["Header"].attrs["model_numbers"] = np.array([1, 2], dtype="<i8")
        h5["extra"] = np.asarray([0., -0., np.nan], dtype=">f8")
        h5["extra"].attrs["units"] = "nm"
    native = CndbTools.repack(src, tmp_path / "b", version="5.0")
    trial = CndbTools.repack(native, tmp_path / "adaptive", version="5.1")
    compatible = CndbTools.repack(trial, tmp_path / "back", version="5.0")
    restored = CndbTools.repack(compatible, tmp_path / "c", version="4.0")
    with h5py.File(src) as old, h5py.File(restored) as h5:
        assert h5.attrs["format_version"] == "4.0"
        for key in ("author", "title", "model_numbers"):
            np.testing.assert_equal(h5["Header"].attrs[key], old["Header"].attrs[key])
        assert h5["extra"][:].tobytes() == old["extra"][:].tobytes()
        assert h5["extra"].attrs["units"] == "nm"
        a, b = (g["replica2_chr5" if nested else "/"] for g in (old, h5))
        assert b.attrs["units"] == "nm"
        assert b["coordinates"][:].tobytes() == expected.tobytes()
        for key in ("time", "types", "genomic_position", "loops"):
            np.testing.assert_array_equal(a[key][:], b[key][:])
    with CndbTools.open(restored) as reader:
        assert reader.frame_ids == (["t_0", "t_4", "t_123"] if nested else ["0", "4", "123"])


@pytest.mark.parametrize("version", ["4.1", "5.0", "5.1"])
def test_annotation_preserving_exports_and_small_subset(tmp_path, version):
    from tests.test_converters import _write_ndb
    initial = tmp_path / "input.ndb"
    _write_ndb(initial)
    src = CndbTools.ndb_to_cndb(initial, tmp_path / "source.cndb", metadata=True)
    path = CndbTools.repack(src, tmp_path / "archive.cndb", version=version)
    classic = CndbTools.cndb_to_ndb(src, tmp_path / "classic.ndb")
    saved = CndbTools.cndb_to_ndb(path, tmp_path / "back.ndb")
    assert saved.read_text() == classic.read_text()
    section = CndbTools.convert(path, tmp_path / "selection.cndb", frames=[7], start=1, stop=3)
    with h5py.File(src) as old, h5py.File(section) as subset:
        np.testing.assert_equal(subset["7"][:], old["7"][1:3])
        for k in ("_ndb_chain_ids", "_ndb_chain_indices", "_ndb_sigma", "_ndb_genomic_intervals"):
            np.testing.assert_equal(subset[k][:], old[k][1:3])
        np.testing.assert_equal(subset["loops"][:], [[1, 2]])
    with pytest.raises(ValueError, match="max_memory_mb"):
        CndbTools.convert(path, tmp_path / "over.cndb", max_memory_mb=0)
    assert not (tmp_path / "over.cndb").exists()


@pytest.mark.parametrize("version,requests", [("4.1", 1), ("5.0", 2), ("5.1", 2)])
def test_sparse_reads_fetch_a_block_once_and_count_encoded_bytes(tmp_path, version, requests):
    data = np.arange(4980*3, dtype="<f4").reshape(-1, 3)
    path = tmp_path / "compressed.cndb"
    with CndbTools.writer(path, n_frames=1, types=["A1"]*len(data), version=version) as out:
        out.write(11, data)
    with _serve_directory(tmp_path) as base:
        with CndbTools.open(base + "/" + path.name, annotations=False) as reader:
            stats = reader.stream_stats()
            selection = [123, 4970, 0, 4970, 278, 1, 4589]
            actual = reader.xyz(frames=[11], beadSelection=selection)
            np.testing.assert_equal(actual[0], data[selection])
            delta = reader.stream_stats()["http_requests"] - stats["http_requests"]
            assert delta == requests
            before = reader.stream_stats()
            np.testing.assert_equal(reader.xyz(frames=[11])[0], data)
            after = reader.stream_stats()
            wire = after["bytes_read"] - before["bytes_read"]
            assert wire < data.nbytes
            assert wire == after["transferred_data_bytes"] - before["transferred_data_bytes"]
            assert wire == after["data_bytes_read"] - before["data_bytes_read"]


def test_bounded_decompression():
    import zlib
    encoded = zlib.compress(bytes(1_000_000))
    for malformed in (encoded, encoded[:-1], zlib.compress(b"123") * 2):
        with pytest.raises(CNDBFormatError):
            archive.inflate(malformed, 1024)
