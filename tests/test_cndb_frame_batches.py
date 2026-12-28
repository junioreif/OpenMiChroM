"""Count file reads and HTTP ranges for hybrid and native CNDB batches."""
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream import archive
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
from tests.test_cndbtools_stream import _RangeRequestHandler, _serve_directory


IDS = [4, 12, 18, 75, 83]  # Physically adjacent, but not consecutive labels.


@pytest.fixture
def gets(monkeypatch):
    requests = []
    original = _RangeRequestHandler.do_GET

    def record(handler):
        start, end = handler.headers["Range"].removeprefix("bytes=").split("-")
        requests.append((int(start), int(end) + 1))
        return original(handler)

    monkeypatch.setattr(_RangeRequestHandler, "do_GET", record)
    return requests


@pytest.fixture(params=['5.0', '5.1'])
def remote(tmp_path, gets, request):
    path = tmp_path / "frames.cndb"
    data = np.random.default_rng(24).normal(size=(len(IDS), 4800, 3)).astype("f4")
    data[2] = 0  # Force a shorter slot layout mid-batch.
    with CndbTools.writer(path, types=["A1"] * 4800, n_frames=len(IDS), version=request.param) as out:
        for key, xyz in zip(IDS, data):
            out.write(key, xyz)
    with path.open("rb") as f:
        _, catalog = archive.read_directory(f.read(archive.NATIVE_SIZE), path.stat().st_size)
    entry = catalog["trajectories"]["/"]
    offsets = [entry["offset"]]
    tiles = []
    for end, slots in entry["segments"]:
        while len(tiles) < end:
            tiles.append(slots)
            offsets.append(offsets[-1] + sum(slots))

    with _serve_directory(tmp_path) as base:
        with CndbTools.from_remote(base + "/" + path.name, annotations=False) as reader:
            gets.clear()  # Exclude directory and frame-ID requests.
            yield reader, data, gets, offsets, tiles, path


def check_stats(reader, before, gets, requested):
    after = reader.stream_stats()
    transferred = sum(stop - start for start, stop in gets)
    for key in ("http_requests", "coordinate_range_requests", "range_request_count"):
        assert after[key] - before[key] == len(gets)
    for key in ("bytes_read", "data_bytes_read", "transferred_data_bytes", "transferred_coordinate_bytes"):
        assert after[key] - before[key] == transferred
    for key in ("requested_data_bytes", "requested_coordinate_bytes"):
        assert after[key] - before[key] == requested


def test_adjacent_frames_and_batch_limits(remote, monkeypatch):
    reader, data, gets, offsets, _, _ = remote
    for cap, step in [(None, 5), (1, 1), (2, 2)]:
        before = reader.stream_stats()
        gets.clear()
        np.testing.assert_array_equal(reader.xyz(frames=IDS, batch_frames=cap), data)
        assert gets == [(offsets[i], offsets[min(i + step, len(IDS))]) for i in range(0, len(IDS), step)]
        check_stats(reader, before, gets, data.nbytes)

    limit = max(np.diff(offsets))
    monkeypatch.setattr(archive, "MAX_BATCH_BYTES", int(limit))
    gets.clear()
    np.testing.assert_array_equal(reader.xyz(frames=IDS), data)
    assert len(gets) > 1 and all(stop - start <= limit for start, stop in gets)


def test_out_of_order_and_repeated_frames_do_not_read_gaps(remote):
    reader, data, gets, offsets, _, _ = remote
    rows = [3, 4, 1, 1, 0]
    before = reader.stream_stats()
    result = reader.xyz(frames=[IDS[i] for i in rows])
    np.testing.assert_array_equal(result, data[rows])
    assert all(stop <= offsets[2] or start >= offsets[3] for start, stop in gets)
    check_stats(reader, before, gets, result.nbytes)


def test_sparse_beads_only_read_selected_tiles(remote):
    reader, data, gets, offsets, tiles, _ = remote
    before = reader.stream_stats()
    selection = [2010, 2000, 2010]
    result = reader.xyz(frames=IDS, beadSelection=selection)
    np.testing.assert_array_equal(result, data[:, selection])
    assert gets == [(offset + a, offset + a + b) for offset, (a, b, _) in zip(offsets, tiles)]
    check_stats(reader, before, gets, result.nbytes)


def test_invalid_batch_size_before_coordinate_io(remote):
    reader, _, gets, *_ = remote
    for cap in (True, False, 1.0, 1.5, 0, -1):
        with pytest.raises(ValueError):
            reader.xyz(frames=IDS, batch_frames=cap)
    assert not gets


def test_crc_checked_after_first_frame(remote):
    reader, _, gets, offsets, _, path = remote
    with path.open("r+b") as f:
        f.seek(offsets[2] + 8)  # First payload byte of the third frame.
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 1]))
    with pytest.raises(CNDBFormatError, match="checksum"):
        reader.xyz(frames=IDS)
    assert gets == [(offsets[0], offsets[-1])]


@pytest.mark.parametrize("version", ["4.1", "5.0", "5.1"])
def test_local_frame_batches_are_exact(tmp_path, version, monkeypatch):
    path = tmp_path / "local.cndb"
    xyz = np.random.default_rng(445).normal(size=(5, 91, 3)).astype(">f8")
    xyz[1, 20] = np.nan
    xyz[3, 7, 0] = -0.
    with CndbTools.writer(path, types=["A1"] * 91, n_frames=len(IDS), version=version) as out:
        for key, frame in zip(IDS, xyz):
            out.write(key, frame)
    with CndbTools.open(path) as reader:
        series = reader._stream_backend.traj.series
        original = series.read
        reads = []

        def record(offset, length, **kwargs):
            reads.append((offset, offset + length))
            return original(offset, length, **kwargs)

        monkeypatch.setattr(series, "read", record)
        for rows in ([0, 1, 2, 3, 4], [3, 4, 0, 0, 1]):
            # Use one-frame reads as the oracle for the actual HDF5 chunk addresses.
            frames = [IDS[i] for i in rows]
            kwargs = dict(frames=frames, beadSelection=[20, 7, 20], XYZ=[2, 0])
            reads.clear()
            single = reader.xyz(**kwargs, batch_frames=1)
            assert len(reads) == len(frames)
            original_reads = reads.copy()
            for cap in (None, 2):
                expected, count = [], 0
                for start, end in original_reads:
                    if expected and expected[-1][1] == start and count != cap:
                        expected[-1] = (expected[-1][0], end)
                        count += 1
                    else:
                        expected.append((start, end))
                        count = 1
                before = reader.stream_stats()
                reads.clear()
                actual = reader.xyz(**kwargs, batch_frames=cap)
                assert actual.tobytes() == single.tobytes()
                assert reads == expected
                after = reader.stream_stats()
                assert after["coordinate_range_requests"] - before["coordinate_range_requests"] == len(reads)
                assert after["http_requests"] == after["bytes_read"] == 0
        reads.clear()
        assert reader.xyz(beadSelection=[]).shape == (len(IDS), 0, 3)
        assert not reads


def test_hybrid_remote_batches_and_corrupt_chunk(tmp_path, monkeypatch, gets):
    path = tmp_path / "hybrid.cndb"
    # Keep the third chunk beyond the HDF5 prefix covered by the directory CRC.
    data = np.random.default_rng(317).normal(size=(len(IDS), 1600, 3)).astype("<f4")
    with CndbTools.writer(path, types=["A1"] * 1600, n_frames=len(IDS), version="4.1") as out:
        for key, frame in zip(IDS, data):
            out.write(key, frame)
    with _serve_directory(tmp_path) as base:
        with CndbTools.from_remote(base + "/" + path.name, annotations=False) as reader:
            series = reader._stream_backend.traj.series
            selection = [10, 30, 10]
            before = reader.stream_stats()
            gets.clear()
            result = reader.xyz(frames=IDS, beadSelection=selection)
            np.testing.assert_array_equal(result, data[:, selection])
            assert len(gets) == 1 + np.count_nonzero(
                series.offsets[1:] != series.offsets[:-1] + series.sizes[:-1])
            assert sum(end - start for start, end in gets) == int(series.sizes.sum())
            check_stats(reader, before, gets, result.nbytes)
            with monkeypatch.context() as patch:
                # Even when every individual chunk exceeds the batch budget,
                # each frame is still readable up to the original frame limit.
                patch.setattr(archive, "MAX_BATCH_BYTES", int(series.sizes.min()) - 1)
                gets.clear()
                np.testing.assert_array_equal(reader.xyz(), data)
                assert [end - start for start, end in gets] == series.sizes.tolist()
    with path.open("r+b") as f:
        f.seek(int(series.offsets[2]))
        f.write(b"\x00")
    with CndbTools.open(path) as local, pytest.raises(CNDBFormatError, match="compressed"):
        local.xyz()
