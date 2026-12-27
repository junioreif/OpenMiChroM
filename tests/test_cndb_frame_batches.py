"""Count actual HTTP ranges for native CNDB frame batches."""
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream import archive, binary
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError
from tests.test_cndbtools_stream import _RangeRequestHandler, _serve_directory


IDS = [4, 12, 18, 75, 83]  # Physically adjacent, but not consecutive labels.


@pytest.fixture(params=['5.0', '5.1'])
def remote(tmp_path, monkeypatch, request):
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

    gets = []
    original = _RangeRequestHandler.do_GET

    def record(handler):
        start, end = handler.headers["Range"].removeprefix("bytes=").split("-")
        gets.append((int(start), int(end) + 1))
        return original(handler)

    monkeypatch.setattr(_RangeRequestHandler, "do_GET", record)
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
    monkeypatch.setattr(binary, "MAX_BATCH_BYTES", int(limit))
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
