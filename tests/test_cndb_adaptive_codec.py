"""Tile-level CNDB 5.1 invariants, independent of the archive writer."""
import zlib

import numpy as np
import pytest

from OpenMiChroM._cndb_stream import adaptive, binary
from OpenMiChroM._cndb_stream.exceptions import CNDBFormatError


def round_trip(xyz):
    before = xyz.tobytes()
    payload = adaptive.encode(xyz)
    assert isinstance(payload, bytes) and len(payload) <= len(before)
    actual = adaptive.decode(payload, len(xyz), xyz.dtype)
    assert actual.shape == xyz.shape and actual.dtype == xyz.dtype
    assert actual.tobytes() == before == xyz.tobytes()
    return payload


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_arbitrary_bits_and_sparse_traces(dtype):
    rng = np.random.default_rng(1285)
    w = np.dtype(dtype).itemsize
    # Use genuine float64 values, not float32 promoted to double precision.
    trace = rng.normal(size=(binary.MAX_BEADS, 3)).cumsum(axis=0).astype(dtype)
    noise = np.frombuffer(rng.bytes(trace.nbytes), dtype=dtype).reshape(trace.shape)
    sparse = rng.integers(10000, 11000, (83, 3)).astype(dtype)
    sparse[1::3] = np.nan
    assert round_trip(sparse)[0] == 4
    observed = sparse[::3]
    assert round_trip(observed)[0] == 3
    for x in (trace, noise, sparse[::-1], np.broadcast_to(trace[1], (83, 3))):
        round_trip(x)
        round_trip(x[:1])
        round_trip(x[:2])
    assert round_trip(noise) == noise.tobytes()
    # The bitmap must omit only the canonical positive quiet NaN triplets.
    special = np.full((83, 3), np.nan, dtype=dtype)
    bits = special.view(dtype.replace("f", "u"))
    inf = 0x7f800000 if w == 4 else 0x7ff0000000000000
    sign = 1 << (8 * w - 1)
    bits[3] = [inf + 1, sign | (inf + 17), inf + 2]  # distinct NaN payloads
    bits[6] = [sign, 0, sign | inf]
    bits[10] = [1, inf, 0]
    bits[25] = [0, sign, inf + 1]
    round_trip(special)
    # Also check masking directly when plain shuffle happened to be smaller.
    packed = adaptive._packed(special, special.nbytes)
    assert packed[0] == 4
    assert adaptive.decode(packed, len(special), dtype).tobytes() == special.tobytes()
    for rows in (1, 2, 3, 4, 7):
        round_trip(special[:rows])


def test_tag_is_included_in_fallback_decision(monkeypatch):
    xyz = np.frombuffer(bytes(range(12)), dtype="f4").reshape(1, 3)
    monkeypatch.setattr(binary, "_encode", lambda data: bytes(data.nbytes - 1))
    assert round_trip(xyz) == xyz.tobytes()


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_masked_delta_layout_and_unequal_axis_widths(dtype):
    # First row is absolute, second missing, last deltas (+8, -4, 0) in
    # integer word space. The 3-bit packed row is X=2, Y=1, Z absent.
    w = np.dtype(dtype).itemsize
    payload = bytes([4, 2]) + bytes(3 * w) + bytes([3, 2, 0, 2, 1, 0, 6])
    result = adaptive.decode(payload, 3, dtype)
    assert np.isnan(result[1]).all()
    assert result.view(dtype.replace("f", "u"))[2].tolist() == [8, (1 << (8 * w)) - 4, 0]
    for malformed in (payload[:-1], payload + b"\0", payload[:-1] + b"\x86",
                      b"\x04\x82" + payload[2:], payload[:-7] + b"\xff" + payload[-6:]):
        with pytest.raises(CNDBFormatError):
            adaptive.decode(malformed, 3, dtype)


def test_tagged_streams_require_exact_lengths():
    n = 80
    xyz = np.zeros((n, 3), dtype="<f4")
    v5 = bytes([1]) + binary._encode(xyz)
    shuffled = bytes([2]) + zlib.compress(xyz.tobytes())
    for good in (v5, shuffled):
        assert adaptive.decode(good, n, xyz.dtype).tobytes() == xyz.tobytes()
        for bad in (good[:-1], good + b"\0", good + zlib.compress(b"extra")):
            with pytest.raises(CNDBFormatError):
                adaptive.decode(bad, n, xyz.dtype)
    for size in (xyz.nbytes - 1, xyz.nbytes + 1, 1_000_000):
        with pytest.raises(CNDBFormatError):
            adaptive.decode(bytes([2]) + zlib.compress(bytes(size)), n, xyz.dtype)
    for bad in (b"", b"\x01", b"\x00\x01", b"\x03\0", b"\x04\xff", bytes(xyz.nbytes + 1)):
        with pytest.raises(CNDBFormatError):
            adaptive.decode(bad, n, xyz.dtype)
    for count in (0, -1, binary.MAX_BEADS + 1):
        with pytest.raises(CNDBFormatError):
            adaptive.decode(shuffled, count, xyz.dtype)
