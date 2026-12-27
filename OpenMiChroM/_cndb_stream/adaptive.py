"""Independent, lossless CNDB 5.1 tiles. Raw bytes have no tag.

Shorter tiles start with 1 (5.0 delta), 2 (byte shuffle + zlib), 3 (packed
delta), or 4 (packed delta with a missing-row bitmap). All bitmaps and packed
fields are least-significant bit first. No floating-point arithmetic is used.
"""
import zlib

import numpy as np

from .archive import FLOATS, inflate
from .exceptions import CNDBFormatError

_LEGACY, _SHUFFLE, _PACKED, _MASKED = 1, 2, 3, 4
# Only these exact triplets can be omitted. Other NaNs remain ordinary words.
_MISSING = {4: 0x7fc00000, 8: 0x7ff8000000000000}


def check_size(length, n, dtype):
    from .binary import MAX_BEADS

    if (np.dtype(dtype).str not in FLOATS or not 1 <= n <= MAX_BEADS
            or not 2 <= length <= n * 3 * np.dtype(dtype).itemsize):
        raise CNDBFormatError("Invalid adaptive tile size.")


def _used_bits(widths, width):
    return (np.arange(width * 8) < np.asarray(widths)[:, None]).ravel()


def _packed(xyz, limit):
    """Remove common trailing zero bits of the modular deltas per axis."""
    w = xyz.dtype.itemsize
    unsigned, signed = np.dtype(f"u{w}"), np.dtype(f"i{w}")
    words = xyz.view(xyz.dtype.str.replace("f", "u")).astype(unsigned, copy=False)
    missing = (words == _MISSING[w]).all(axis=1)
    if missing.any():
        head = bytes([_MASKED]) + np.packbits(missing, bitorder="little").tobytes()
        words = words[~missing]
    else:
        head = bytes([_PACKED])
    # First observed row is absolute. No delta header for zero or one row.
    head += words[:1].astype(f"<u{w}", copy=False).tobytes()
    if len(words) <= 1:
        return head
    delta = np.diff(words, axis=0)
    common = np.bitwise_or.reduce(delta, axis=0).tolist()
    shifts = [(v & -v).bit_length() - 1 if v else 0 for v in common]
    scaled = delta.view(signed) >> np.asarray(shifts, dtype=signed)
    zz = (scaled.view(unsigned) << 1) ^ (scaled >> (w * 8 - 1)).view(unsigned)
    widths = [v.bit_length() for v in zz.max(axis=0).tolist()]
    if len(head) + 6 + (len(zz) * sum(widths) + 7) // 8 >= limit:
        return None
    # Each row stores X, Y, Z in that order without byte alignment.
    raw = zz.astype(f"<u{w}", order="C", copy=False).view("u1").reshape(len(zz), 3 * w)
    bits = np.unpackbits(raw, axis=1, bitorder="little")[:, _used_bits(widths, w)]
    return head + bytes(shifts + widths) + np.packbits(bits, bitorder="little").tobytes()


def encode(xyz):
    from .binary import _encode

    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise CNDBFormatError("Expected a tile of XYZ rows.")
    check_size(xyz.nbytes, len(xyz), xyz.dtype)
    planes = np.ascontiguousarray(xyz).view("u1").reshape(-1, xyz.dtype.itemsize).T
    legacy = bytes([_LEGACY]) + _encode(xyz)
    shuffled = bytes([_SHUFFLE]) + zlib.compress(planes.tobytes())
    best = min(legacy, shuffled, key=len)
    packed = _packed(xyz, min(len(best), xyz.nbytes))
    if packed is not None and len(packed) < len(best):
        best = packed
    return best if len(best) < xyz.nbytes else xyz.tobytes()


def _bits(data, count):
    if len(data) != (count + 7) // 8 or (count % 8 and data[-1] >> (count % 8)):
        raise CNDBFormatError("Invalid packed field length or padding.")
    return np.unpackbits(np.frombuffer(data, "u1"), count=count, bitorder="little")


def _unpack(payload, n, dtype):
    w = dtype.itemsize
    unsigned = np.dtype(f"u{w}")
    pos = 1
    if payload[0] == _MASKED:
        pos += (n + 7) // 8
        missing = _bits(payload[1:pos], n).astype(bool)
        count = n - int(missing.sum())
    else:
        missing, count = None, n
    words = np.empty((count, 3), dtype=unsigned)
    if count:
        if len(payload) < pos + 3 * w:
            raise CNDBFormatError("Truncated packed origin.")
        words[0] = np.frombuffer(payload, f"<u{w}", count=3, offset=pos)
        pos += 3 * w
    if count > 1:
        shifts, widths = list(payload[pos:pos + 3]), list(payload[pos + 3:pos + 6])
        pos += 6
        if len(widths) != 3 or any(s >= 8 * w or s + b > 8 * w for s, b in zip(shifts, widths)):
            raise CNDBFormatError("Invalid packed axis widths.")
        bits = _bits(payload[pos:], (count - 1) * sum(widths))
        fields = np.zeros((count - 1, 3 * w * 8), dtype="u1")
        fields[:, _used_bits(widths, w)] = bits.reshape(count - 1, sum(widths))
        zz = np.packbits(fields, axis=1, bitorder="little").view(f"<u{w}")
        words[1:] = ((zz >> 1) ^ -(zz & 1)) << np.asarray(shifts, dtype=unsigned)
        np.cumsum(words, axis=0, dtype=unsigned, out=words)
    elif len(payload) != pos:
        raise CNDBFormatError("Trailing bytes in packed tile.")
    if missing is not None:
        full = np.full((n, 3), _MISSING[w], dtype=unsigned)
        full[~missing] = words
        words = full
    return words.astype(dtype.str.replace("f", "u"), copy=False).view(dtype)


def decode(payload, n, dtype):
    from .binary import _decode

    dtype = np.dtype(dtype)
    check_size(len(payload), n, dtype)
    size = n * 3 * dtype.itemsize
    if len(payload) == size:
        return np.frombuffer(payload, dtype=dtype).reshape(n, 3)
    if payload[0] == _LEGACY:
        return _decode(payload[1:], n, dtype)
    if payload[0] == _SHUFFLE:
        planes = inflate(payload[1:], size)
        if len(planes) != size:
            raise CNDBFormatError("Truncated adaptive tile.")
        data = np.frombuffer(planes, "u1").reshape(dtype.itemsize, n * 3)
        return data.T.copy().view(dtype).reshape(n, 3)
    if payload[0] in (_PACKED, _MASKED):
        return _unpack(payload, n, dtype)
    raise CNDBFormatError("Unknown adaptive tile codec.")
