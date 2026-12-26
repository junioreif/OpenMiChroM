"""Native CNDB 5.0 coordinate blocks. No HDF5 or external codec required."""
import struct
from tempfile import SpooledTemporaryFile
import zlib

import numpy as np

from .archive import MAX_FRAME, NATIVE_SIZE, Series, check_span, describe, inflate
from .exceptions import CNDBFormatError

MAX_BEADS = 1600
_BLOCK = struct.Struct("<II")  # payload bytes, CRC32 bound to frame and tile


def _width(n):
    # Balance the last tile so that it isn't an expensive one-bead tail.
    count = (n + MAX_BEADS - 1) // MAX_BEADS
    return (n + count - 1) // count


def _encode(xyz):
    """Delta-code the *bit patterns* along each spatial axis, not the floats.

    Modular subtraction, zigzag and byte shuffling are reversible even for
    signed zero, non-finite data and distinct NaN payloads. No temporal state.
    """
    width = xyz.dtype.itemsize
    uint = np.dtype(f"u{width}")
    words = xyz.view(xyz.dtype.str.replace("f", "u")).astype(uint, order="C", copy=True)
    words[1:] -= words[:-1]
    sign = (words.view(f"i{width}") >> (width * 8 - 1)).view(uint)
    words = (words << 1) ^ sign
    planes = words.astype(f"<u{width}", copy=False).view("u1").reshape(-1, width).T.copy()
    # Low mantissa bytes are effectively incompressible in simulation data.
    coded = planes[:-2].tobytes() + zlib.compress(planes[-2:].tobytes())
    return coded if len(coded) < xyz.nbytes else xyz.tobytes()


def _decode(payload, n, dtype):
    width = dtype.itemsize
    elements = n * 3
    if len(payload) == width * elements:
        return np.frombuffer(payload, dtype=dtype).reshape(n, 3)
    cut = (width - 2) * elements
    if not cut < len(payload) < width * elements:
        raise CNDBFormatError("Invalid binary tile size.")
    upper = inflate(payload[cut:], 2 * elements)
    if len(upper) != 2 * elements:
        raise CNDBFormatError("Truncated binary tile.")
    planes = np.frombuffer(payload[:cut] + upper, "u1").reshape(width, elements)
    words = planes.T.copy().view(f"<u{width}").reshape(n, 3)
    words = (words >> 1) ^ -(words & 1)
    restored = np.cumsum(words, axis=0, dtype=f"u{width}")
    return restored.astype(dtype.str.replace("f", "u"), copy=False).view(dtype)


def _crc(payload, row, tile):
    return zlib.crc32(payload, zlib.crc32(_BLOCK.pack(row, tile)))


class TileWriter:
    """Buffer one trajectory, then lay out equal-stride independently readable slots."""

    def __init__(self, n):
        self.width = _width(n)
        self.sizes = [0] * ((n + self.width - 1) // self.width)
        self.buffer = SpooledTemporaryFile(max_size=64 * 1024**2)
        self.rows = 0

    def append(self, data):
        for i, begin in enumerate(range(0, len(data), self.width)):
            payload = _encode(data[begin:begin + self.width])
            self.sizes[i] = max(self.sizes[i], len(payload) + _BLOCK.size)
            self.buffer.write(_BLOCK.pack(len(payload), _crc(payload, self.rows, i)))
            self.buffer.write(payload)
        self.rows += 1

    def finish(self, output, values, prefix, n, dtype):
        entry = describe(values, prefix, n, dtype)
        if self.rows != entry["count"]:
            raise CNDBFormatError("Frame count mismatch.")
        if not entry["step"]:
            payload = zlib.compress(np.asarray(values, dtype="<i8").tobytes())
            check_span(output.tell(), len(payload), output.tell() + len(payload))
            entry["ids"] = [output.tell(), len(payload)]
            output.write(payload)
        entry.update(offset=output.tell(), slots=self.sizes)
        self.buffer.seek(0)
        for _ in range(self.rows):
            for length in self.sizes:
                header = self.buffer.read(_BLOCK.size)
                size, _crc32 = _BLOCK.unpack(header)
                payload = self.buffer.read(size)
                if len(payload) != size:
                    raise CNDBFormatError("Incomplete temporary block.")
                output.write(header + payload + bytes(length - size - _BLOCK.size))
        return entry


class BinarySeries(Series):
    """Compute byte positions without fetching a per-frame offset table."""

    def __init__(self, entry, read, size):
        super().__init__(entry)
        self.read = read
        self.width = _width(self.n)
        slots = entry.get("slots")
        if not isinstance(slots, list) or len(slots) != (self.n + self.width - 1) // self.width:
            raise CNDBFormatError("Invalid binary tile count.")
        self.bounds = [0]
        for i, length in enumerate(slots):
            n = min(self.width, self.n - i * self.width)
            if type(length) is not int or not _BLOCK.size < length <= _BLOCK.size + 3*n*self.dtype.itemsize:
                raise CNDBFormatError("Invalid binary tile width.")
            self.bounds.append(self.bounds[-1] + length)
        self.stride = self.bounds[-1]
        self.offset = entry.get("offset")
        check_span(self.offset, self.stride * self.count, size, limit=size)
        if self.offset < NATIVE_SIZE:
            raise CNDBFormatError("Binary coordinate slots overlap the directory.")
        if not self.step:
            span = entry.get("ids")
            if not isinstance(span, list) or len(span) != 2:
                raise CNDBFormatError("Missing binary frame IDs.")
            self.set_ids(inflate(read(*span), self.count * 8))

    def coordinates(self, row, start, stop):
        begin, end, _ = slice(start, stop).indices(self.n)
        if end <= begin:
            return np.empty((0, 3), dtype=self.dtype)
        first, last = begin // self.width, (end - 1) // self.width
        offset = self.offset + row * self.stride + self.bounds[first]
        length = self.bounds[last + 1] - self.bounds[first]
        # All selected slots are adjacent: only one range for a whole frame.
        packed = self.read(offset, length, limit=MAX_FRAME + len(self.bounds)*_BLOCK.size)
        result = np.empty((end - begin, 3), dtype=self.dtype)
        for tile in range(first, last + 1):
            pos = self.bounds[tile] - self.bounds[first]
            length, checksum = _BLOCK.unpack_from(packed, pos)
            if length + _BLOCK.size > self.bounds[tile + 1] - self.bounds[tile]:
                raise CNDBFormatError("Binary payload exceeds tile size.")
            payload_end = pos + _BLOCK.size + length
            data = packed[pos + _BLOCK.size:payload_end]
            if any(packed[payload_end:self.bounds[tile + 1] - self.bounds[first]]):
                raise CNDBFormatError("Nonzero binary slot padding.")
            if _crc(data, row, tile) != checksum:
                raise CNDBFormatError("Binary coordinate checksum mismatch.")
            left = tile * self.width
            n = min(self.width, self.n - left)
            a, b = max(begin, left), min(end, left + n)
            result[a - begin:b - begin] = _decode(data, n, self.dtype)[a - left:b - left]
        return result
