"""Native CNDB 5.x coordinate blocks. No HDF5 or external codec required."""
from bisect import bisect_right
import struct
from tempfile import SpooledTemporaryFile
import zlib

import numpy as np

from .archive import MAX_FRAME, NATIVE_SIZE, Series, check_span, describe, inflate
from .exceptions import CNDBFormatError

MAX_BEADS = 1600
MAX_BATCH_BYTES = 4 * 1024**2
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
    """Bound padding caused by outliers without keeping an index per frame."""

    def __init__(self, n, *, buffer_limit=64 * 1024**2, directory=None, adaptive=False):
        self.width = _width(n)
        self.adaptive = adaptive
        if adaptive:
            from .adaptive import encode
            self.encode = encode
        else:
            self.encode = _encode
        self.tiles = (n + self.width - 1) // self.width
        self.span = 1
        self.windows = []
        self.buffer = SpooledTemporaryFile(max_size=buffer_limit, dir=directory)
        self.rows = 0

    def append(self, data):
        if self.rows % self.span == 0:
            # Merge neighboring maxima, keeping at most 64 small vectors even
            # when the simulation length is unknown at the first write.
            if len(self.windows) == 64:
                self.windows = [[max(a, b) for a, b in zip(left, right)]
                                for left, right in zip(self.windows[::2], self.windows[1::2])]
                self.span *= 2
            self.windows.append([0] * self.tiles)
        sizes = self.windows[-1]
        for i, begin in enumerate(range(0, len(data), self.width)):
            payload = self.encode(data[begin:begin + self.width])
            sizes[i] = max(sizes[i], len(payload) + _BLOCK.size)
            self.buffer.write(_BLOCK.pack(len(payload), _crc(payload, self.rows, i)))
            self.buffer.write(payload)
        self.rows += 1

    def _segments(self):
        sizes = list(map(max, zip(*self.windows)))
        total = self.rows * sum(sizes)
        segments, used, start = [], 0, 0
        for window in self.windows:
            end = min(start + self.span, self.rows)
            used += (end - start) * sum(window)
            if segments and segments[-1][1] == window:
                segments[-1][0] = end
            else:
                segments.append([end, window])
            start = end
        # Do not penalize ordinary trajectories with a large directory.
        overhead = len(segments) * (16 + 8 * self.tiles)
        if overhead <= 16384 and total - used > max(4096, total * 0.03, 2 * overhead):
            return segments
        return [[self.rows, sizes]]

    def finish(self, output, values, prefix, n, dtype):
        entry = describe(values, prefix, n, dtype)
        if self.adaptive:
            entry["codec"] = "adaptive"
        if self.rows != entry["count"]:
            raise CNDBFormatError("Frame count mismatch.")
        if not entry["step"]:
            payload = zlib.compress(np.asarray(values, dtype="<i8").tobytes())
            check_span(output.tell(), len(payload), output.tell() + len(payload))
            entry["ids"] = [output.tell(), len(payload)]
            output.write(payload)
        segments = self._segments()
        entry["offset"] = output.tell()
        if len(segments) == 1:
            entry["slots"] = segments[0][1]
        else:
            entry["segments"] = segments
        self.buffer.seek(0)
        start = 0
        for end, sizes in segments:
            self._flush(output, end - start, sizes)
            start = end
        return entry

    def _flush(self, output, count, sizes):
        for _ in range(count):
            for length in sizes:
                header = self.buffer.read(_BLOCK.size)
                size, _crc32 = _BLOCK.unpack(header)
                payload = self.buffer.read(size)
                if len(payload) != size:
                    raise CNDBFormatError("Incomplete temporary block.")
                output.write(header + payload + bytes(length - size - _BLOCK.size))


class BinarySeries(Series):
    """Compute byte positions without fetching a per-frame offset table."""

    def __init__(self, entry, read, size):
        super().__init__(entry)
        self.adaptive = "codec" in entry
        if self.adaptive:
            if entry["codec"] != "adaptive":
                raise CNDBFormatError("Unsupported CNDB tile codec.")
            from .adaptive import decode
            self.decode = decode
        else:
            self.decode = _decode
        self.read = read
        self.width = _width(self.n)
        if ("slots" in entry) == ("segments" in entry):
            raise CNDBFormatError("Expected exactly one CNDB slot layout.")
        segments = entry.get("segments", [[self.count, entry.get("slots")]])
        if not isinstance(segments, list) or not 1 <= len(segments) <= 64:
            raise CNDBFormatError("Invalid binary segment count.")
        self.ends, self.parts, self.volume = [], [], 0
        start = 0
        for segment in segments:
            if not isinstance(segment, list) or len(segment) != 2:
                raise CNDBFormatError("Invalid binary segment.")
            end, slots = segment
            if type(end) is not int or not start < end <= self.count:
                raise CNDBFormatError("Invalid binary segment end.")
            bounds = self._bounds(slots)
            self.parts.append((start, self.volume, bounds))
            self.ends.append(end)
            self.volume += (end - start) * bounds[-1]
            start = end
        if start != self.count:
            raise CNDBFormatError("Incomplete binary segment coverage.")
        self.offset = entry.get("offset")
        check_span(self.offset, self.volume, size, limit=size)
        if self.offset < NATIVE_SIZE:
            raise CNDBFormatError("Binary coordinate slots overlap the directory.")
        if not self.step:
            span = entry.get("ids")
            if not isinstance(span, list) or len(span) != 2:
                raise CNDBFormatError("Missing binary frame IDs.")
            self.set_ids(inflate(read(*span), self.count * 8))

    def _bounds(self, slots):
        if not isinstance(slots, list) or len(slots) != (self.n + self.width - 1) // self.width:
            raise CNDBFormatError("Invalid binary tile count.")
        bounds = [0]
        for i, length in enumerate(slots):
            n = min(self.width, self.n - i * self.width)
            if type(length) is not int or not _BLOCK.size < length <= _BLOCK.size + 3*n*self.dtype.itemsize:
                raise CNDBFormatError("Invalid binary tile width.")
            bounds.append(bounds[-1] + length)
        return bounds

    def check_row(self, row):
        self.coordinates(row, None, None, check_only=True)

    def _span(self, row, first, last):
        start_row, base, bounds = self.parts[bisect_right(self.ends, row)]
        offset = self.offset + base + (row - start_row) * bounds[-1] + bounds[first]
        return offset, bounds[last + 1] - bounds[first], bounds

    def batches(self, frames, begin, end, max_frames):
        """Group adjacent slots only. Labels need not be consecutive integers."""
        first, last = begin // self.width, (end - 1) // self.width
        batch, base, length = [], 0, 0
        for key in frames:
            row = self.row(key)
            offset, size, bounds = self._span(row, first, last)
            if batch and (offset != base + length or length + size > MAX_BATCH_BYTES
                          or len(batch) == max_frames):
                yield base, length, batch
                batch, length = [], 0
            if not batch:
                base = offset
            batch.append((row, size, bounds))
            length += size
        if batch:
            yield base, length, batch

    def read_batch(self, offset, length, batch, begin, end):
        # A single large frame still uses the original per-frame size limit.
        limit = MAX_BATCH_BYTES if len(batch) > 1 else MAX_FRAME + len(batch[0][2]) * _BLOCK.size
        packed = memoryview(self.read(offset, length, limit=limit))
        cursor = 0
        for row, size, bounds in batch:
            coords = self._unpack(packed[cursor:cursor + size], row, begin, end, bounds)
            yield coords, size, int(cursor == 0)
            cursor += size

    def coordinates(self, row, start, stop, *, check_only=False):
        begin, end, _ = slice(start, stop).indices(self.n)
        if end <= begin:
            return np.empty((0, 3), dtype=self.dtype)
        first, last = begin // self.width, (end - 1) // self.width
        offset, length, bounds = self._span(row, first, last)
        # All selected slots are adjacent: only one range for a whole frame.
        packed = self.read(offset, length, limit=MAX_FRAME + len(bounds)*_BLOCK.size)
        return self._unpack(packed, row, begin, end, bounds, check_only)

    def _unpack(self, packed, row, begin, end, bounds, check_only=False):
        first, last = begin // self.width, (end - 1) // self.width
        result = None if check_only else np.empty((end - begin, 3), dtype=self.dtype)
        for tile in range(first, last + 1):
            pos = bounds[tile] - bounds[first]
            length, checksum = _BLOCK.unpack_from(packed, pos)
            if length + _BLOCK.size > bounds[tile + 1] - bounds[tile]:
                raise CNDBFormatError("Binary payload exceeds tile size.")
            payload_end = pos + _BLOCK.size + length
            data = bytes(packed[pos + _BLOCK.size:payload_end])
            if any(packed[payload_end:bounds[tile + 1] - bounds[first]]):
                raise CNDBFormatError("Nonzero binary slot padding.")
            if _crc(data, row, tile) != checksum:
                raise CNDBFormatError("Binary coordinate checksum mismatch.")
            left = tile * self.width
            n = min(self.width, self.n - left)
            if check_only and not self.adaptive:
                if not (self.dtype.itemsize - 2) * n * 3 < length <= self.dtype.itemsize * n * 3:
                    raise CNDBFormatError("Invalid binary tile size.")
                continue
            a, b = max(begin, left), min(end, left + n)
            decoded = self.decode(data, n, self.dtype)
            if not check_only:
                result[a - begin:b - begin] = decoded[a - left:b - left]
        return result
