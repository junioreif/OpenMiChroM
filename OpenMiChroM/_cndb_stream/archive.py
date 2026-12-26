"""Bounded, self-contained directories for immutable CNDB 4.1 and 5.0 files.

All addresses are absolute byte positions. The directory is readable with
one HTTP range, before deciding whether the file needs an HDF5 reader.
"""
import json
import os
import struct
import zlib

import numpy as np

from .exceptions import CNDBFormatError, FrameNotFoundError

HYBRID = b"CNDB41\r\n"
NATIVE = b"CNDB5\r\n\x1a"
HDF = b"\x89HDF\r\n\x1a\n"
SIZE = 16384
NATIVE_SIZE = 2 * SIZE
HEADER = struct.Struct("<8sQII")
MAX_FRAME = 64 * 1024**2
MAX_PAGE = 64 * 1024**2
MAX_CATALOG = 2 * 1024**2
FLOATS = ("<f4", ">f4", "<f8", ">f8")


def inflate(payload, limit):
    """Reject truncated, concatenated, or oversized DEFLATE streams."""
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(payload, limit + 1)
    except zlib.error as exc:
        raise CNDBFormatError("Invalid compressed data or checksum.") from exc
    if len(raw) > limit or not decoder.eof or decoder.unused_data:
        raise CNDBFormatError("Invalid compressed data length.")
    return raw


def _object(items):
    result = dict(items)
    if len(result) != len(items):
        raise CNDBFormatError("Repeated CNDB field.")
    return result


def unpack(payload, limit=MAX_PAGE):
    try:
        result = json.loads(inflate(payload, limit), object_pairs_hook=_object)
    except (ValueError, RecursionError) as exc:
        raise CNDBFormatError("Invalid archive metadata.") from exc
    if not isinstance(result, dict):
        raise CNDBFormatError("Expected a CNDB mapping.")
    return result


def pack(record, limit=MAX_PAGE):
    raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(raw) > limit:
        raise ValueError("Metadata exceeds the CNDB page limit.")
    return zlib.compress(raw, 6)


def check_span(offset, length, size, limit=MAX_PAGE):
    if (type(offset) is not int or type(length) is not int or offset < SIZE
            or not 0 < length <= limit or offset + length > size):
        raise CNDBFormatError("Invalid CNDB section offset or length.")


def write_directory(stream, magic, catalog):
    payload = pack(catalog, MAX_CATALOG)
    reserved = NATIVE_SIZE if magic == NATIVE else SIZE
    if len(payload) + HEADER.size > reserved:
        raise ValueError("Too many trajectories for the reserved CNDB directory.")
    size = stream.seek(0, 2)
    stream.seek(0)
    if stream.read(reserved) != bytes(reserved):
        raise CNDBFormatError("Cannot replace an occupied directory.")
    root = stream.read(SIZE) if magic == HYBRID else b""
    crc = zlib.crc32(root, zlib.crc32(payload))
    stream.seek(0)
    stream.write(HEADER.pack(magic, size, len(payload), crc))
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
    stream.seek(0)
    if read_directory(stream.read(2 * SIZE), size)[1] != catalog:
        raise CNDBFormatError("CNDB directory failed read-back.")


def read_directory(page, size):
    if len(page) < SIZE:
        raise CNDBFormatError("Truncated CNDB header.")
    magic, recorded, count, crc = HEADER.unpack_from(page)
    reserved = NATIVE_SIZE if magic == NATIVE else SIZE
    if (magic not in (HYBRID, NATIVE) or recorded != size or len(page) < reserved
            or not 0 < count <= reserved - HEADER.size):
        raise CNDBFormatError("Invalid CNDB header or file length.")
    root = page[SIZE:2 * SIZE] if magic == HYBRID else b""
    if magic == HYBRID and not root.startswith(HDF):
        raise CNDBFormatError("Missing HDF5 signature after the hybrid directory.")
    payload = page[HEADER.size:HEADER.size + count]
    if zlib.crc32(root, zlib.crc32(payload)) != crc:
        raise CNDBFormatError("Directory checksum mismatch.")
    if page[HEADER.size + count:reserved].strip(b"\0"):
        raise CNDBFormatError("Unexpected data in reserved directory padding.")
    catalog = unpack(payload, MAX_CATALOG)
    entries = catalog.get("trajectories")
    if not isinstance(entries, dict) or not entries:
        raise CNDBFormatError("Missing trajectories.")
    for name in entries:
        if name == "/" and len(entries) == 1:
            continue
        if name in ("", ".", "..") or "/" in name or "\0" in name:
            raise CNDBFormatError("Invalid trajectory name.")
    return magic, catalog


def describe(values, prefix, n, dtype):
    """Arithmetic IDs need no second lookup. Never renumber sparse frames."""
    values = np.asarray(values, dtype="<i8")
    if (len(values) < 1 or len(values) > 10_000_000 or values[0] < 0
            or np.any(values[1:] <= values[:-1]) or prefix not in ("", "t_")):
        raise CNDBFormatError("Expected increasing nonnegative frame IDs.")
    if not 0 < n * 3 * dtype.itemsize <= MAX_FRAME or dtype.str not in FLOATS:
        raise CNDBFormatError("Expected a float32/64 frame of at most 64 MiB.")
    step = int(values[1] - values[0]) if len(values) > 1 else 1
    if not np.all(np.diff(values) == step):
        step = 0
    return {"first": int(values[0]), "step": step, "count": len(values),
            "prefix": prefix, "beads": n, "dtype": dtype.str}


class Series:
    """Common validation and frame selection, independent of storage."""

    def __init__(self, entry):
        if not isinstance(entry, dict) or entry.get("dtype") not in FLOATS:
            raise CNDBFormatError("Invalid CNDB trajectory.")
        self.dtype = np.dtype(entry["dtype"])
        self.first, self.step = entry.get("first"), entry.get("step")
        self.count, self.n = entry.get("count"), entry.get("beads")
        self.prefix = entry.get("prefix")
        if (not all(type(v) is int for v in (self.first, self.step, self.count, self.n))
                or self.first < 0 or not 0 <= self.step < 2**63 or not 0 < self.count <= 10_000_000
                or self.first + (self.count - 1) * self.step >= 2**63
                or self.prefix not in ("", "t_") or not 0 < self.frame_size <= MAX_FRAME):
            raise CNDBFormatError("Invalid CNDB dimensions or ID range.")
        self.ids = None

    @property
    def frame_size(self):
        return 3 * self.n * self.dtype.itemsize

    def set_ids(self, data):
        if len(data) != 8 * self.count:
            raise CNDBFormatError("Invalid CNDB ID table length.")
        self.ids = np.frombuffer(data, dtype="<i8")
        if self.ids[0] != self.first or np.any(self.ids[1:] <= self.ids[:-1]):
            raise CNDBFormatError("Inconsistent or unsorted frame IDs.")

    def row(self, key):
        label = str(key).removeprefix(self.prefix)
        if (len(label) > 19 or not label.isascii() or not label.isdigit()
                or label != str(int(label))):
            raise FrameNotFoundError("Expected a numeric frame ID.")
        value = int(label)
        if value < 2**63:
            if self.step:
                row, remainder = divmod(value - self.first, self.step)
                if not remainder and 0 <= row < self.count:
                    return row
            else:
                row = int(self.ids.searchsorted(value))
                if row < self.count and self.ids[row] == value:
                    return row
        raise FrameNotFoundError("Frame not present in this trajectory.")

    def keys(self, frames):
        rows = range(self.count) if frames is None else sorted({self.row(key) for key in frames})
        if not rows:
            raise CNDBFormatError("No frames in selection.")
        if self.step:
            return [self.prefix + str(self.first + r * self.step) for r in rows]
        return [self.prefix + str(int(self.ids[r])) for r in rows]
