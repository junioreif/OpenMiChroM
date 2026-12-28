"""Bounded, self-contained directories for immutable CNDB 4.1 and native 5.x files.

All addresses are absolute byte positions. The directory is readable with
one HTTP range, before deciding whether the file needs an HDF5 reader.
"""
import json
import os
import struct
import zlib
from collections.abc import Mapping
from itertools import islice

import numpy as np

from .exceptions import CNDBFormatError, FrameNotFoundError

HYBRID = b"CNDB41\r\n"
NATIVE = b"CNDB5\r\n\x1a"
HDF = b"\x89HDF\r\n\x1a\n"
SIZE = 16384
ADAPTIVE = b"CNDB51\r\n"
NATIVES = (NATIVE, ADAPTIVE)
ARCHIVES = (HYBRID, *NATIVES)
NATIVE_SIZE = 2 * SIZE
HEADER = struct.Struct("<8sQII")
MAX_FRAME = 64 * 1024**2
MAX_BATCH_BYTES = 4 * 1024**2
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


def _json_bytes(record, limit):
    raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("ascii")
    if len(raw) > limit:
        raise ValueError("Metadata exceeds the CNDB page limit.")
    return raw


def pack(record, limit=MAX_PAGE):
    return zlib.compress(_json_bytes(record, limit), 6)


def check_span(offset, length, size, limit=MAX_PAGE):
    if (type(offset) is not int or type(length) is not int or offset < SIZE
            or not 0 < length <= limit or offset + length > size):
        raise CNDBFormatError("Invalid CNDB section offset or length.")


def _paged_directory(stream, catalog):
    """Retain names in the first range; move only the descriptors to bounded pages."""
    index, pages = {}, []
    entries = iter(catalog["trajectories"].items())
    stream.seek(0, 2)

    def write_batch(items):
        batch = dict(items)
        raw = _json_bytes(batch, MAX_PAGE)
        page = zlib.compress(raw, 6) if len(raw) <= MAX_CATALOG else None
        if page is None or len(page) > MAX_CATALOG:
            if len(items) == 1:
                raise ValueError("Trajectory descriptor exceeds the CNDB page limit.")
            middle = len(items) // 2
            write_batch(items[:middle])
            write_batch(items[middle:])
            return
        index.update(dict.fromkeys(batch, len(pages)))
        pages.append([stream.tell(), len(page), zlib.crc32(page)])
        stream.write(page)

    while items := list(islice(entries, 128)):
        write_batch(items)
    return dict(catalog, trajectories=index, pages=pages)


class _Entries(Mapping):
    """Resolve one page at a time. Listing trajectory names needs no extra HTTP."""

    def __init__(self, index, pages, size, read):
        if not isinstance(pages, list) or not 0 < len(pages) <= len(index):
            raise CNDBFormatError("Invalid CNDB descriptor directory.")
        self.names = [[] for _ in pages]
        for key, i in index.items():
            if type(i) is not int or not 0 <= i < len(pages):
                raise CNDBFormatError("Invalid CNDB page number.")
            self.names[i].append(key)
        end = NATIVE_SIZE
        for keys, span in zip(self.names, pages):
            if not 1 <= len(keys) <= 128 or not isinstance(span, list) or len(span) != 3:
                raise CNDBFormatError("Invalid CNDB descriptor page.")
            offset, length, crc = span
            check_span(offset, length, size, MAX_CATALOG)
            if offset < end or type(crc) is not int or not 0 <= crc < 2**32:
                raise CNDBFormatError("Invalid CNDB descriptor span.")
            end = offset + length
        self.index, self.pages, self.read = index, pages, read
        self.cached = {}

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self.index)

    def __getitem__(self, key):
        i = self.index[key]
        if key not in self.cached:
            offset, length, crc = self.pages[i]
            data = self.read(offset, length)
            if zlib.crc32(data) != crc:
                raise CNDBFormatError("CNDB descriptor checksum mismatch.")
            page = unpack(data, MAX_CATALOG)
            if list(page) != self.names[i]:
                raise CNDBFormatError("Unexpected CNDB descriptor names.")
            self.cached = page
        return self.cached[key]


def write_directory(stream, magic, catalog):
    if magic == ADAPTIVE:
        catalog = dict(catalog, version="5.1")
    raw = _json_bytes(catalog, MAX_PAGE if magic in NATIVES else MAX_CATALOG)
    payload = zlib.compress(raw, 6)
    if magic in NATIVES and (len(payload) + HEADER.size > NATIVE_SIZE or len(raw) > MAX_CATALOG):
        catalog = _paged_directory(stream, catalog)
        payload = pack(catalog, MAX_CATALOG)
    reserved = NATIVE_SIZE if magic in NATIVES else SIZE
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
    for offset, length, expected in catalog.get("pages", []):
        stream.seek(offset)
        if zlib.crc32(stream.read(length)) != expected:
            raise CNDBFormatError("CNDB descriptor page failed read-back.")


def read_directory(page, size, read=None):
    if len(page) < SIZE:
        raise CNDBFormatError("Truncated CNDB header.")
    magic, recorded, count, crc = HEADER.unpack_from(page)
    reserved = NATIVE_SIZE if magic in NATIVES else SIZE
    if (magic not in ARCHIVES or recorded != size or len(page) < reserved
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
    if (magic == ADAPTIVE and catalog.get("version") != "5.1"
            or magic != ADAPTIVE and "version" in catalog):
        raise CNDBFormatError("CNDB signature and directory version disagree.")
    entries = catalog.get("trajectories")
    if not isinstance(entries, dict) or not entries:
        raise CNDBFormatError("Missing trajectories.")
    for name in entries:
        if name == "/" and len(entries) == 1:
            continue
        if name in ("", ".", "..") or "/" in name or "\0" in name:
            raise CNDBFormatError("Invalid trajectory name.")
    if "pages" in catalog:
        if magic not in NATIVES:
            raise CNDBFormatError("Only CNDB 5 supports descriptor pages.")
        if read is not None:
            catalog["trajectories"] = _Entries(entries, catalog["pages"], size, read)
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

    def batches(self, frames, begin, end, max_frames):
        """Group physically adjacent CNDB chunks or tile ranges in request order."""
        batch, base, length = [], 0, 0
        for key in frames:
            row = self.row(key)
            offset, size, bounds = self._batch_span(row, begin, end)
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
        # A single large frame still uses its original format-specific limit.
        if len(batch) == 1:
            row, size, _ = batch[0]
            yield self.coordinates(row, begin, end), size, 1
            return
        packed = memoryview(self.read(offset, length, limit=MAX_BATCH_BYTES))
        cursor = 0
        for row, size, bounds in batch:
            coords = self._unpack(packed[cursor:cursor + size], row, begin, end, bounds)
            yield coords, size, int(cursor == 0)
            cursor += size
