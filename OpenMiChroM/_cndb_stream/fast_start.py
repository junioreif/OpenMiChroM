"""Optional fast-start directory for immutable, regularly sampled CNDB 4 archives.

The reserved HDF5 user block is 16 KiB. Only the coordinates-only HTTP path
needs this directory; complete reads use the ordinary HDF5 datasets. A copy
made with a general HDF5 editor must be resealed before it is redistributed.
"""
import json
import os
import struct
import zlib

import h5py
import numpy as np

from .exceptions import CNDBFormatError, FrameNotFoundError
from .layout import Layout, format_info, trajectory_names

MAGIC = b"CNDB4S\r\n"
SIZE = 16384
_HEADER = struct.Struct("<8sQII")
_LIMIT = 1024 * 1024


def _descriptor(layout):
    labels = layout.ids
    prefix = "t_" if labels[0].startswith("t_") else ""
    first = int(labels[0].removeprefix(prefix))
    step = int(labels[1].removeprefix(prefix)) - first if len(labels) > 1 else 1
    if any(label != prefix + str(first + i * step) for i, label in enumerate(labels)):
        raise ValueError("Fast start requires evenly spaced frame IDs. Use fast_start=False.")
    return [first, step, len(labels), prefix, layout.n, layout.dtype.str, layout.cube.id.get_offset()]


def seal(path):
    """Populate the reserved block of a closed, not-yet-published HDF5 file."""
    with h5py.File(path, "r") as h5:
        if h5.userblock_size != SIZE or format_info(h5)["cndb_format_version"] != "4.0":
            raise CNDBFormatError("Expected a reserved user block in CNDB 4.0.")
        names = trajectory_names(h5, True) or ["/"]
        entries = {name: _descriptor(Layout(h5[name], True)) for name in names}
    data = json.dumps(entries, separators=(",", ":")).encode("ascii")
    payload = zlib.compress(data, 9)
    if len(data) > _LIMIT or len(payload) > SIZE - _HEADER.size:
        raise ValueError("Too many trajectories for fast start. Use fast_start=False.")
    size = path.stat().st_size
    with path.open("r+b") as output:
        reserved, root = output.read(SIZE), output.read(SIZE)
        if any(reserved) or not root.startswith(b"\x89HDF\r\n\x1a\n"):
            raise CNDBFormatError("Cannot overwrite an occupied HDF5 user block.")
        crc = zlib.crc32(root, zlib.crc32(payload))
        header = _HEADER.pack(MAGIC, size, len(payload), crc) + payload
        output.seek(0)
        output.write(header)
        output.flush()
        os.fsync(output.fileno())
        output.seek(0)
        if _decode(output.read(2*SIZE), size) != entries:
            raise CNDBFormatError("Could not verify the fast-start directory.")


def _decode(page, size):
    if page[SIZE:SIZE + 8] != b"\x89HDF\r\n\x1a\n":
        raise CNDBFormatError("Missing HDF5 signature after CNDB directory.")
    magic, recorded, count, crc = _HEADER.unpack_from(page)
    if magic != MAGIC or recorded != size or not 0 < count <= SIZE - _HEADER.size:
        raise CNDBFormatError("Invalid fast-start header or incorrect file size.")
    payload = page[_HEADER.size:_HEADER.size + count]
    if zlib.crc32(page[SIZE:2*SIZE], zlib.crc32(payload)) != crc:
        raise CNDBFormatError("Fast-start directory checksum mismatch.")
    try:
        decoder = zlib.decompressobj()
        data = decoder.decompress(payload, _LIMIT + 1)
        if len(data) > _LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError
        entries = json.loads(data)
    except (ValueError, zlib.error, RecursionError) as exc:
        raise CNDBFormatError("Invalid compressed CNDB directory.") from exc
    if not isinstance(entries, dict) or not entries:
        raise CNDBFormatError("Missing trajectory directory.")
    return entries


def locate(stream, trajectory, frame):
    """Resolve one known frame ID using only the initial HTTP response."""
    entries = _decode(stream.pages[0], stream.size)
    if trajectory is None and len(entries) == 1:
        trajectory = next(iter(entries))
    if trajectory not in entries:
        raise ValueError("Specify a trajectory present in this CNDB file.")
    row = entries[trajectory]
    if not isinstance(row, list) or len(row) != 7:
        raise CNDBFormatError("Invalid fast-start trajectory.")
    first, step, count, prefix, n, dtype, offset = row
    if (not all(type(v) is int for v in (first, step, count, n, offset))
            or first < 0 or step <= 0 or not 0 < count <= 10_000_000
            or first + (count - 1) * step >= 2**63 or n <= 0 or offset < SIZE
            or prefix not in ("", "t_") or dtype not in ("<f4", ">f4", "<f8", ">f8")):
        raise CNDBFormatError("Invalid fast-start trajectory fields.")
    dtype = np.dtype(dtype)
    stride = n * 3 * dtype.itemsize
    if offset + count * stride > stream.size:
        raise CNDBFormatError("Coordinate volume exceeds file size.")
    label = str(frame).removeprefix(prefix)
    if not label.isascii() or not label.isdigit() or len(label) > 19 or label != str(int(label)):
        raise FrameNotFoundError("Invalid frame ID.")
    index, remainder = divmod(int(label) - first, step)
    if remainder or not 0 <= index < count:
        raise FrameNotFoundError("Frame not present in this trajectory.")
    return offset + index * stride, n, dtype
