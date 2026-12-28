"""CNDB 4.1: standard HDF5 shuffled gzip chunks with a byte-range map."""
import zlib

import numpy as np

from .archive import HYBRID, SIZE, MAX_FRAME, MAX_PAGE, Series, describe, inflate, write_directory
from .exceptions import CNDBFormatError

TABLE = "_cndb_chunks"


def _address_bias(cube, file):
    """HDF5 releases differ on whether a chunk offset includes the user block."""
    key = (0, 0, 0)
    address = cube.id.get_chunk_info_by_coord(key).byte_offset
    if address is None:
        raise CNDBFormatError("Missing HDF5 coordinate chunk.")
    _, raw = cube.id.read_direct_chunk(key)
    for bias in (0, SIZE):
        file.seek(address + bias)
        if file.read(len(raw)) == raw:
            return bias
    raise CNDBFormatError("Could not verify the physical HDF5 chunk position.")


def _encode_table(cube, file, values, regular):
    bias = _address_bias(cube, file)
    offsets = np.empty(len(values), dtype="<u8")
    sizes = np.empty(len(values), dtype="<u4")
    for i in range(len(values)):
        info = cube.id.get_chunk_info_by_coord((i, 0, 0))
        if info.filter_mask or info.byte_offset is None or not 0 < info.size <= MAX_FRAME + 65536:
            raise CNDBFormatError("Expected one allocated, filtered chunk per frame.")
        offsets[i] = info.byte_offset + bias
        sizes[i] = info.size
    # Gaps between chunks are usually zero. Keep all 64 address bits.
    offsets[1:] -= offsets[:-1] + sizes[:-1]
    labels = b"" if regular else values.tobytes()
    gaps = offsets.view("u1").reshape(-1, 8).T.tobytes()
    lengths = sizes.view("u1").reshape(-1, 4).T.tobytes()
    payload = zlib.compress(labels + gaps + lengths)
    if len(payload) > MAX_PAGE:
        raise ValueError("Trajectory index exceeds the hybrid CNDB page limit.")
    return payload


def seal(path):
    """Add the per-trajectory maps before publishing a closed HDF5 copy."""
    import h5py
    from .layout import Layout, format_info, trajectory_names

    entries = {}
    with h5py.File(path, "r+") as h5, path.open("rb") as file:
        if h5.userblock_size != SIZE or format_info(h5)["cndb_format_version"] != "4.1":
            raise CNDBFormatError("Expected CNDB 4.1 with a reserved directory.")
        for name in trajectory_names(h5, True) or ["/"]:
            group = h5[name]
            view = Layout(group, True)
            prefix = "t_" if view.ids[0].startswith("t_") else ""
            values = np.asarray(group["frame_ids"][:], dtype="<i8")
            entry = describe(values, prefix, view.n, view.dtype)
            payload = _encode_table(view.cube, file, values, entry["step"])
            table = group.create_dataset(TABLE, data=np.frombuffer(payload, dtype="u1"))
            entry["index"] = [table.id.get_offset(), len(payload)]
            entries[name] = entry
    with path.open("r+b") as file:
        write_directory(file, HYBRID, {"trajectories": entries})


class HybridSeries(Series):
    """Read HDF5 chunks directly over HTTP, without walking the HDF5 B-tree."""

    def __init__(self, entry, read, size):
        super().__init__(entry)
        self.read = read
        span = entry.get("index")
        if not isinstance(span, list) or len(span) != 2:
            raise CNDBFormatError("Missing CNDB chunk map.")
        prefix = 0 if self.step else self.count * 8
        expected = prefix + self.count * 12
        raw = inflate(read(*span), expected)
        if len(raw) != expected:
            raise CNDBFormatError("Wrong CNDB chunk map length.")
        if prefix:
            self.set_ids(raw[:prefix])
        fields = np.frombuffer(raw, "u1", offset=prefix).reshape(12, -1)
        self.sizes = fields[8:].T.copy().view("<u4").ravel()
        gaps = fields[:8].T.copy().view("<u8").ravel()
        gaps[1:] += self.sizes[:-1]
        self.offsets = np.cumsum(gaps, dtype=np.uint64)
        if (np.any(self.sizes == 0) or np.any(self.sizes > self.frame_size + 65536)
                or np.any(self.offsets < SIZE) or np.any(self.offsets > size)
                or np.any(self.sizes > size - self.offsets)):
            raise CNDBFormatError("Invalid physical chunk position.")

    def _batch_span(self, row, begin, end):
        # HDF5 stores one compressed chunk per frame, even for bead subsets.
        return int(self.offsets[row]), int(self.sizes[row]), None

    def coordinates(self, row, start, stop):
        begin, end, _ = slice(start, stop).indices(self.n)
        if begin >= end:
            return np.empty((0, 3), dtype=self.dtype)
        payload = self.read(int(self.offsets[row]), int(self.sizes[row]), limit=MAX_FRAME + 65536)
        return self._unpack(payload, row, begin, end, None)

    def _unpack(self, payload, row, begin, end, bounds):
        # Undo the HDF5 filter pipeline in reverse order (gzip, then shuffle).
        raw = inflate(payload, self.frame_size)
        if len(raw) != self.frame_size:
            raise CNDBFormatError("Incorrect CNDB chunk size.")
        planes = np.frombuffer(raw, "u1").reshape(self.dtype.itemsize, -1)
        return planes[:, begin*3:end*3].T.copy().view(self.dtype).reshape(-1, 3)
