"""Atomic single-trajectory writers with a shared frame validation contract."""
from array import array
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("Frame counts and IDs must be integers.")
    return int(value)


def _coordinate_dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise TypeError("Expected float32 or float64 coordinates.")
    return dtype


class _Frames:
    def __init__(self, group, count, beads, dtype, *, tiles=None, hybrid=False):
        self._group = group
        self._tiles = tiles
        self._hybrid = hybrid
        if tiles is None:
            self._ids = group.create_dataset("frame_ids", (count,), dtype="<i8")
        else:
            self._ids = array("q") if count is None else np.empty(count, dtype="<i8")
        self._shape = (count, beads, 3)
        self._dtype = None if dtype is None else _coordinate_dtype(dtype)
        self._coords = None
        self._previous = -1
        self._row = 0

    def write(self, frame_id, xyz):
        """Append one frame without casting coordinates or renumbering its ID."""
        closed = self._tiles.buffer.closed if self._tiles is not None else not self._group.id.valid
        if closed:
            raise ValueError("Writer is closed.")
        if self._row >= (self._shape[0] or 10_000_000):
            raise ValueError("More frames than n_frames.")
        key = _integer(frame_id)
        if not self._previous < key < 2**63:
            raise ValueError("Expected strictly increasing nonnegative int64 frame IDs.")
        data = np.asarray(xyz)
        if data.shape != self._shape[1:]:
            raise ValueError(f"Expected frame shape {self._shape[1:]}.")
        if self._dtype is None:
            self._dtype = _coordinate_dtype(data.dtype)
        if data.dtype != self._dtype:
            raise TypeError(f"Expected {self._dtype} coordinates, got {data.dtype}.")
        # Allocate the small ID table before the contiguous coordinate volume.
        if self._shape[0] is None:
            self._ids.append(key)
        else:
            self._ids[self._row] = key
        if self._tiles is not None:
            self._tiles.append(data)
        else:
            if self._coords is None:
                options = (dict(chunks=(1, *data.shape), compression="gzip", shuffle=True)
                           if self._hybrid else {})
                self._coords = self._group.create_dataset("coordinates", self._shape,
                                                          dtype=self._dtype, **options)
            self._coords[self._row] = data
        self._previous = key
        self._row += 1


@contextmanager
def writer(output, *, types, n_frames=None, genomic_positions=None, trajectory=None, dtype=None,
           fast_start=False, version="4.0", _report=None, _buffer_limit=64 * 1024**2):
    """Write exactly n_frames via write(id, xyz), publishing on successful exit only.

    Use one float32 or float64 array of shape (len(types), 3) per frame.
    The first frame determines the dtype unless an exact dtype is specified.
    """
    if version not in ("4.0", "4.1", "5.0", "5.1"):
        raise ValueError("Choose version='4.0', '4.1', '5.0' or '5.1'.")
    if fast_start and version != "4.0":
        raise ValueError("fast_start is only for CNDB 4.0.")
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    if n_frames is None and version not in ("5.0", "5.1"):
        raise TypeError("n_frames is required for HDF5 writers.")
    count = None if n_frames is None else _integer(n_frames)
    if count is not None and not 1 <= count <= 10_000_000:
        raise ValueError("Expected 1 to 10,000,000 frames.")
    labels = np.asarray(types)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("Expected a nonempty vector of bead types.")
    if labels.dtype.kind in "UO" and all(isinstance(v, (str, bytes)) for v in labels):
        labels = np.asarray([v.encode("utf-8") if isinstance(v, str) else v for v in labels])
    if labels.dtype.kind not in "Siuf":
        raise TypeError("Expected string or numeric bead types.")
    if genomic_positions is not None:
        positions = np.asarray(genomic_positions)
        if positions.shape != (len(labels), 2) or positions.dtype.kind not in "iu":
            raise ValueError("Expected integer genomic positions of shape (beads, 2).")
    if trajectory is not None:
        if (not isinstance(trajectory, str) or "/" in trajectory or "\x00" in trajectory
                or trajectory in {"", ".", "..", "Header", "_index", "_cndb_offsets", "_cndb_chunks",
                                  "coordinates", "frame_ids", "spatial_position"}):
            raise ValueError("Expected a single, non-reserved trajectory name.")
        catalog = json.dumps([trajectory]).encode("ascii")
        if len(catalog) > 32768:
            raise ValueError("Trajectory name is too long.")
    with TemporaryDirectory(dir=output.parent, prefix=".cndb-") as directory:
        staged = Path(directory) / "trajectory.cndb"
        if version in ("5.0", "5.1"):
            from .binary import TileWriter
            from .archive import ADAPTIVE, NATIVE, NATIVE_SIZE, write_directory
            from .metadata import group as new_group, write_tree
            tiles = TileWriter(len(labels), buffer_limit=_buffer_limit, directory=directory,
                               adaptive=version == "5.1")
            with tiles.buffer, staged.open("x+b") as stream:
                stream.write(bytes(NATIVE_SIZE))
                frames = _Frames(None, count, len(labels), dtype, tiles=tiles)
                yield frames
                if not frames._row:
                    raise ValueError("Expected at least one frame.")
                if count is not None and frames._row != count:
                    raise ValueError(f"Expected {count} frames, received {frames._row}.")
                entry = tiles.finish(stream, frames._ids, "", len(labels), frames._dtype)
                tree = new_group()
                tree["children"]["types"] = {"attrs": {}, "data": labels}
                if genomic_positions is not None:
                    tree["children"]["genomic_position"] = {"attrs": {}, "data": positions}
                if _report is not None:
                    _report(tree, frames._row, frames._dtype)
                write_tree(entry, stream, tree)
                index = {"trajectories": {trajectory or "/": entry}}
                write_tree(index, stream, new_group())
                write_directory(stream, ADAPTIVE if version == "5.1" else NATIVE, index)
            os.link(staged, output)
            return
        import h5py
        from . import fast_start as fast
        hybrid = version == "4.1"
        with h5py.File(staged, "x", userblock_size=fast.SIZE if fast_start or hybrid else None) as root:
            root.attrs.update(format="cndb", format_version=version)
            group = root
            if trajectory is not None:
                root.attrs["_cndb_trajectories"] = np.bytes_(catalog)
                group = root.create_group(trajectory)
            group["types"] = labels
            if genomic_positions is not None:
                group["genomic_position"] = positions
            frames = _Frames(group, count, len(labels), dtype, hybrid=hybrid)
            yield frames
            if frames._row != count:
                raise ValueError(f"Expected {count} frames, received {frames._row}.")
        if fast_start:
            fast.seal(staged)
        if hybrid:
            from .hybrid import seal
            seal(staged)
        os.link(staged, output)
