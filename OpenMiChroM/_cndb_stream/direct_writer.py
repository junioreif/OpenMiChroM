"""Single-trajectory CNDB 4.0 writer with contiguous, fixed-size datasets."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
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
    def __init__(self, group, count, beads, dtype):
        self._group = group
        self._ids = group.create_dataset("frame_ids", (count,), dtype="<i8")
        self._shape = (count, beads, 3)
        self._dtype = None if dtype is None else _coordinate_dtype(dtype)
        self._coords = None
        self._previous = -1
        self._row = 0

    def write(self, frame_id, xyz):
        """Append one frame without casting coordinates or renumbering its ID."""
        if not self._group.id.valid:
            raise ValueError("Writer is closed.")
        if self._row >= self._shape[0]:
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
        self._ids[self._row] = key
        if self._coords is None:
            self._coords = self._group.create_dataset("coordinates", self._shape, dtype=self._dtype)
        self._coords[self._row] = data
        self._previous = key
        self._row += 1


@contextmanager
def writer(output, *, types, n_frames, genomic_positions=None, trajectory=None, dtype=None, fast_start=False):
    """Write exactly n_frames via write(id, xyz), publishing on successful exit only.

    Use one float32 or float64 array of shape (len(types), 3) per frame.
    The first frame determines the dtype unless an exact dtype is specified.
    """
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    count = _integer(n_frames)
    if not 1 <= count <= 10_000_000:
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
    with TemporaryDirectory(dir=output.parent, prefix=".cndb-") as directory:
        staged = Path(directory) / "trajectory.cndb"
        from . import fast_start as fast
        with h5py.File(staged, "x", userblock_size=fast.SIZE if fast_start else None) as root:
            root.attrs.update(format="cndb", format_version="4.0")
            group = root
            if trajectory is not None:
                if (not isinstance(trajectory, str) or "/" in trajectory or "\x00" in trajectory
                        or trajectory in {"", ".", "..", "Header", "_index", "_cndb_offsets",
                                          "coordinates", "frame_ids", "spatial_position"}):
                    raise ValueError("Expected a single, non-reserved trajectory name.")
                catalog = json.dumps([trajectory]).encode("ascii")
                if len(catalog) > 32768:
                    raise ValueError("Trajectory name is too long.")
                root.attrs["_cndb_trajectories"] = np.bytes_(catalog)
                group = root.create_group(trajectory)
            group["types"] = labels
            if genomic_positions is not None:
                group["genomic_position"] = positions
            frames = _Frames(group, count, len(labels), dtype)
            yield frames
            if frames._row != count:
                raise ValueError(f"Expected {count} frames, received {frames._row}.")
        if fast_start:
            fast.seal(staged)
        os.link(staged, output)
