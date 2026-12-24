"""Coordinate layout shared by readers, conversion and validation."""
from __future__ import annotations

import h5py
import numpy as np

from .exceptions import CNDBFormatError, UnsupportedCNDBVersionError
from .index import _file_format_metadata
from .utils import sort_frame_ids, sort_trajectory_names
from .version import validate_format_metadata


def frame_name(name):
    return name.removeprefix("t_").isascii() and name.removeprefix("t_").isdigit()


def child(group, name):
    """Never follow a soft/external link or virtual/external dataset."""
    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
        raise CNDBFormatError(f"Expected a hard link to {name!r}.")
    obj = group[name]
    if isinstance(obj, h5py.Dataset) and (obj.is_virtual or obj.external):
        raise CNDBFormatError("CNDB datasets must be self-contained.")
    return obj


def format_info(h5):
    if "Header" in h5:
        child(h5, "Header")
    return validate_format_metadata(_file_format_metadata(h5), source="CNDB")


def packed(metadata):
    return str(metadata["cndb_format_version"]).split(".")[0] == "3"


def trajectory_names(h5, is_packed):
    if "_cndb_offsets" in h5:
        return []
    marker = "coordinates" if is_packed else "spatial_position"
    if (is_packed and marker in h5) or (not is_packed and any(frame_name(k) for k in h5)):
        return []
    return sort_trajectory_names([k for k in h5 if isinstance(g := child(h5, k), h5py.Group)
                                  and marker in g])


def labels(ds, column=False):
    if (ds.ndim != (2 if column else 1) or ds.dtype.kind not in "iu"
            or ds.dtype.itemsize != 8 or (column and ds.shape[1] != 2)
            or not 0 < len(ds) <= 10_000_000):
        raise CNDBFormatError("Invalid CNDB frame index dimensions or type.")
    prefix = ds.attrs.get("prefix", "")
    if isinstance(prefix, bytes):
        prefix = prefix.decode("ascii")
    values = ds[:, 0] if column else ds[:]
    if (prefix not in ("", "t_") or values[0] < 0 or values[-1] > 2**63-1
            or np.any(values[1:] <= values[:-1])):
        raise CNDBFormatError("Expected unique increasing nonnegative frame IDs.")
    return [prefix + str(int(i)) for i in values]


class Layout:
    """View of one trajectory. Row number and public frame ID are distinct."""

    def __init__(self, group, is_packed, frames=None, directory=None):
        self.group = group
        self.cube = None
        self.table = None
        if is_packed:
            if "coordinates" not in group or "frame_ids" not in group:
                raise UnsupportedCNDBVersionError("CNDB 3 requires coordinates and frame_ids.")
            self.cube = child(group, "coordinates")
            self.ids = labels(child(group, "frame_ids"))
            if (self.cube.ndim != 3 or self.cube.shape[0] != len(self.ids)
                    or self.cube.shape[2] != 3):
                raise CNDBFormatError("Expected coordinates[frames, beads, 3].")
            self.n = self.cube.shape[1]
            self.dtype = self.cube.dtype
        else:
            self.spatial = child(group, "spatial_position") if group.name != "/" else group
            if "_cndb_offsets" in group:
                self.table = child(group, "_cndb_offsets")
                self.ids = labels(self.table, column=True)
                count = self.table.attrs.get("link_count")
                if ((count is not None and len(self.spatial) != count)
                        or (group.name != "/" and len(self.ids) != len(self.spatial))
                        or group.attrs.get("frame_count", len(self.ids)) != len(self.ids)):
                    raise CNDBFormatError("Stale CNDB frame table.")
            elif directory is not None:
                self.ids = sort_frame_ids([k for k in directory if frame_name(k)])
            elif frames is not None:
                keys = set()
                for fid in frames:
                    key = str(fid)
                    if not frame_name(key):
                        raise CNDBFormatError("Expected numeric frame IDs.")
                    if key not in self.spatial:
                        key = "t_" + key
                    if key not in self.spatial:
                        raise CNDBFormatError(f"Missing frame {fid}.")
                    keys.add(key)
                self.ids = sort_frame_ids(list(keys))
            else:
                self.ids = sort_frame_ids([k for k in self.spatial if frame_name(k)])
            if not self.ids:
                raise CNDBFormatError("No CNDB coordinate frames.")
            first = child(self.spatial, self.ids[0])
            if not isinstance(first, h5py.Dataset) or first.ndim != 2 or first.shape[1] != 3:
                raise CNDBFormatError("Expected coordinates[beads, 3].")
            self.n, self.dtype = first.shape[0], first.dtype
        if not self.n or self.dtype.kind not in "fiu":
            raise CNDBFormatError("Invalid coordinate type or bead count.")
        self.rows = {key: i for i, key in enumerate(self.ids)}

    def dataset(self, key):
        frame = child(self.spatial, key)
        if frame.shape != (self.n, 3) or frame.dtype != self.dtype:
            raise CNDBFormatError(f"Inconsistent coordinate shape or dtype at {key}.")
        return frame

    def read(self, key, start=None, stop=None, dtype=None):
        ds = self.cube if self.cube is not None else self.dataset(key)
        if dtype is not None:
            ds = ds.astype(dtype)
        if self.cube is not None:
            return ds[self.rows[key], start:stop, :]
        return ds[start:stop, :]
