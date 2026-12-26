"""Random access using the native HDF5 group directory over HTTP or locally."""
from contextlib import ExitStack
import gzip
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np

from .exceptions import CNDBFormatError
from .fast_start import MAGIC, FastTrajectory
from .http_file import RangeFile
from .layout import Layout, child, format_info, frame_name, labels, packed, remote_catalog, trajectory_names
from .utils import sort_frame_ids, sort_trajectory_names
from .version import validate_format_metadata


def object_map(h5, stream):
    """Read the whole legacy directory once instead of walking thousands of B-tree pages."""
    ds = child(h5, "_index")
    offset, size = ds.id.get_offset(), ds.id.get_storage_size()
    if offset is None or ds.chunks or size > 64 * 1024**2:
        raise CNDBFormatError("Use frames=[...] for a large or non-contiguous legacy index.")
    raw = stream.fetch(offset, offset + size)
    if raw.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as handle:
            raw = handle.read(192 * 1024**2 + 1)
        if len(raw) > 192 * 1024**2:
            raise CNDBFormatError("Oversized legacy index. Supply frames=[...] instead.")
    index = json.loads(raw)
    if not isinstance(index, dict) or not isinstance(index.get("/"), dict):
        raise CNDBFormatError("Missing root in legacy index.")
    return index


def _directory(index, group):
    path = group.name + "/spatial_position" if group.name != "/" else "/"
    if not isinstance(index.get(path), dict):
        raise CNDBFormatError("Missing trajectory in legacy index.")
    return index[path]


def build_remote_index(source, output, *, trajectory, timeout=30):
    """Extract one immutable 2.1 frame directory from a remote embedded index."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not trajectory or "/" in trajectory:
        raise ValueError("Specify a single nested trajectory name.")
    with RangeFile(source, timeout) as stream, h5py.File(stream, "r") as original:
        if not stream.etag:
            raise CNDBFormatError("A strong ETag is required for a detached index.")
        group = child(original, trajectory)
        directory = _directory(object_map(original, stream), group)
        ids = sort_frame_ids([k for k in directory if frame_name(k)])
        if not ids:
            raise CNDBFormatError("No frames to index.")
        prefix = "t_" if ids[0].startswith("t_") else ""
        entries = np.array([(int(k.removeprefix("t_")), directory[k]) for k in ids], dtype="<u8")
        with TemporaryDirectory(dir=output.parent) as folder:
            path = Path(folder) / "directory.h5"
            with h5py.File(path, "x") as index:
                index.attrs.update(format="cndb-directory", format_version="2.1",
                                   trajectory=trajectory, etag=stream.etag, size=stream.size)
                table = index.create_dataset("_cndb_offsets", data=entries, shuffle=True,
                                             compression="gzip", chunks=(min(len(ids), 4096), 2))
                table.attrs["prefix"] = prefix
                if labels(table, column=True) != ids:
                    raise CNDBFormatError("Noncanonical or mixed frame labels.")
            os.link(path, output)
    return output


def _detached_directory(url, stream, group, timeout):
    # Use the frame names only. Never trust a sidecar to redirect coordinate reads.
    with RangeFile(url, timeout) as reader, h5py.File(reader, "r") as index:
        attrs = index.attrs
        if (attrs.get("format") != "cndb-directory" or attrs.get("format_version") != "2.1"
                or not stream.etag or attrs.get("etag") != stream.etag
                or attrs.get("size") != stream.size or attrs.get("trajectory") != group.name[1:]):
            raise CNDBFormatError("Index belongs to another file revision or trajectory.")
        ids = labels(child(index, "_cndb_offsets"), column=True)
        return ids, reader.bytes_read, reader.requests


def contiguous_read(stream, offset, n, dtype, start, stop):
    """Read the selected rows from an allocated, contiguous coordinate frame."""
    begin, end, _ = slice(start, stop).indices(n)
    width = dtype.itemsize * 3
    if begin >= end:
        return np.empty((0, 3), dtype=dtype)
    start_byte, stop_byte = offset + begin*width, offset + end*width
    if start_byte < 0 or stop_byte > stream.size:
        raise CNDBFormatError("Coordinate range exceeds file length.")
    result = np.empty((end - begin, 3), dtype=dtype)
    view = memoryview(result).cast("B")
    limit = 64 * 1024**2
    for pos in range(start_byte, stop_byte, limit):
        last = min(pos + limit, stop_byte)
        view[pos-start_byte:last-start_byte] = stream.fetch(pos, last)
    return result


class PagedCNDB:
    index_cache_hit = False

    def __init__(self, source, *, remote, trajectory=None, timeout=30, frames=None,
                 directory_url=None, annotations=True):
        self.directory_bytes = 0
        self.directory_requests = 0
        self.closed = False
        self.stack = ExitStack()
        self.data_bytes_read = self.index_bytes_read = 0
        self.file = None
        self._fast = None
        try:
            if frames is not None:
                frames = [frames] if isinstance(frames, (str, int, np.integer)) else list(frames)
            if remote:
                started = perf_counter()
                self.file = (source if isinstance(source, RangeFile) else
                             self.stack.enter_context(RangeFile(source, timeout)))
                if not annotations and not directory_url and self.file.pages[0].startswith(MAGIC):
                    series = self._fast = FastTrajectory(self.file, trajectory)
                    self.trajectories, self.current_trajectory = series.names, series.name
                    self.frame_ids = series.frame_ids(frames)
                    self.n_frames, self.n_beads = len(self.frame_ids), series.n
                    self.types = self.genomic_positions = None
                    self.indexed = False  # No legacy object index or 2.1 table.
                    self.format_metadata = validate_format_metadata(
                        {"cndb_format": "cndb", "cndb_format_version": "4.0"}, source="CNDB")
                    self.index_bytes_read = self.bytes_read
                    self.index_lookup_s = perf_counter() - started
                    return
            h5 = self.stack.enter_context(h5py.File(self.file or source, "r"))
            self.format_metadata = format_info(h5)
            cube = packed(self.format_metadata)
            # Include discovery and decoding in the directory lookup. Do not
            # walk all groups when the legacy index already names them.
            before = self.bytes_read
            started = perf_counter()
            catalog = remote_catalog(h5) if remote else None
            index = None
            if (remote and frames is None and not directory_url and not cube
                    and "_index" in h5 and "_cndb_offsets" not in h5 and catalog is None):
                index = object_map(h5, self.file)
                catalog = sort_trajectory_names([
                    k for k in index["/"] if k not in ("", ".", "..") and "/" not in k
                    and "\x00" not in k and f"/{k}/spatial_position" in index
                ])
            if catalog is not None:
                self.trajectories = catalog
            elif remote and trajectory is not None:
                # Opening each group to classify it can cost hundreds of HTTP requests.
                # Only the explicitly selected group needs to be opened.
                if "/" in trajectory or trajectory not in h5:
                    raise ValueError("Unknown CNDB trajectory.")
                self.trajectories = [trajectory]
            else:
                self.trajectories = trajectory_names(h5, cube)
            if trajectory is None and len(self.trajectories) == 1:
                trajectory = self.trajectories[0]
            if self.trajectories and trajectory not in self.trajectories:
                raise ValueError(f"Specify trajectory, e.g. {self.trajectories[:3]}.")
            if trajectory is not None and trajectory not in self.trajectories:
                raise ValueError("Unknown CNDB trajectory.")
            self.current_trajectory = trajectory
            group = child(h5, trajectory) if trajectory else h5
            if not isinstance(group, h5py.Group):
                raise CNDBFormatError("Expected a trajectory group.")
            self.indexed = "_index" in h5 or "_cndb_offsets" in group
            directory = None

            def directory_ready():
                self.index_lookup_s = perf_counter() - started
                self.index_bytes_read = self.bytes_read - before

            if directory_url:
                if not remote or frames is not None or cube or "_cndb_offsets" in group or not trajectory:
                    raise ValueError("directory_url requires a legacy remote trajectory without frames=.")
                directory, self.directory_bytes, self.directory_requests = _detached_directory(
                    directory_url, self.file, group, timeout)
                self.indexed = True
            elif index is not None and "_cndb_offsets" not in group:
                directory = _directory(index, group)
                del index
            self.layout = Layout(group, cube, frames=frames, directory=directory,
                                 directory_ready=directory_ready)
            self.n_beads = self.layout.n
            self.frame_ids = self.layout.ids
            if frames is not None and (cube or self.layout.table is not None):
                chosen = set(str(k) for k in frames)
                self.frame_ids = [k for k in self.layout.ids if k in chosen or
                                  k.removeprefix("t_") in chosen]
                if not self.frame_ids or any(k not in self.layout.rows and "t_"+k not in
                                             self.layout.rows for k in chosen):
                    raise CNDBFormatError("Unknown frame in selection.")
            self.n_frames = len(self.frame_ids)
            self.types = self.genomic_positions = None
            if not annotations:
                return
            for name, shape in (("types", (self.n_beads,)), ("_ndb_genomic_intervals", (self.n_beads, 2)),
                                ("genomic_position", (self.n_beads, 2))):
                if name not in group:
                    continue
                ds = child(group, name)
                if ds.shape != shape or ds.nbytes > 256 * 1024**2:
                    raise CNDBFormatError(f"Invalid or oversized {name} in CNDB.")
                if name == "types":
                    self.types = ds[:]
                elif self.genomic_positions is None:
                    self.genomic_positions = ds[:]
        except BaseException:
            self.close()
            raise

    @property
    def http_requests(self):
        return self.file.requests + self.directory_requests if self.file else 0

    @property
    def bytes_read(self):
        return self.file.bytes_read + self.directory_bytes if self.file else 0

    @property
    def metadata_bytes_read(self):
        return self.bytes_read - self.index_bytes_read - self.data_bytes_read

    def get_coordinates(self, frame, start=None, stop=None):
        if self.closed:
            raise ValueError("Cannot read a closed CNDB.")
        key = str(frame)
        if self._fast is not None:
            result = contiguous_read(self.file, *self._fast.location(key), start, stop)
            self.data_bytes_read += result.nbytes
            return result
        ds = self.layout.cube
        if ds is None:
            ds = self.layout.dataset(key)
        if self.file and (self.layout.direct or self.layout.cube is None):
            offset = ds.id.get_offset()
            if offset is not None and ds.chunks is None:
                if self.layout.direct:
                    offset += self.layout.rows[key] * self.n_beads * ds.dtype.itemsize * 3
                result = contiguous_read(self.file, offset, self.n_beads, ds.dtype, start, stop)
                self.data_bytes_read += result.nbytes
                return result
        before = self.bytes_read
        if self.layout.cube is None:
            result = ds[start:stop, :]
        else:
            result = ds[self.layout.rows[key], start:stop, :]
        self.data_bytes_read += self.bytes_read - before
        return result

    def close(self):
        self.closed = True
        self.stack.close()
