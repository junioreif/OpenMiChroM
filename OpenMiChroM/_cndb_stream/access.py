"""Signature-based CNDB dispatch, sharing a single HTTP range connection."""
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from .archive import ADAPTIVE, ARCHIVES, NATIVES, MAX_PAGE, NATIVE_SIZE, SIZE, check_span, read_directory
from .exceptions import CNDBFormatError
from .http_file import RangeFile


def archive_path(path, signatures=ARCHIVES):
    with Path(path).open("rb") as handle:
        return handle.read(8) in signatures


def open_paged(source, *, remote, trajectory=None, timeout=30, frames=None,
               directory_url=None, annotations=True):
    """Detect the container without an extra HTTP probe or local disk cache."""
    started = perf_counter()
    with ExitStack() as stack:
        if remote:
            handle = (source if isinstance(source, RangeFile) else
                      stack.enter_context(RangeFile(source, timeout)))
            signature = handle.pages[0][:8]
        else:
            handle = stack.enter_context(Path(source).open("rb"))
            signature = handle.read(8)
        if signature in ARCHIVES:
            if directory_url is not None:
                raise ValueError("This archive already contains its directory.")
            reader = ArchiveReader(handle, remote, trajectory, frames, annotations, started)
            reader.stack = stack.pop_all()
            return reader
        from .paged import PagedCNDB
        reader = PagedCNDB(handle if remote else source, remote=remote, timeout=timeout,
                           trajectory=trajectory, frames=frames, directory_url=directory_url,
                           annotations=annotations)
        if remote:
            # h5py must close before its backing range connection.
            if reader._fast is not None:
                reader.index_lookup_s = perf_counter() - started
            stack.enter_context(reader.stack)
            reader.stack = stack.pop_all()
        return reader


class ArchiveDirectory:
    """Bounded directory and descriptor-page reader for one open handle."""

    def __init__(self, handle, remote):
        self.file = handle if remote else None
        self.handle = handle
        self.size = handle.size if remote else handle.seek(0, 2)
        if remote:
            page = handle.pages[0]
        else:
            handle.seek(0)
            page = handle.read(2 * SIZE)
        self.magic, self.catalog = read_directory(page, self.size, self.read)
        self.minimum = NATIVE_SIZE if self.magic in NATIVES else SIZE

    def read(self, offset, length, limit=MAX_PAGE):
        check_span(offset, length, self.size, limit)
        if offset < self.minimum:
            raise CNDBFormatError("CNDB payload overlaps the directory.")
        if self.file is not None:
            end = offset + length
            if length <= MAX_PAGE:
                return self.file.fetch(offset, end)
            return b"".join(self.file.fetch(p, min(end, p + MAX_PAGE))
                            for p in range(offset, end, MAX_PAGE))
        self.handle.seek(offset)
        data = self.handle.read(length)
        if len(data) != length:
            raise CNDBFormatError("Incomplete CNDB file.")
        return data

    def binary_series(self, entry):
        from .binary import BinarySeries
        if self.magic not in NATIVES or not isinstance(entry, dict):
            raise CNDBFormatError("Expected a native CNDB trajectory.")
        if self.magic != ADAPTIVE and "codec" in entry:
            raise CNDBFormatError("CNDB 5.0 does not support adaptive tiles.")
        return BinarySeries(entry, self.read, self.size)

    def series_for(self, entry):
        if self.magic in NATIVES:
            return self.binary_series(entry)
        from .hybrid import HybridSeries
        return HybridSeries(entry, self.read, self.size)


class ArchiveReader(ArchiveDirectory):
    index_cache_hit = False
    indexed = True
    closed = False

    def __init__(self, handle, remote, trajectory, frames, annotations, started, *, inspect_only=False):
        super().__init__(handle, remote)
        magic = self.magic
        entries = self.catalog["trajectories"]
        self.trajectories = [] if "/" in entries else list(entries)
        if trajectory is None and len(entries) == 1:
            trajectory = next(iter(entries))
        if trajectory not in entries:
            raise ValueError("Specify a trajectory present in this CNDB file.")
        self.current_trajectory = trajectory if self.trajectories else None
        self.entry = entries[trajectory]
        self.series = self.series_for(self.entry)
        version = self.catalog.get("version", "5.0") if magic in NATIVES else "4.1"
        self.format_metadata = {"cndb_format": "cndb", "cndb_format_status": "supported",
                                "cndb_format_version": version}
        if isinstance(frames, (int, str, np.integer)):
            frames = [frames]
        self.frame_ids = [] if inspect_only else self.series.keys(frames)
        # A hybrid chunk spans one frame; native slots span one bead block.
        self.block_beads = getattr(self.series, "width", self.series.n)
        self.n_frames = self.series.count if inspect_only else len(self.frame_ids)
        self.n_beads = self.series.n
        self.index_bytes_read = self.bytes_read
        self.index_lookup_s = perf_counter() - started
        self.data_bytes_read = 0
        self.types = self.genomic_positions = None
        self.trajectory_annotations = None
        if annotations:
            if magic in NATIVES:
                from .metadata import read_tree
                tree = read_tree(self.entry, self.read)
                self.trajectory_annotations = tree
                arrays = {key: node["data"] for key, node in tree["children"].items()
                          if "data" in node}
                self.types = arrays.get("types")
                self.genomic_positions = arrays.get("_ndb_genomic_intervals",
                                                    arrays.get("genomic_position"))
            else:
                import h5py
                from .layout import child
                with h5py.File(handle, "r") as h5:
                    group = child(h5, trajectory) if self.trajectories else h5
                    for name in ("types", "_ndb_genomic_intervals", "genomic_position"):
                        if name not in group:
                            continue
                        ds = child(group, name)
                        shape = (self.n_beads,) if name == "types" else (self.n_beads, 2)
                        if not isinstance(ds, h5py.Dataset) or ds.shape != shape or ds.nbytes > MAX_PAGE:
                            raise CNDBFormatError(f"Invalid or oversized {name} in CNDB.")
                        if name == "types":
                            self.types = ds[:]
                        elif self.genomic_positions is None:
                            self.genomic_positions = ds[:]
            if ((self.types is not None and self.types.shape != (self.n_beads,))
                    or (self.genomic_positions is not None and self.genomic_positions.shape != (self.n_beads, 2))):
                raise CNDBFormatError("Annotation shape does not match CNDB bead count.")

    def get_coordinates(self, frame, start=None, stop=None):
        if self.closed:
            raise ValueError("Cannot read a closed CNDB.")
        before = self.bytes_read
        result = self.series.coordinates(self.series.row(frame), start, stop)
        self.data_bytes_read += self.bytes_read - before
        return result

    def iter_archive_frames(self, frames, start, stop, batch_frames):
        """Yield coordinates, wire bytes attributed to this row and range count."""
        for offset, length, batch in self.series.batches(frames, start, stop, batch_frames):
            if self.closed:
                raise ValueError("Cannot read a closed CNDB.")
            before = self.bytes_read
            try:
                yield from self.series.read_batch(offset, length, batch, start, stop)
            finally:
                self.data_bytes_read += self.bytes_read - before

    @property
    def bytes_read(self):
        return self.file.bytes_read if self.file is not None else 0

    @property
    def http_requests(self):
        return self.file.requests if self.file is not None else 0

    @property
    def metadata_bytes_read(self):
        return self.bytes_read - self.data_bytes_read - self.index_bytes_read

    def close(self):
        self.closed = True
        self.stack.close()
