"""Re-encode native CNDB tiles without an intermediate HDF5 file."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .access import ArchiveReader
from .archive import ADAPTIVE, NATIVE, NATIVE_SIZE, read_directory, write_directory
from .binary import TileWriter
from .exceptions import CNDBFormatError
from .metadata import read_tree, write_tree


def _reader(handle, name):
    return ArchiveReader(handle, False, name, None, False, perf_counter(), inspect_only=True)


def _copy_series(reader, stream, adaptive, directory):
    src = reader.series
    tiles = TileWriter(src.n, directory=directory, adaptive=adaptive)
    with tiles.buffer:
        for row in range(src.count):
            tiles.append(src.coordinates(row, None, None))
        ids = src.ids if not src.step else src.first + np.arange(src.count, dtype="<i8") * src.step
        target = tiles.finish(stream, ids, src.prefix, src.n, src.dtype)
    for key in ("identity", "source_trajectory", "chain_index"):
        if key in reader.entry:
            target[key] = reader.entry[key]
    # Validate the annotation page, then copy it byte-for-byte, including
    # any source headers nested in an assembled trajectory.
    read_tree(reader.entry, reader.read)
    page = reader.read(*reader.entry["metadata"])
    target["metadata"] = [stream.tell(), len(page)]
    stream.write(page)
    return target


def _verify(source, result, name):
    a, b = _reader(source, name), _reader(result, name)
    for key in ("first", "count", "step", "prefix", "beads", "dtype",
                "identity", "source_trajectory", "chain_index"):
        if a.entry.get(key) != b.entry.get(key):
            raise CNDBFormatError(f"Changed descriptor for {name}: {key}")
    if (not np.array_equal(a.series.ids, b.series.ids) or
            a.read(*a.entry["metadata"]) != b.read(*b.entry["metadata"])):
        raise CNDBFormatError(f"Changed frame labels or annotations for {name}.")
    for row in range(a.series.count):
        if a.series.coordinates(row, None, None).tobytes() != b.series.coordinates(row, None, None).tobytes():
            raise CNDBFormatError(f"Changed coordinates for {name}, row {row}.")


def transcode(source, output, version):
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    adaptive = version == "5.1"
    with Path(source).open("rb") as src, TemporaryDirectory(dir=output.parent, prefix=".cndb-") as tmp:
        before = os.fstat(src.fileno())
        _, directory = read_directory(src.read(NATIVE_SIZE), before.st_size)
        names = list(directory["trajectories"])
        root = _reader(src, names[0])
        tree = read_tree(root.catalog, root.read)
        if "Header" in tree["children"]:
            tree["children"]["Header"]["attrs"]["format_version"] = version
        target = {"trajectories": {}}
        staged = Path(tmp) / "native.cndb"
        with staged.open("x+b") as dest:
            dest.write(bytes(NATIVE_SIZE))
            for name in names:
                target["trajectories"][name] = _copy_series(_reader(src, name), dest, adaptive, tmp)
            write_tree(target, dest, tree)
            write_directory(dest, ADAPTIVE if adaptive else NATIVE, target)
            check = _reader(dest, names[0])
            read_tree(check.catalog, check.read)
            for name in names:
                _verify(src, dest, name)
        after = os.stat(source)
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns):
            raise CNDBFormatError("Source changed during native conversion.")
        os.link(staged, output)
    return output
