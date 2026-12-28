"""Re-encode native CNDB tiles without an intermediate HDF5 file."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .access import ArchiveDirectory
from .archive import ADAPTIVE, NATIVE, NATIVE_SIZE, write_directory
from .binary import TileWriter
from .exceptions import CNDBFormatError
from .metadata import read_tree, write_tree


def _copy_series(reader, entry, stream, adaptive, directory):
    src = reader.binary_series(entry)
    tiles = TileWriter(src.n, directory=directory, adaptive=adaptive)
    with tiles.buffer:
        for row in range(src.count):
            tiles.append(src.coordinates(row, None, None))
        ids = src.ids if not src.step else src.first + np.arange(src.count, dtype="<i8") * src.step
        target = tiles.finish(stream, ids, src.prefix, src.n, src.dtype)
    for key in ("identity", "source_trajectory", "chain_index"):
        if key in entry:
            target[key] = entry[key]
    # Validate the annotation page, then copy it byte-for-byte, including
    # any source headers nested in an assembled trajectory.
    read_tree(entry, reader.read)
    page = reader.read(*entry["metadata"])
    target["metadata"] = [stream.tell(), len(page)]
    stream.write(page)
    return target


def _verify(source, result, name):
    original = source.catalog["trajectories"][name]
    converted = result.catalog["trajectories"][name]
    a, b = source.binary_series(original), result.binary_series(converted)
    for key in ("first", "count", "step", "prefix", "beads", "dtype",
                "identity", "source_trajectory", "chain_index"):
        if original.get(key) != converted.get(key):
            raise CNDBFormatError(f"Changed descriptor for {name}: {key}")
    if (not np.array_equal(a.ids, b.ids) or
            source.read(*original["metadata"]) != result.read(*converted["metadata"])):
        raise CNDBFormatError(f"Changed frame labels or annotations for {name}.")
    for row in range(a.count):
        if a.coordinates(row, None, None).tobytes() != b.coordinates(row, None, None).tobytes():
            raise CNDBFormatError(f"Changed coordinates for {name}, row {row}.")


def transcode(source, output, version):
    if version not in ("5.0", "5.1"):
        raise ValueError("Native conversion requires version='5.0' or '5.1'.")
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    adaptive = version == "5.1"
    with Path(source).open("rb") as src, TemporaryDirectory(dir=output.parent, prefix=".cndb-") as tmp:
        before = os.fstat(src.fileno())
        reader = ArchiveDirectory(src, remote=False)
        names = list(reader.catalog["trajectories"])
        tree = read_tree(reader.catalog, reader.read)
        if "Header" in tree["children"]:
            tree["children"]["Header"]["attrs"]["format_version"] = version
        target = {"trajectories": {}}
        staged = Path(tmp) / "native.cndb"
        with staged.open("x+b") as dest:
            dest.write(bytes(NATIVE_SIZE))
            for name, entry in reader.catalog["trajectories"].items():
                target["trajectories"][name] = _copy_series(reader, entry, dest, adaptive, tmp)
            write_tree(target, dest, tree)
            magic = ADAPTIVE if adaptive else NATIVE
            write_directory(dest, magic, target)
            # Verify from fresh on-disk directories, not the in-memory target.
            # Each pass keeps just the current descriptor page for each file.
            original = ArchiveDirectory(src, remote=False)
            check = ArchiveDirectory(dest, remote=False)
            if (check.magic != magic or original.magic != reader.magic
                    or list(original.catalog["trajectories"]) != names
                    or list(check.catalog["trajectories"]) != names):
                raise CNDBFormatError("Changed native directory during conversion.")
            read_tree(check.catalog, check.read)
            for name in names:
                _verify(original, check, name)
        after = os.stat(source)
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns):
            raise CNDBFormatError("Source changed during native conversion.")
        os.link(staged, output)
    return output
