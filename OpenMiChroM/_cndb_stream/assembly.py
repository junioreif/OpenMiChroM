"""Lossless local CNDB assembly. A replica is not a time segment or a homolog."""
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .access import ArchiveReader, archive_path
from .archive import ADAPTIVE, NATIVE, NATIVES, NATIVE_SIZE, Series, read_directory, write_directory
from .binary import BinarySeries
from .exceptions import CNDBFormatError
from .http_file import RangeFile
from .metadata import group, read_tree, write_tree
from .utils import sort_trajectory_names

_SOURCE = "_cndb_source"


def _label(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, np.integer)):
        raise ValueError("Expected an integer or a chromosome/copy label.")
    text = str(value)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,63}", text):
        raise ValueError(f"Invalid chromosome/copy label: {text!r}.")
    return str(int(text)) if text.isdigit() else text


def _identity(key):
    if not isinstance(key, tuple) or len(key) not in (2, 3):
        raise ValueError("Use (replica, chromosome) or (replica, chromosome, copy).")
    replica, chromosome = key[:2]
    if isinstance(replica, bool) or not isinstance(replica, (int, np.integer)) or replica < 0:
        raise ValueError("Expected a nonnegative integer replica ID.")
    chromosome = _label(chromosome)
    if chromosome[:3].lower() == "chr":
        chromosome = _label(chromosome[3:])
    if chromosome.upper() in ("X", "Y", "M", "MT"):
        chromosome = chromosome.upper()
    copy = _label(key[2]) if len(key) == 3 else None
    return [int(replica), "chr" + chromosome, copy]


def _name(identity):
    replica, chrom, copy = identity
    return f"replica{replica}_{chrom}" + (f"_copy{copy}" if copy is not None else "")


def _stored_identity(name, entry):
    if "chain_index" in entry:
        index = entry["chain_index"]
        if type(index) is not int or index < 0 or "identity" not in entry:
            raise CNDBFormatError(f"Invalid original chain index for {name}.")
    if "source_trajectory" in entry:
        source = entry["source_trajectory"]
        if not isinstance(source, str) or not source:
            raise CNDBFormatError(f"Invalid source trajectory for {name}.")
    if "identity" not in entry:
        return None, None, None
    value = entry["identity"]
    if isinstance(value, list) and len(value) == 3:
        try:
            expected = _identity(tuple(value[:2] if value[2] is None else value))
        except ValueError:
            pass
        else:
            if expected == value and _name(expected) == name:
                return value
    raise CNDBFormatError(f"Invalid chromosome identity for {name}.")


def _sources(sources, chromosomes):
    if not isinstance(sources, Mapping) or not sources:
        raise ValueError("Provide a nonempty mapping of chromosome files.")
    if chromosomes is None:
        for key, value in sources.items():
            yield key, value, None
        return
    if isinstance(chromosomes, (str, bytes)):
        raise ValueError("Provide the chain order, not a single string.")
    order = list(chromosomes)
    if not order:
        raise ValueError("Empty chromosome order.")
    for replica, pattern in sources.items():
        pattern = os.fspath(pattern)
        if (not isinstance(pattern, str) or "://" in pattern or pattern.count("{index}") != 1
                or "{index}" not in Path(pattern).name):
            raise ValueError("Use one {index} in each local filename for the zero-based chain.")
        template = Path(pattern).expanduser()
        before, after = template.name.split("{index}")
        numbered = re.compile(re.escape(before) + r"([0-9]+)" + re.escape(after))
        expected = {str(i) for i in range(len(order))}
        for path in template.parent.iterdir():
            match = numbered.fullmatch(path.name)
            if match and match[1] not in expected and path.is_file():
                raise ValueError(f"Unexpected chain file {path.name}; check the chain order "
                                 "or map a subset explicitly.")
        for i, chrom in enumerate(order):
            labels = chrom if isinstance(chrom, tuple) else (chrom,)
            yield (replica, *labels), pattern.replace("{index}", str(i)), i


def _local(value):
    if isinstance(value, tuple) and len(value) == 2:
        value, selected = value
        if not isinstance(selected, str) or not selected:
            raise ValueError("Expected a source trajectory name.")
    else:
        selected = None
    if isinstance(value, str) and "://" in value:
        raise ValueError("Assembly requires local source files.")
    path = Path(value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path, selected


def _plan(sources, chromosomes):
    files, copies, seen = {}, {}, set()
    for key, value, index in _sources(sources, chromosomes):
        identity = _identity(key)
        replica, chrom, copy = identity
        name = _name(identity)
        existing = copies.setdefault((replica, chrom.casefold()), set())
        if existing and (not copy or None in existing or copy.casefold() in existing):
            raise ValueError(f"Duplicate or ambiguous chromosome {name}; label each copy separately.")
        existing.add(copy.casefold() if copy else None)
        path, selected = _local(value)
        stat = path.stat()
        token = (stat.st_dev, stat.st_ino, selected)
        if token in seen:
            raise ValueError(f"Repeated input for {name}.")
        seen.add(token)
        files[name] = (path, selected, identity, index)
    return [(name, *files[name]) for name in sort_trajectory_names(list(files))]


def catalog(source, remote, timeout):
    """Read the directory and any descriptor pages; no coordinate or annotation reads."""
    stream = RangeFile(source, timeout) if remote else Path(source).expanduser().open("rb")
    with stream:
        size = stream.size if remote else os.fstat(stream.fileno()).st_size
        page = stream.pages[0] if remote else stream.read(NATIVE_SIZE)
        if not page.startswith(NATIVES):
            raise CNDBFormatError("catalog requires a native CNDB 5 archive.")

        def read(offset, length):
            if remote:
                return stream.fetch(offset, offset + length)
            stream.seek(offset)
            return stream.read(length)

        _, directory = read_directory(page, size, read)
        records = []
        for name, entry in directory["trajectories"].items():
            info = Series(entry)
            replica, chromosome, copy = _stored_identity(name, entry)
            records.append(dict(trajectory=None if name == "/" else name, replica=replica,
                                chromosome=chromosome, copy=copy, n_frames=info.count,
                                chain_index=entry.get("chain_index"),
                                source_trajectory=entry.get("source_trajectory"),
                                n_beads=info.n, dtype=info.dtype.str, first=info.first,
                                step=info.step or None, prefix=info.prefix))
        return records


@dataclass
class _Track:
    name: str
    root: dict
    tree: dict
    ids: np.ndarray
    native: object = None
    layout: object = None
    prefix: str = ""

    def validate(self):
        n = self.native.n_beads if self.native is not None else self.layout.n
        for key, shape in (("types", (n,)), ("genomic_position", (n, 2)),
                           ("_ndb_genomic_intervals", (n, 2))):
            node = self.tree["children"].get(key)
            if node is not None and ("data" not in node or node["data"].shape != shape):
                raise CNDBFormatError(f"Expected {key} of shape {shape} for {self.name}.")

    def write(self, stream):
        if self.native is None:
            from .repack import _encode_series
            return _encode_series(self.layout, stream, self.ids, self.prefix)
        # CRCs bind row and tile, not the source's absolute byte address.
        view = self.native
        entry = dict(view.entry)
        if not view.series.step:
            payload = view.read(*entry["ids"])
            entry["ids"] = [stream.tell(), len(payload)]
            stream.write(payload)
        entry["offset"] = stream.tell()
        for pos in range(0, view.series.volume, 4 << 20):
            stream.write(view.read(view.series.offset + pos, min(4 << 20, view.series.volume - pos)))
        return entry

    def verify(self, stream, entry):
        end = stream.tell()

        def read(offset, length, **kwargs):
            stream.seek(offset)
            return stream.read(length)

        series = BinarySeries(entry, read, end)
        if series.step:
            correct = self.ids[0] == series.first and np.all(np.diff(self.ids) == series.step)
        else:
            correct = np.array_equal(self.ids, series.ids)
        if not correct or series.count != len(self.ids):
            raise CNDBFormatError("Frame ID mismatch in assembled trajectory.")
        if self.native is None:
            from .repack import _frames
            for row, original in enumerate(_frames(self.layout)):
                actual = series.coordinates(row, None, None)
                if actual.dtype != original.dtype or actual.tobytes() != original.tobytes():
                    raise CNDBFormatError(f"Frame mismatch at row {row}.")
        else:
            # Check all slot headers, checksums and padding, without re-encoding.
            for row in range(series.count):
                series.check_row(row)
        read_tree(entry, read)
        stream.seek(end)


@contextmanager
def _open(path, selected):
    if archive_path(path, NATIVES):
        with path.open("rb") as handle:
            view = ArchiveReader(handle, False, selected, None, False, perf_counter(), inspect_only=True)
            _stored_identity(view.current_trajectory or "/", view.entry)
            series = view.series
            ids = series.ids
            if ids is None:
                ids = series.first + np.arange(series.count, dtype="<i8") * series.step
            tree = read_tree(view.entry, view.read)
            root = read_tree(view.catalog, view.read)
            if "identity" in view.entry and _SOURCE in tree["children"]:
                if root["children"] or root["attrs"] or "children" not in tree["children"][_SOURCE]:
                    raise CNDBFormatError("Ambiguous source header in assembled trajectory.")
                root = tree["children"].pop(_SOURCE)
            yield _Track(view.current_trajectory or "/", root, tree, ids, native=view)
        return

    import h5py
    from .layout import Layout
    from .repack import _binary_parts, _snapshot, _source_layout
    with h5py.File(path, "r") as src:
        names, old, reserved = _source_layout(src)
        choices = names or ["/"]
        if selected is None and len(choices) == 1:
            selected = choices[0]
        if selected not in choices:
            raise ValueError(f"Specify an existing trajectory in {path.name}.")
        layout = Layout(src[selected], old)
        seen = set()
        root = _snapshot(src, set(names) | {"_index"}, seen) if names else group()
        prefix, numbers, tree = _binary_parts(layout, root, reserved, seen)
        root["attrs"].pop("_cndb_trajectories", None)
        yield _Track(selected, root, tree, np.asarray(numbers, dtype="<i8"), layout=layout, prefix=prefix)


def _coordinate_units(track):
    """Compare declared units without inferring defaults or converting coordinates."""
    units = set()
    for node in (track.root, track.tree, track.root["children"].get("Header", {})):
        data = node.get("attrs", {}).get("coordinate_units")
        if data is None:
            continue
        if data.size != 1 or not isinstance(data.item(), (bytes, str)):
            raise CNDBFormatError("Invalid coordinate_units annotation.")
        value = data.item()
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        value = value.strip().casefold()
        if value in ("nm", "nanometer", "nanometers", "nanometre", "nanometres"):
            value = "nm"
        elif value in ("å", "angstrom", "angstroms", "ångström", "ångströms"):
            value = "angstrom"
        units.add(value)
    if len(units) > 1:
        raise ValueError(f"Conflicting coordinate units in {track.name}.")
    return next(iter(units), None)


def _clock(track, previous, name):
    units = _coordinate_units(track)
    time = track.tree["children"].get("time")
    if time is not None:
        time = time.get("data")
        if time is None or time.shape != track.ids.shape:
            raise CNDBFormatError(f"Invalid time axis for {name}.")
    if previous is not None:
        ids, reference, known_units = previous
        if known_units and units and known_units != units:
            raise ValueError(f"Incompatible coordinate units for {name}.")
        units = units or known_units
        if not np.array_equal(ids, track.ids):
            raise ValueError(f"Frame IDs are not synchronized for {name}.")
        if (reference is None) != (time is None) or (
                reference is not None and not np.array_equal(reference, time)):
            raise ValueError(f"Time values are not synchronized for {name}.")
    return track.ids, time, units


def _assemble(plan, output, synchronized):
    output = Path(output).expanduser()
    if os.path.lexists(output):
        raise FileExistsError(output)
    directory = {"trajectories": {}}
    root = group()
    previous, replica, used = None, None, set()
    with TemporaryDirectory(dir=output.parent, prefix=".cndb-") as work:
        staged = Path(work) / "assembly.cndb"
        with staged.open("x+b") as stream:
            stream.write(bytes(NATIVE_SIZE))
            for target, path, selected, identity, index in plan:
                before = path.stat()
                with _open(path, selected) as track:
                    track.validate()
                    key = (before.st_dev, before.st_ino, track.name)
                    if key in used:
                        raise ValueError(f"Repeated trajectory for {target}.")
                    used.add(key)
                    if identity is None:
                        target, root = track.name, track.root
                    else:
                        if _SOURCE in track.tree["children"]:
                            raise CNDBFormatError(f"Reserved annotation name: {_SOURCE}.")
                        if synchronized:
                            if identity[0] != replica:
                                replica, previous = identity[0], None
                            previous = _clock(track, previous, target)
                        track.tree["children"][_SOURCE] = track.root
                    entry = track.write(stream)
                    if identity is not None:
                        entry["identity"] = identity
                        entry["source_trajectory"] = track.name
                        if index is not None:
                            entry["chain_index"] = index
                    write_tree(entry, stream, track.tree)
                    track.verify(stream, entry)
                    directory["trajectories"][target] = entry
                after = path.stat()
                if (not os.path.samestat(before, after) or before.st_size != after.st_size
                        or before.st_mtime_ns != after.st_mtime_ns):
                    raise CNDBFormatError(f"Source changed during assembly: {path.name}.")
            write_tree(directory, stream, root)
            adaptive = any("codec" in e for e in directory["trajectories"].values())
            write_directory(stream, ADAPTIVE if adaptive else NATIVE, directory)
        os.link(staged, output)
    return output


def combine(sources, output, *, chromosomes=None, synchronized=True):
    if not isinstance(synchronized, bool):
        raise TypeError("synchronized must be a boolean.")
    return _assemble(_plan(sources, chromosomes), output, synchronized)


def extract(source, output, *, trajectory=None):
    path, selected = _local((source, trajectory) if trajectory is not None else source)
    return _assemble([(None, path, selected, None, None)], output, False)
