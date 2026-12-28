"""Stage a lossless CNDB copy without modifying or replacing the input."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .exceptions import CNDBFormatError

_RESERVED = {"_index", "_cndb_offsets", "coordinates", "frame_ids", "spatial_position"}


def _copy_metadata(source, dest, skip, seen):
    import h5py
    from .layout import child

    for k, v in source.attrs.items():
        if k != "_index_offset":
            if isinstance(v, h5py.Reference) or h5py.check_dtype(ref=source.attrs.get_id(k).dtype):
                raise CNDBFormatError(f"Unsupported object reference: {k}")
            dest.attrs.create(k, v, dtype=source.attrs.get_id(k).dtype)
    for key in source:
        if key in skip:
            continue
        item = child(source, key)
        addr = h5py.h5o.get_info(item.id).addr
        if addr in seen:
            raise CNDBFormatError("Cannot safely copy cyclic or shared metadata links.")
        seen.add(addr)
        if isinstance(item, h5py.Group):
            _copy_metadata(item, dest.create_group(key), (), seen)
        else:
            if h5py.check_dtype(ref=item.dtype):
                raise CNDBFormatError(f"Unsupported reference dataset: {key}")
            source.copy(item, dest, name=key)


def _fill_cube(layout, cube):
    for i, key in enumerate(layout.ids):
        if layout.cube is None and layout.dataset(key).attrs:
            raise CNDBFormatError(f"Cannot discard per-frame attributes on {key}.")
        cube[i] = layout.read(key)


def _frame_info(layout):
    from .layout import frame_name

    ids = layout.ids
    if layout.cube is not None:
        if layout.cube.attrs or set(layout.group["frame_ids"].attrs) - {"prefix"}:
            raise CNDBFormatError("Cannot discard additional packed frame metadata.")
    else:
        keys = set(layout.spatial)
        if layout.group.name != "/" and keys != set(ids):
            raise CNDBFormatError("Unexpected metadata in spatial_position.")
        if {k for k in keys if frame_name(k)} != set(ids):
            raise CNDBFormatError("Frame index inconsistent with actual datasets.")
    prefix = "t_" if ids[0].startswith("t_") else ""
    numbers = [int(k.removeprefix("t_")) for k in ids]
    if (any(n > 2**63 - 1 or k != prefix + str(n) for k, n in zip(ids, numbers))
            or len(set(numbers)) != len(ids)):
        raise CNDBFormatError("Cannot losslessly represent noncanonical or mixed frame labels.")
    if layout.dtype.kind != "f" or layout.dtype.itemsize not in (4, 8):
        raise CNDBFormatError("Repacking requires float32 or float64 coordinates.")
    return prefix, numbers


def _write(layout, dest, version, compression):
    import h5py

    prefix, numbers = _frame_info(layout)
    ids = layout.ids
    nested = dest.name != "/"
    if version == "2.1":
        # Dense groups store the link count in the header. Old-style groups
        # force an HTTP walk over the entire link tree just to call len().
        parent = dest.create_group("spatial_position", track_order=True) if nested else dest
        if nested and layout.cube is None:
            parent.attrs.update(layout.spatial.attrs)
        entries = np.empty((len(ids), 2), dtype="<u8")
        # Allocate headers together so listing a group does not fetch coordinate pages.
        for i, key in enumerate(ids):
            dataset = parent.create_dataset(key, shape=(layout.n, 3), dtype=layout.dtype)
            if layout.cube is None:
                dataset.attrs.update(layout.dataset(key).attrs)
            entries[i] = numbers[i], h5py.h5o.get_info(dataset.id).addr
        table = dest.create_dataset("_cndb_offsets", data=entries, shuffle=True,
                                    compression="gzip", chunks=(min(4096, len(ids)), 2))
        table.attrs["link_count"] = len(parent)
        for key in ids:
            parent[key][:] = layout.read(key)
    else:
        if layout.cube is None and nested and layout.spatial.attrs:
            raise CNDBFormatError("Cannot discard spatial_position attributes.")
        table = dest.create_dataset("frame_ids", data=numbers, dtype="<i8")
        options = {}
        if version == "4.1":
            options.update(chunks=(1, layout.n, 3), compression="gzip", shuffle=True)
        if version == "3.0":
            options["chunks"] = (1, min(layout.n, 8192), 3)
            if compression:
                options.update(compression="gzip", shuffle=True)
        source = layout.cube
        if (version == "4.1" and source is not None and source.chunks == options["chunks"]
                and source.compression == "gzip" and source.shuffle and not source.fletcher32
                and source.scaleoffset is None and source.id.get_create_plist().get_nfilters() == 2):
            # HDF5 can copy compressed 3.0 chunks without a new compression pass.
            layout.group.copy(source, dest, name="coordinates")
        else:
            cube = dest.create_dataset("coordinates", (len(ids), layout.n, 3), dtype=layout.dtype, **options)
            if version in ("3.0", "4.1"):
                _fill_cube(layout, cube)
    if prefix:
        table.attrs["prefix"] = prefix


def _source_layout(src):
    """Validate the entire input before reserving HDF5 field names for conversion."""
    import h5py
    from .layout import child, format_info, frame_name, packed, trajectory_names

    metadata = format_info(src)
    old = packed(metadata)
    reserved = _RESERVED | ({"_cndb_chunks"} if metadata["cndb_format_version"] == "4.1" else set())
    names = trajectory_names(src, old)
    groups = names or ["/"]
    for name in groups:
        group = src[name]
        if old and ("spatial_position" in group or any(frame_name(k) for k in group)):
            raise CNDBFormatError("Cannot repack mixed packed and numeric frames.")
        if not old and ("coordinates" in group or "frame_ids" in group):
            raise CNDBFormatError("Cannot discard reserved coordinate metadata.")
        if not names and ("spatial_position" in src or any(
                isinstance(child(src, k), h5py.Group) and
                ("spatial_position" in src[k] or "coordinates" in src[k])
                for k in src if not frame_name(k))):
            raise CNDBFormatError("Cannot repack mixed simple and nested trajectories.")
    return names, old, reserved


def repack_cndb(source, output, *, version, compression=None, fast_start=False):
    """Write a verified copy. CNDB 3.0 defaults to gzip; 4.0 requires contiguous storage."""
    from .access import archive_path
    from .archive import NATIVES

    if fast_start and version != "4.0":
        raise ValueError("Fast start is available only for CNDB 4.0.")
    if version not in ("2.1", "3.0", "4.0", "4.1", "5.0", "5.1"):
        raise ValueError("Choose version='2.1', '3.0', '4.0', '4.1', '5.0' or '5.1'.")
    if version in ("4.1", "5.0", "5.1") and compression is not None and not compression:
        raise ValueError("CNDB 4.1 and 5.x use built-in lossless compression.")
    if version == "4.0" and compression:
        raise ValueError("CNDB 4.0 requires uncompressed contiguous coordinates.")
    if compression is None:
        compression = version == "3.0"
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    if archive_path(source, NATIVES):
        if version in ("5.0", "5.1"):
            from .transcode import transcode
            return transcode(source, output, version)
        if version != "4.0":
            raise ValueError("Use version='4.0' to restore a native archive to HDF5 first.")
        return _restore_binary(source, output, fast_start)

    # Native conversion needs neither h5py nor the HDF5 layout helpers.
    import h5py
    from . import fast_start as fast
    from .layout import Layout, frame_name

    with TemporaryDirectory(dir=output.parent, prefix=".cndb-") as directory, h5py.File(source, "r") as src:
        staged = Path(directory) / "staged.cndb"
        names, old, reserved = _source_layout(src)
        groups = names or ["/"]
        if version in ("5.0", "5.1"):
            _write_binary(src, staged, names, old, reserved, version)
            _check_archive(src, staged, groups, old)
            os.link(staged, output)
            return output
        reserve = fast.SIZE if fast_start or version == "4.1" else None
        with h5py.File(staged, "x", track_order=True, userblock_size=reserve) as out:
            seen = set()
            skip = set(names) | {"_index"}
            if not names:
                skip.update(reserved)
                skip.update(k for k in src if frame_name(k))
            _copy_metadata(src, out, skip, seen)
            for name in groups:
                group = out.create_group(name) if names else out
                if names and version != "4.0":
                    _copy_metadata(src[name], group, reserved, seen)
                _write(Layout(src[name], old), group, version, compression)
            # Keep the 4.0 group headers and frame tables together, followed by
            # bead annotations. HDF5 allocates contiguous cubes on first write.
            if names and version == "4.0":
                for name in names:
                    _copy_metadata(src[name], out[name], reserved, seen)
            out.attrs.update(format="cndb", format_version=version)
            # Optional discovery hint, never used as the source of a repack.
            if names:
                catalog = json.dumps(names, separators=(",", ":")).encode("ascii")
                if len(catalog) <= 32768:
                    out.attrs["_cndb_trajectories"] = np.bytes_(catalog)
                elif "_cndb_trajectories" in out.attrs:
                    del out.attrs["_cndb_trajectories"]
            if "Header" in out:
                header = out["Header"].attrs
                for k in ("index_compressed_nbytes", "index_object_count"):
                    if k in header:
                        del header[k]
                header.update(format_version=version, indexed=version == "2.1",
                              frame_layout=("packed" if version != "2.1" else
                                            "nested_trajectories" if names else "root_numeric_frames"),
                              index_format="cndb-offsets" if version == "2.1" else "",
                              index_dataset="_cndb_offsets" if version == "2.1" else "")
                if version == "4.1":
                    header.update(indexed=True, index_format="cndb-chunks", index_dataset="_cndb_chunks")
            if version == "4.0":
                for name in groups:
                    _fill_cube(Layout(src[name], old), out[name]["coordinates"])
        if version == "4.1":
            from .hybrid import seal
            seal(staged)
            _check_archive(src, staged, groups, old)
            os.link(staged, output)
            return output
        with h5py.File(staged, "r") as check:
            for name in groups:
                a, b = Layout(src[name], old), Layout(check[name], version != "2.1")
                if version == "4.0" and (b.cube.chunks is not None or b.cube.id.get_offset() is None
                                         or b.cube.id.get_storage_size() != b.cube.nbytes):
                    raise CNDBFormatError("Expected a contiguous CNDB 4.0 coordinate dataset.")
                if a.ids != b.ids or a.dtype != b.dtype or a.n != b.n:
                    raise CNDBFormatError("Repacked trajectory metadata mismatch.")
                for key in a.ids:
                    if a.read(key).tobytes() != b.read(key).tobytes():
                        raise CNDBFormatError(f"Coordinate mismatch at {name}/{key}.")
        if fast_start:
            fast.seal(staged)
        os.link(staged, output)
    return output


def _frames(layout):
    """Keep packed input reads sequential and bounded, even for large archives."""
    if layout.cube is None:
        for key in layout.ids:
            if layout.dataset(key).attrs:
                raise CNDBFormatError(f"Cannot discard per-frame attributes on {key}.")
            yield layout.read(key)
    else:
        step = max(1, 16 * 1024**2 // (layout.n * 3 * layout.dtype.itemsize))
        for begin in range(0, len(layout.ids), step):
            yield from layout.cube[begin:begin + step]


def _check_archive(src, staged, groups, old):
    from .access import ArchiveDirectory
    from .layout import Layout
    # Verify against a fresh on-disk directory, retaining one descriptor page.
    with Path(staged).open("rb") as handle:
        reader = ArchiveDirectory(handle, remote=False)
        entries = reader.catalog["trajectories"]
        if list(entries) != groups:
            raise CNDBFormatError("Repacked trajectory list mismatch.")
        for name, entry in entries.items():
            layout = Layout(src[name], old)
            series = reader.series_for(entry)
            if layout.ids != series.keys(None) or layout.dtype != series.dtype or layout.n != series.n:
                raise CNDBFormatError("Repacked trajectory metadata mismatch.")
            for i, expected in enumerate(_frames(layout)):
                actual = series.coordinates(i, None, None)
                if actual.tobytes() != expected.tobytes():
                    raise CNDBFormatError(f"Coordinate mismatch at {name}/{layout.ids[i]}.")


def _snapshot(obj, skip, seen, depth=0):
    """Snapshot only self-contained data; never follow external or shared links."""
    import h5py
    from .archive import MAX_PAGE
    from .layout import child
    address = h5py.h5o.get_info(obj.id).addr
    if address in seen or depth > 32:
        raise CNDBFormatError("Cannot copy cyclic, shared or excessively nested metadata.")
    seen.add(address)
    node = {"attrs": {}}
    for name, value in obj.attrs.items():
        dtype = obj.attrs.get_id(name).dtype
        if h5py.check_dtype(ref=dtype) or isinstance(value, h5py.Reference):
            raise CNDBFormatError("Cannot store HDF5 references as native annotations.")
        if name != "_index_offset":
            node["attrs"][name] = np.asarray(value, dtype=dtype)
    if isinstance(obj, h5py.Dataset):
        if (obj.shape is None or obj.nbytes > MAX_PAGE or h5py.check_dtype(ref=obj.dtype)
                or (obj.dtype.hasobject and h5py.check_string_dtype(obj.dtype) is None)):
            raise CNDBFormatError("Unsupported or oversized annotation dataset.")
        node["data"] = np.asarray(obj[()], dtype=obj.dtype)
    elif isinstance(obj, h5py.Group):
        node["children"] = {k: _snapshot(child(obj, k), (), seen, depth + 1) for k in obj if k not in skip}
    else:
        raise CNDBFormatError("Unsupported annotation object.")
    return node


def _binary_parts(layout, root, reserved, seen):
    """Separate the trajectory annotations from a flat file's global header."""
    prefix, numbers = _frame_info(layout)
    nested = layout.group.name != "/"
    if layout.cube is None and nested and layout.spatial.attrs:
        raise CNDBFormatError("Cannot discard spatial_position attributes.")
    skip = reserved | (set() if layout.cube is not None else set(layout.ids))
    tree = _snapshot(layout.group, skip, seen)
    if not nested:
        root["attrs"], tree["attrs"] = tree["attrs"], {}
        if "Header" in tree["children"]:
            root["children"]["Header"] = tree["children"].pop("Header")
    return prefix, numbers, tree


def _encode_series(layout, stream, numbers, prefix, *, adaptive=False):
    from .binary import TileWriter
    tiles = TileWriter(layout.n, adaptive=adaptive)
    with tiles.buffer:
        for frame in _frames(layout):
            tiles.append(frame)
        return tiles.finish(stream, numbers, prefix, layout.n, layout.dtype)


def _write_binary(src, path, names, old, reserved, version):
    from .archive import ADAPTIVE, NATIVE, NATIVE_SIZE, write_directory
    from .layout import Layout
    from .metadata import group, write_tree
    catalog = {"trajectories": {}}
    seen = set()
    root = _snapshot(src, set(names) | {"_index"}, seen) if names else group()
    with path.open("x+b") as stream:
        stream.write(bytes(NATIVE_SIZE))
        for name in names or ["/"]:
            layout = Layout(src[name], old)
            prefix, numbers, tree = _binary_parts(layout, root, reserved, seen)
            entry = _encode_series(layout, stream, numbers, prefix, adaptive=version == "5.1")
            write_tree(entry, stream, tree)
            catalog["trajectories"][name] = entry
        for key in ("format", "format_version", "_cndb_trajectories"):
            root["attrs"].pop(key, None)
        if "Header" in root["children"]:
            attrs = root["children"]["Header"]["attrs"]
            for key in ("index_compressed_nbytes", "index_object_count"):
                attrs.pop(key, None)
            attrs.update(format_version=version, indexed=True, frame_layout="tiled",
                         index_format="cndb-native", index_dataset="")
        write_tree(catalog, stream, root)
        write_directory(stream, ADAPTIVE if version == "5.1" else NATIVE, catalog)


def _restore_tree(tree, dest):
    for key, value in tree["attrs"].items():
        dest.attrs.create(key, value, dtype=value.dtype)
    for key, node in tree.get("children", {}).items():
        if "data" in node:
            data = node["data"]
            item = dest.create_dataset(key, data=data, dtype=data.dtype)
        else:
            item = dest.create_group(key)
        _restore_tree(node, item)


def _restore_binary(source, output, fast_start):
    """Return to conventional HDF5, with the same values, IDs and annotations."""
    import h5py
    from . import fast_start as fast
    from .access import ArchiveDirectory
    from .metadata import read_tree

    with Path(source).open("rb") as src, TemporaryDirectory(dir=output.parent, prefix=".cndb-") as directory:
        before = os.fstat(src.fileno())
        reader = ArchiveDirectory(src, remote=False)
        entries = reader.catalog["trajectories"]
        groups = list(entries)
        staged = Path(directory) / "staged.cndb"
        with h5py.File(staged, "x", userblock_size=fast.SIZE if fast_start else None) as out:
            _restore_tree(read_tree(reader.catalog, reader.read), out)
            out.attrs.update(format="cndb", format_version="4.0")
            if "Header" in out:
                out["Header"].attrs.update(format_version="4.0", indexed=False,
                                           frame_layout="packed", index_format="", index_dataset="")
            data = json.dumps(groups, separators=(",", ":")).encode("ascii")
            if groups != ["/"] and len(data) <= 32768:
                out.attrs["_cndb_trajectories"] = np.bytes_(data)
            # Keep frame tables together before allocating the contiguous cubes.
            for name, entry in entries.items():
                series = reader.binary_series(entry)
                dest = out.create_group(name) if name != "/" else out
                _restore_tree(read_tree(entry, reader.read), dest)
                # The descriptor was counted from coordinates; copied hints can be stale.
                count = series.missing_coordinate_rows
                if count is not None and not np.array_equal(dest.attrs.get("missing_coordinate_rows"), count):
                    dest.attrs["missing_coordinate_rows"] = count
                ids = series.ids
                if series.step:
                    ids = series.first + np.arange(series.count, dtype="<i8") * series.step
                table = dest.create_dataset("frame_ids", data=ids)
                if series.prefix:
                    table.attrs["prefix"] = series.prefix
                dest.create_dataset("coordinates", (series.count, series.n, 3), dtype=series.dtype)
            for name, entry in entries.items():
                series = reader.binary_series(entry)
                cube = out[name]["coordinates"]
                for row in range(series.count):
                    cube[row] = series.coordinates(row, None, None)
        with h5py.File(staged, "r") as check:
            _check_archive(check, source, groups, True)
        after = os.stat(source)
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns):
            raise CNDBFormatError("Source changed during native restoration.")
        if fast_start:
            fast.seal(staged)
        os.link(staged, output)
    return output
