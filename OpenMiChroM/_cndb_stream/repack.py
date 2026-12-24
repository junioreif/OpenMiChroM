"""Stage a lossless CNDB copy without modifying or replacing the input."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .exceptions import CNDBFormatError
from .layout import Layout, child, format_info, frame_name, packed, trajectory_names

_RESERVED = {"_index", "_cndb_offsets", "coordinates", "frame_ids", "spatial_position"}


def _copy_metadata(source, dest, skip, seen):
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


def _write(layout, dest, version, compression):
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
    nested = dest.name != "/"
    if version == "2.1":
        parent = dest.create_group("spatial_position") if nested else dest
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
        options = {"compression": "gzip", "shuffle": True} if compression else {}
        cube = dest.create_dataset("coordinates", (len(ids), layout.n, 3), dtype=layout.dtype,
                                   chunks=(1, min(layout.n, 8192), 3), **options)
        for i, key in enumerate(ids):
            if layout.cube is None and layout.dataset(key).attrs:
                raise CNDBFormatError(f"Cannot discard per-frame attributes on {key}.")
            cube[i] = layout.read(key)
    if prefix:
        table.attrs["prefix"] = prefix


def repack_cndb(source, output, *, version, compression=True):
    """Write a verified 2.1 or 3.0 copy. Neither source nor output is overwritten."""
    if version not in ("2.1", "3.0"):
        raise ValueError("Choose version='2.1' or '3.0'.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".cndb-") as directory, h5py.File(source, "r") as src:
        staged = Path(directory) / "staged.cndb"
        old = packed(format_info(src))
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
        with h5py.File(staged, "x") as out:
            seen = set()
            skip = set(names) | {"_index"}
            if not names:
                skip.update(_RESERVED)
                skip.update(k for k in src if frame_name(k))
            _copy_metadata(src, out, skip, seen)
            for name in groups:
                group = out.create_group(name) if names else out
                if names:
                    _copy_metadata(src[name], group, _RESERVED, seen)
                _write(Layout(src[name], old), group, version, compression)
            out.attrs.update(format="cndb", format_version=version)
            if "Header" in out:
                header = out["Header"].attrs
                for k in ("index_compressed_nbytes", "index_object_count"):
                    if k in header:
                        del header[k]
                header.update(format_version=version, indexed=version == "2.1",
                              frame_layout=("packed" if version == "3.0" else
                                            "nested_trajectories" if names else "root_numeric_frames"),
                              index_format="cndb-offsets" if version == "2.1" else "",
                              index_dataset="_cndb_offsets" if version == "2.1" else "")
        with h5py.File(staged, "r") as check:
            for name in groups:
                a, b = Layout(src[name], old), Layout(check[name], version == "3.0")
                if a.ids != b.ids or a.dtype != b.dtype or a.n != b.n:
                    raise CNDBFormatError("Repacked trajectory metadata mismatch.")
                for key in a.ids:
                    if a.read(key).tobytes() != b.read(key).tobytes():
                        raise CNDBFormatError(f"Coordinate mismatch at {name}/{key}.")
        os.link(staged, output)
    return output
