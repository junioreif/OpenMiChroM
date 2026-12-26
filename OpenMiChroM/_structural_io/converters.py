"""Small structural file converters for OpenMiChroM.

The converters here are intentionally conservative and local-file only. They
support small interoperability tasks among simple NDB, CNDB/HDF5, PDB,
GROMACS GRO, and supported SpaceWalk/SW-style layouts without downloading
remote files.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable
from urllib.parse import urlparse

import h5py
import numpy as np

from OpenMiChroM._cndb_stream.embedded_writer import (
    finalize_cndb_header,
    initialize_cndb_header,
    write_embedded_index,
)
from OpenMiChroM._cndb_stream.utils import sort_frame_ids
from OpenMiChroM._cndb_stream.index import _file_format_metadata
from OpenMiChroM._cndb_stream.version import validate_format_metadata
from OpenMiChroM._pdb_fields import validate_pdb_fields
from OpenMiChroM.Converters import (
    _chain_local_indices, _chain_to_chromosome, _chromosome_to_chain,
    _parse_gro as _parse_annotated_gro,
    _parse_pdb as _parse_annotated_pdb,
)

from .detect import detect_structural_file
from .readers import NDBTextReader


TYPE_TO_RESIDUE = {
    "A1": "ASP",
    "A2": "GLU",
    "B1": "HIS",
    "B2": "LYS",
    "B3": "ARG",
    "B4": "LEU",
    "NA": "ASN",
    "UN": "GLY",
}
RESIDUE_TO_TYPE = {
    "ASP": "A1",
    "GLU": "A2",
    "HIS": "B1",
    "LYS": "B2",
    "ARG": "B3",
    "LEU": "B4",
    "ASN": "NA",
    "GLY": "UN",
}
NUMERIC_TYPE_TO_LABEL = {
    0: "A1",
    1: "A2",
    2: "B1",
    3: "B2",
    4: "B3",
    5: "B4",
    6: "NA",
}


@dataclass
class StructureTrajectory:
    """Small in-memory representation used by local converters."""

    frames: "OrderedDict[str, np.ndarray]"
    types: list[str]
    genomic_positions: np.ndarray | None = None
    title: str = "Converted by OpenMiChroM"
    chain_ids: list[str] | None = None
    chain_indices: list[int] | None = None
    sigma: np.ndarray | None = None
    loops: np.ndarray | None = None

    @property
    def n_beads(self) -> int:
        if self.types:
            return len(self.types)
        if self.frames:
            first = next(iter(self.frames.values()))
            return int(first.shape[0])
        return 0


def convert_structure_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    input_format: str = "auto",
    output_format: str | None = None,
    trajectory: str | None = None,
    indexed: bool = True,
    metadata: bool = True,
    frames: int | str | Iterable[int | str] | None = None,
    start: int | None = None,
    stop: int | None = None,
    max_frames: int | None = None,
    max_memory_mb: float | None = 512,
    allow_large: bool = False,
    overwrite: bool = False,
    pdb_atom_name: str = "CA",
    pdb_residue_name: str | None = None,
    pdb_chain_id: str = "A",
    pdb_element: str = "C",
) -> Path:
    """Convert a small local structural trajectory file.

    Supported conversions are simple local ``ndb -> cndb``, ``cndb -> ndb``,
    ``ndb -> pdb``, simple ``pdb/gro -> ndb/cndb``, supported HDF5
    ``sw/swb -> ndb``, and simple text SpaceWalk ``sw/spw`` conversions.
    Remote URLs are rejected because conversion is intentionally a local-file
    operation. Existing outputs require ``overwrite=True``. The source is
    never overwritten; the destination changes only after a successful write.
    """

    input_value = str(input_path)
    if _is_url(input_value):
        raise ValueError("Structural conversion is local-file only; remote URLs are not downloaded.")
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    resolved_input = _resolve_input_format(input_path, input_format)
    resolved_output = _resolve_output_format(output_path, output_format)
    if resolved_output is None:
        raise ValueError("Specify output_path or output_format for conversion.")
    if output_path is None:
        output_path = input_path.with_suffix(f".{resolved_output}")
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve() or (
        output_path.exists() and input_path.samefile(output_path)
    ):
        raise ValueError("Source and output paths must be different.")
    if os.path.lexists(output_path) and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Pass overwrite=True to replace it.")

    # Validate the budget before opening a parser. HDF5 selection is applied
    # on disk; the small text parsers require a conservative full-input guard.
    _check_memory_bytes(0, max_memory_mb=max_memory_mb, allow_large=allow_large)
    selection = dict(frames=frames, start=start, stop=stop, max_frames=max_frames)
    from OpenMiChroM._cndb_stream.access import archive_path
    from OpenMiChroM._cndb_stream.archive import NATIVE
    if resolved_input == "cndb" and archive_path(input_path, (NATIVE,)):
        trajectory_data, _ = _read_binary(
            input_path, trajectory=trajectory, **selection,
            max_memory_mb=max_memory_mb, allow_large=allow_large,
        )
    elif resolved_input in {"cndb", "hdf5", "sw"} and h5py.is_hdf5(input_path):
        trajectory_data = _read_hdf5(
            input_path, trajectory=trajectory, **selection,
            max_memory_mb=max_memory_mb, allow_large=allow_large,
        )
    else:
        _check_text_input_budget(input_path, max_memory_mb=max_memory_mb, allow_large=allow_large)
        trajectory_data = _read_structure(input_path, resolved_input, trajectory=trajectory)
        _validate_structure(trajectory_data)
        # The full text payload must satisfy the budget even when selecting a
        # small result. Checking only the result would hide parser allocations.
        _check_memory_budget(trajectory_data, max_memory_mb=max_memory_mb, allow_large=allow_large)
        trajectory_data = _select_structure(trajectory_data, **selection)
    _validate_structure(trajectory_data)
    _check_memory_budget(
        trajectory_data,
        max_memory_mb=max_memory_mb,
        allow_large=allow_large,
    )
    if resolved_output not in {"cndb", "ndb", "pdb", "sw"}:
        raise ValueError(
            f"Unsupported output format {resolved_output!r}. "
            "Supported outputs are 'cndb', 'ndb', 'pdb', and 'sw'."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent, prefix=".openmichrom-") as tempdir:
        staged = Path(tempdir) / output_path.name
        if resolved_output == "cndb":
            _write_cndb(trajectory_data, staged, indexed=indexed, metadata=metadata)
        elif resolved_output == "ndb":
            _write_ndb(trajectory_data, staged)
        elif resolved_output == "pdb":
            _write_pdb(
                trajectory_data, staged, atom_name=pdb_atom_name,
                residue_name=pdb_residue_name, chain_id=pdb_chain_id, element=pdb_element,
            )
        else:
            _write_text_spacewalk(trajectory_data, staged)
        if overwrite:
            os.replace(staged, output_path)
        else:
            # Publish a complete file only if the destination is still absent.
            os.link(staged, output_path)
    return output_path


def _read_structure(path: Path, input_format: str, *, trajectory: str | None) -> StructureTrajectory:
    if input_format == "ndb":
        return _read_ndb(path)
    if input_format == "pdb":
        return _read_pdb(path)
    if input_format == "gro":
        return _read_gro(path)
    if input_format == "sw":
        info = detect_structural_file(path)
        if info.detected_hdf5:
            return _read_hdf5(path, trajectory=trajectory)
        if info.detected_spacewalk:
            return _read_text_spacewalk(path)
        raise ValueError(f"Unsupported SpaceWalk layout in {path}.")
    if input_format in {"cndb", "hdf5"}:
        return _read_hdf5(path, trajectory=trajectory)
    raise ValueError(
        f"Unsupported input format {input_format!r}. "
        "Supported inputs are 'ndb', 'pdb', 'gro', 'cndb', 'hdf5', 'sw', 'spw', and 'swb'."
    )


def _read_ndb(path: Path) -> StructureTrajectory:
    reader = NDBTextReader(path)
    frames: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for frame_id in reader.frame_ids:
        frames[frame_id] = reader.get_coordinates(frame_id).astype(np.float32, copy=False)
    genomic_positions = reader.genomic_positions
    return StructureTrajectory(
        frames=frames,
        types=[_normalize_type_label(value) for value in reader.types],
        genomic_positions=genomic_positions,
        title=path.stem,
        chain_ids=reader.chain_ids,
        chain_indices=reader.chain_indices,
        sigma=np.asarray(reader.sigma, dtype=np.float64),
        loops=np.asarray(reader.loops, dtype=np.int64).reshape(-1, 2),
    )


def _read_pdb(path: Path) -> StructureTrajectory:
    # Use the same validated, annotation-aware parser as pdb_to_ndb. Options
    # such as frames= must not silently select a different type/chain mapping.
    data = _parse_annotated_pdb(path, resolution=50_000, genomic_start=1,
                              sigma=0.0, scale=1.0, types=None, loops=None)
    return StructureTrajectory(
        frames=OrderedDict((str(frame), coords) for frame, coords in zip(data.frame_ids, data.coordinates)),
        types=data.types,
        genomic_positions=data.genomic_intervals,
        title=path.stem,
        chain_ids=data.chain_ids,
        chain_indices=data.chain_indices,
        sigma=data.sigma,
        loops=data.loops,
    )


def _read_gro(path: Path) -> StructureTrajectory:
    # Selections must retain the same legacy atom codes, chain boundaries and
    # per-frame identity validation as the public gro_to_ndb converter.
    data = _parse_annotated_gro(
        path, resolution=50_000, genomic_start=1, chromosome=None,
        sigma=0.0, scale=1.0, types=None, loops=None,
    )
    return StructureTrajectory(
        frames=OrderedDict((str(frame), coords) for frame, coords in zip(data.frame_ids, data.coordinates)),
        types=data.types,
        genomic_positions=data.genomic_intervals,
        title=data.metadata.get("title", path.stem),
        chain_ids=data.chain_ids,
        chain_indices=data.chain_indices,
        sigma=data.sigma,
        loops=data.loops,
    )


def _read_text_spacewalk(path: Path) -> StructureTrajectory:
    """Read a simple trace-style SpaceWalk text file.

    The supported dialect uses a tab- or space-delimited form:
    ``##format=sw1 ...``, an optional ``chromosome start end x y z`` header,
    ``trace N`` frame markers, and rows containing chromosome/start/end plus
    Cartesian coordinates. SpaceWalk text rows do not carry OpenMiChroM type
    labels, so converted beads are assigned ``UN``.
    """

    frames: "OrderedDict[str, np.ndarray]" = OrderedDict()
    first_genomic: list[tuple[int, int]] = []
    first_chains: list[str] = []
    current_frame: str | None = None
    current_coords: list[list[float]] = []
    current_genomic: list[tuple[int, int]] = []
    current_chains: list[str] = []
    title = path.stem

    def commit() -> None:
        nonlocal current_frame, current_coords, current_genomic, first_genomic
        if current_frame is None or not current_coords:
            return
        frame_key = str(int(current_frame))
        coords = np.array(current_coords, dtype=np.float32)
        if frames and coords.shape[0] != next(iter(frames.values())).shape[0]:
            raise ValueError(
                f"Inconsistent bead count in SpaceWalk file {path}: "
                f"frame {frame_key} has {coords.shape[0]} beads."
            )
        if frame_key in frames:
            raise ValueError(f"Duplicate SpaceWalk trace {frame_key} in {path}.")
        if first_genomic and (first_genomic != current_genomic or first_chains != current_chains):
            raise ValueError(f"Inconsistent chromosomal intervals in SpaceWalk trace {frame_key} of {path}.")
        frames[frame_key] = coords
        if not first_genomic:
            first_genomic = list(current_genomic)
            first_chains.extend(current_chains)

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            lower = stripped.lower()
            if stripped.startswith("##"):
                title = _spacewalk_title_from_header(stripped, default=title)
                continue
            if lower.startswith("#"):
                continue
            if lower.startswith("chromosome"):
                continue
            if lower.startswith("trace"):
                commit()
                parts = stripped.split()
                trace_index = len(frames)
                if len(parts) > 1:
                    try:
                        trace_index = int(float(parts[1]))
                    except ValueError:
                        trace_index = len(frames)
                current_frame = str(trace_index + 1)
                current_coords = []
                current_genomic = []
                current_chains = []
                continue

            if current_frame is None:
                current_frame = str(len(frames) + 1)
                current_coords = []
                current_genomic = []
            try:
                parsed = _parse_spacewalk_row(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Could not parse SpaceWalk row {line_number} in {path}: {stripped}"
                ) from exc
            current_genomic.append((parsed["start"], parsed["end"]))
            current_chains.append(_chromosome_to_chain(parsed["chromosome"]))
            current_coords.append([parsed["x"], parsed["y"], parsed["z"]])

    commit()
    if not frames:
        raise ValueError(f"No trace coordinate rows were found in SpaceWalk file {path}.")

    n_beads = next(iter(frames.values())).shape[0]
    genomic = np.array(first_genomic, dtype=np.int64) if first_genomic else _default_genomic_positions(n_beads)
    return StructureTrajectory(
        frames=frames,
        types=["UN"] * n_beads,
        genomic_positions=genomic,
        title=title,
        chain_ids=first_chains,
        chain_indices=_chain_local_indices(first_chains),
    )


def _read_binary(path, *, trajectory=None, frames=None, start=None, stop=None, max_frames=None,
                 max_memory_mb=512, allow_large=False, dtype=np.float32):
    """Apply selections before reading native tiles; keep optional NDB fields."""
    from contextlib import closing
    from OpenMiChroM._cndb_stream.access import open_paged
    from OpenMiChroM._cndb_stream.archive import MAX_PAGE
    from OpenMiChroM._cndb_stream.metadata import read_tree

    with closing(open_paged(path, remote=False, trajectory=trajectory, annotations=False)) as view:
        keys = _normalize_frame_selection(view.frame_ids, frames)
        if max_frames is not None:
            if int(max_frames) < 0:
                raise ValueError("max_frames must be non-negative.")
            keys = keys[:int(max_frames)]
        begin, end = _normalize_bead_window(view.n_beads, start, stop)
        if not keys or begin == end:
            raise ValueError("A converted structure must include at least one frame and one bead.")
        size = len(keys) * (end - begin) * 3 * np.dtype(dtype).itemsize
        budget = dict(max_memory_mb=max_memory_mb, allow_large=allow_large)
        _check_memory_bytes(size, **budget)
        limit = (MAX_PAGE if allow_large or max_memory_mb is None else
                 int(float(max_memory_mb) * 1024**2) - size)
        _check_memory_bytes(size + view.entry["metadata"][1], **budget)
        children = read_tree(view.entry, view.read, limit)["children"]
        arrays = {k: v["data"] for k, v in children.items() if "data" in v}
        _check_memory_bytes(size + sum(a.nbytes for a in arrays.values()), **budget)

        def beads(key, columns=None):
            if key not in arrays:
                return None
            shape = (view.n_beads,) if columns is None else (view.n_beads, columns)
            if arrays[key].shape != shape:
                raise ValueError(f"Invalid binary CNDB annotation {key!r}.")
            return arrays[key][begin:end]

        labels = beads("types")
        genomic = beads("_ndb_genomic_intervals", 2)
        if genomic is None:
            genomic = beads("genomic_position", 2)
        chains = beads("_ndb_chain_ids")
        indices = beads("_ndb_chain_indices")
        loops = arrays.get("loops")
        if loops is not None:
            if loops.ndim != 2 or loops.shape[1] != 2:
                raise ValueError("Binary CNDB loops must have shape (n_loops, 2).")
            if begin or end != view.n_beads:
                loops = loops[((loops > begin) & (loops <= end)).all(axis=1)] - begin
        result = StructureTrajectory(
            frames=OrderedDict(),
            types=([_normalize_type_label(v) for v in labels] if labels is not None
                   else ["UN"] * (end - begin)),
            genomic_positions=genomic, title=view.current_trajectory or path.stem,
            chain_ids=[_normalize_type_label(v) for v in chains] if chains is not None else None,
            chain_indices=indices.tolist() if indices is not None else None,
            sigma=beads("_ndb_sigma"), loops=loops,
        )
        root = read_tree(view.catalog, view.read, limit)
        attrs = root["children"].get("Header", {}).get("attrs", {}) | root["attrs"]
        metadata = {k: attrs[k].item() for k in ("title", "name", "genome") if k in attrs}
        if genomic is None and (begin or end != view.n_beads):
            result.genomic_positions = _default_genomic_positions(end - begin) + begin * 50_000
        _check_memory_bytes(size + _estimated_payload_bytes(result), **budget)
        result.frames = OrderedDict(
            (key, view.get_coordinates(key, begin, end).astype(dtype, copy=False)) for key in keys
        )
        return result, metadata


def _read_hdf5(path: Path, *, trajectory: str | None, frames=None, start=None,
               stop=None, max_frames=None, max_memory_mb=512, allow_large=False) -> StructureTrajectory:
    """Plan and budget the selected arrays before reading coordinate payloads."""
    with h5py.File(path, "r") as h5:
        from OpenMiChroM._cndb_stream.layout import Layout, packed, trajectory_names
        meta = validate_format_metadata(_file_format_metadata(h5), source=str(path))
        cube = None
        simple_frames = _root_frame_ids(h5)
        if packed(meta):
            names = trajectory_names(h5, True)
            if not names and trajectory is not None:
                raise ValueError("Root coordinates have no named trajectory.")
            title = _select_trajectory(names, trajectory) if names else path.stem
            group = h5[title] if names else h5
            cube = Layout(group, True)
            frame_ids = cube.ids
        elif simple_frames:
            group, spatial, frame_ids, title = h5, h5, simple_frames, path.stem
        else:
            trajectory_names = _nested_trajectory_names(h5)
            if not trajectory_names:
                raise ValueError(f"Unsupported HDF5 structural layout in {path}.")
            selected = _select_trajectory(trajectory_names, trajectory)
            group = h5[selected]
            spatial = group["spatial_position"]
            frame_ids = _group_frame_ids(spatial)
            title = selected
        if not frame_ids or len({_model_number(key) for key in frame_ids}) != len(frame_ids):
            raise ValueError("HDF5 coordinate models must have unique numeric identifiers.")
        n_beads = cube.n if cube else spatial[frame_ids[0]].shape[0]
        if not cube:
            for frame_id in frame_ids:
                dataset = spatial[frame_id]
                if dataset.shape != (n_beads, 3) or dataset.dtype.kind not in "fiu":
                    raise ValueError(f"Invalid coordinate shape or dtype in HDF5 frame {frame_id!r}.")
        selected_ids = _normalize_frame_selection(frame_ids, frames)
        if max_frames is not None:
            if int(max_frames) < 0:
                raise ValueError("max_frames must be non-negative.")
            selected_ids = selected_ids[:int(max_frames)]
        begin, end = _normalize_bead_window(n_beads, start, stop)
        count = end - begin
        if not selected_ids or count == 0:
            raise ValueError("A converted structure must include at least one frame and one bead.")

        # Convert directly in HDF5: do not create an entire source array and
        # then cast/slice it in NumPy. The selected coordinate dtype is float32.
        coordinate_bytes = len(selected_ids) * count * 3 * 4
        _check_memory_bytes(coordinate_bytes, max_memory_mb=max_memory_mb, allow_large=allow_large)
        metadata_bytes = 0

        def read_beads(name, columns=None):
            nonlocal metadata_bytes
            if name not in group:
                return None
            dataset = group[name]
            expected = (n_beads,) if columns is None else (n_beads, columns)
            if not isinstance(dataset, h5py.Dataset) or dataset.shape != expected:
                raise ValueError(f"HDF5 metadata {name!r} must have shape {expected}.")
            estimated = count * (columns or 1) * max(dataset.dtype.itemsize, 8)
            _check_memory_bytes(coordinate_bytes + metadata_bytes + estimated,
                                max_memory_mb=max_memory_mb, allow_large=allow_large)
            if dataset.dtype.kind == "O":
                string_type = h5py.check_string_dtype(dataset.dtype)
                if string_type is None or columns is not None:
                    raise ValueError(f"HDF5 metadata {name!r} must contain scalar numeric values or strings.")
                # A variable-length dtype's itemsize only describes pointers,
                # not the string payload. Convert inside HDF5 into bounded
                # buffers and grow until no entry could have been truncated.
                # This never materializes an arbitrarily large vlen entry.
                width = 16
                while True:
                    _check_memory_bytes(coordinate_bytes + metadata_bytes + count * width,
                                        max_memory_mb=max_memory_mb, allow_large=allow_large)
                    values = dataset.astype(h5py.string_dtype(string_type.encoding, width))[begin:end]
                    if all(len(value) < width for value in values):
                        break
                    del values
                    width *= 2
            else:
                values = dataset[begin:end]
            metadata_bytes += values.nbytes
            _check_memory_bytes(coordinate_bytes + metadata_bytes,
                                max_memory_mb=max_memory_mb, allow_large=allow_large)
            return values

        types_raw = read_beads("types")
        if types_raw is None:
            _check_memory_bytes(coordinate_bytes + metadata_bytes + 2 * count,
                                max_memory_mb=max_memory_mb, allow_large=allow_large)
            metadata_bytes += 2 * count
            types = ["UN"] * count
        else:
            types = [_normalize_type_label(v) for v in types_raw]
        genomic = None
        for name in ("_ndb_genomic_intervals", "genomic_position"):
            if name in group:
                genomic = read_beads(name, 2)
                break
        if genomic is None:
            # Reserve both the resulting intervals and the temporary arange
            # before generating default metadata for a metadata-free input.
            _check_memory_bytes(coordinate_bytes + metadata_bytes + 24 * count,
                                max_memory_mb=max_memory_mb, allow_large=allow_large)
            genomic = np.empty((count, 2), dtype=np.int64)
            genomic[:, 0] = np.arange(begin, end, dtype=np.int64)
            genomic[:, 0] *= 50_000
            genomic[:, 0] += 1
            genomic[:, 1] = genomic[:, 0]
            genomic[:, 1] += 49_999
            metadata_bytes += genomic.nbytes
        chain_raw = read_beads("_ndb_chain_ids")
        chains = [_normalize_type_label(v) for v in chain_raw] if chain_raw is not None else None
        indices = read_beads("_ndb_chain_indices")
        sigma = read_beads("_ndb_sigma")
        loops = None
        if "loops" in group:
            dataset = group["loops"]
            if not isinstance(dataset, h5py.Dataset) or len(dataset.shape) != 2 or dataset.shape[1] != 2:
                raise ValueError("HDF5 loops must have shape (n_loops, 2).")
            # Loop metadata is small in supported inputs; reject oversized
            # metadata before reading it, rather than hiding it behind a slice.
            loop_bytes = dataset.size * max(dataset.dtype.itemsize, 8)
            _check_memory_bytes(coordinate_bytes + metadata_bytes + loop_bytes,
                                max_memory_mb=max_memory_mb, allow_large=allow_large)
            loops = np.asarray(dataset[()], dtype=np.int64)
            keep = ((loops > begin) & (loops <= end)).all(axis=1)
            loops = loops[keep] - begin
        result = StructureTrajectory(
            frames=OrderedDict(), types=types, genomic_positions=genomic, title=title,
            chain_ids=chains, chain_indices=indices.tolist() if indices is not None else None,
            sigma=sigma, loops=loops,
        )
        _check_memory_bytes(coordinate_bytes + _estimated_payload_bytes(result),
                            max_memory_mb=max_memory_mb, allow_large=allow_large)
        result.frames = OrderedDict(
            (frame_id, cube.read(frame_id, begin, end, np.float32) if cube else
             spatial[frame_id].astype(np.float32)[begin:end, :])
            for frame_id in selected_ids
        )
        return result


def _write_cndb(
    trajectory: StructureTrajectory,
    output_path: Path,
    *,
    indexed: bool,
    metadata: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dtype = _first_frame_dtype(trajectory)
    with h5py.File(output_path, "w") as h5:
        if metadata:
            initialize_cndb_header(
                h5,
                n_beads=trajectory.n_beads,
                coordinate_dtype=dtype,
                indexed=indexed,
            )
        h5.create_dataset("types", data=np.array([label.encode("utf-8") for label in trajectory.types]))
        if trajectory.genomic_positions is not None:
            h5.create_dataset("_ndb_genomic_intervals", data=_genomic_positions_or_default(trajectory))
        if trajectory.chain_ids is not None:
            encoded_chains = [chain.encode("utf-8") for chain in trajectory.chain_ids]
            chain_dtype = h5py.string_dtype("utf-8", max(1, max(map(len, encoded_chains))))
            h5.create_dataset("_ndb_chain_ids", data=np.asarray(encoded_chains, dtype=chain_dtype))
        if trajectory.chain_indices is not None:
            h5.create_dataset("_ndb_chain_indices", data=trajectory.chain_indices)
        if trajectory.sigma is not None:
            h5.create_dataset("_ndb_sigma", data=trajectory.sigma)
        if trajectory.loops is not None and len(trajectory.loops):
            h5.create_dataset("loops", data=trajectory.loops)
        for frame_id, coords in trajectory.frames.items():
            h5.create_dataset(_numeric_frame_name(frame_id), data=np.asarray(coords))
        if metadata:
            finalize_cndb_header(
                h5,
                n_frames=len(trajectory.frames),
                n_beads=trajectory.n_beads,
                coordinate_dtype=dtype,
                indexed=indexed,
            )
        h5.flush()
    if indexed:
        write_embedded_index(output_path)


def _write_ndb(trajectory: StructureTrajectory, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    genomic = _genomic_positions_or_default(trajectory)
    chains = trajectory.chain_ids or ["C1"] * trajectory.n_beads
    chain_indices = trajectory.chain_indices or _chain_local_indices(chains)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("HEADER    NDB File generated by OpenMiChroM\n")
        handle.write(f"TITLE     {trajectory.title}\n")
        chain_types = {}
        for chain, label in zip(chains, trajectory.types):
            chain_types.setdefault(chain, []).append(label)
        for chain, labels in chain_types.items():
            for index in range(0, len(labels), 23):
                handle.write(f"SEQCHR {1 + index // 23:3d} {chain:4s} {len(labels):5d}  "
                             f"{' '.join(labels[index:index + 23])}\n")
        for frame_id, coords in trajectory.frames.items():
            handle.write(f"MODEL { _model_number(frame_id) }\n")
            for bead_index, row in enumerate(np.asarray(coords), start=1):
                type_label = trajectory.types[bead_index - 1] if bead_index - 1 < len(trajectory.types) else "UN"
                start, end = genomic[bead_index - 1]
                chain = chains[bead_index - 1]
                chain_index = chain_indices[bead_index - 1]
                sigma = trajectory.sigma[bead_index - 1] if trajectory.sigma is not None else 0.0
                handle.write(
                    "CHROM "
                    f"{bead_index:9d} {type_label:>2} {chain} {chain_index:9d} "
                    f"{float(row[0]):10.3f} {float(row[1]):10.3f} {float(row[2]):10.3f} "
                    f"{int(start):10d} {int(end):10d} {sigma:.6f}\n"
                )
            handle.write("ENDMDL\n")
        if trajectory.loops is not None:
            for first, second in trajectory.loops:
                handle.write(f"LOOPS {first:8d} {second:8d}\n")
        handle.write("END\n")


def _write_pdb(
    trajectory: StructureTrajectory,
    output_path: Path,
    *,
    atom_name: str = "CA",
    residue_name: str | None = None,
    chain_id: str = "A",
    element: str = "C",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atom_name = _pdb_atom_name(atom_name)
    residue_override = _pdb_residue_name(residue_name) if residue_name is not None else None
    chain_id = _pdb_chain_id(chain_id)
    element = _pdb_element(element)
    validate_pdb_fields(
        (_model_number(frame_id) for frame_id in trajectory.frames),
        trajectory.frames.values(),
        trajectory.chain_indices or range(1, trajectory.n_beads + 1), trajectory.n_beads,
    )
    chains = trajectory.chain_ids or ["C1"] * trajectory.n_beads
    indices = trajectory.chain_indices or _chain_local_indices(chains)
    ordered_chains = list(dict.fromkeys(chains))
    alphabet = chain_id + "".join(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789" if c != chain_id)
    if len(ordered_chains) > len(alphabet):
        raise ValueError("PDB output supports at most 62 distinct chains.")
    chain_map = dict(zip(ordered_chains, alphabet))
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"TITLE     {trajectory.title}\n")
        for chain, character in chain_map.items():
            handle.write(f"REMARK 900 OPENMICHROM CHAIN {character} {chain}\n")
        for frame_id, coords in trajectory.frames.items():
            handle.write(f"MODEL     {_model_number(frame_id):4d}\n")
            serial = 1
            for bead_index, row in enumerate(np.asarray(coords), start=1):
                type_label = trajectory.types[bead_index - 1] if bead_index - 1 < len(trajectory.types) else "UN"
                residue = residue_override or TYPE_TO_RESIDUE.get(type_label, "GLY")
                character = chain_map[chains[bead_index - 1]]
                chain_index = indices[bead_index - 1]
                handle.write(
                    f"ATOM  {serial:5d} {atom_name:^4s} {residue:>3s} {character:1s}{chain_index:4d}    "
                    f"{float(row[0]):8.3f}{float(row[1]):8.3f}{float(row[2]):8.3f}"
                    f"  1.00  0.00          {element:>2s}\n"
                )
                serial += 1
            handle.write("ENDMDL\n")
        handle.write("END\n")


def _write_text_spacewalk(trajectory: StructureTrajectory, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    genomic = _genomic_positions_or_default(trajectory)
    title = _spacewalk_safe_field(trajectory.title)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"##format=sw1 name={title}\n")
        handle.write("chromosome\tstart\tend\tx\ty\tz\n")
        for frame_id, coords in trajectory.frames.items():
            handle.write(f"trace {_spacewalk_trace_number(frame_id)}\n")
            for bead_index, row in enumerate(np.asarray(coords), start=1):
                start, end = genomic[bead_index - 1]
                chain = trajectory.chain_ids[bead_index - 1] if trajectory.chain_ids else "C1"
                handle.write(
                    f"chr{_chain_to_chromosome(chain)}\t"
                    f"{int(start)}\t{int(end)}\t"
                    f"{float(row[0]):.6f}\t{float(row[1]):.6f}\t{float(row[2]):.6f}\n"
                )


def _select_structure(
    trajectory: StructureTrajectory,
    *,
    frames: int | str | Iterable[int | str] | None,
    start: int | None,
    stop: int | None,
    max_frames: int | None,
) -> StructureTrajectory:
    frame_ids = list(trajectory.frames.keys())
    selected_ids = _normalize_frame_selection(frame_ids, frames)
    if max_frames is not None:
        if int(max_frames) < 0:
            raise ValueError("max_frames must be non-negative.")
        selected_ids = selected_ids[: int(max_frames)]

    start_row, stop_row = _normalize_bead_window(trajectory.n_beads, start, stop)
    if not selected_ids or start_row == stop_row:
        raise ValueError("A converted structure must include at least one frame and one bead.")
    if selected_ids == frame_ids and start_row == 0 and stop_row == trajectory.n_beads:
        return trajectory

    selected_frames: "OrderedDict[str, np.ndarray]" = OrderedDict()
    for frame_id in selected_ids:
        selected_frames[frame_id] = np.asarray(trajectory.frames[frame_id])[start_row:stop_row].copy()

    genomic = _genomic_positions_or_default(trajectory)[start_row:stop_row].copy()
    types = list(trajectory.types[start_row:stop_row])
    loops = trajectory.loops
    if loops is not None:
        # LOOPS endpoints are one-based bead numbers in the original trajectory.
        keep = ((loops > start_row) & (loops <= stop_row)).all(axis=1)
        loops = loops[keep] - start_row
    return StructureTrajectory(
        frames=selected_frames,
        types=types,
        genomic_positions=genomic,
        title=trajectory.title,
        chain_ids=trajectory.chain_ids[start_row:stop_row] if trajectory.chain_ids is not None else None,
        chain_indices=trajectory.chain_indices[start_row:stop_row] if trajectory.chain_indices is not None else None,
        sigma=trajectory.sigma[start_row:stop_row] if trajectory.sigma is not None else None,
        loops=loops,
    )


def _normalize_frame_selection(
    available: list[str],
    frames: int | str | Iterable[int | str] | None,
) -> list[str]:
    if frames is None:
        return list(available)
    available_by_model = {str(_model_number(frame_id)): frame_id for frame_id in available}
    if isinstance(frames, str):
        raw_values = [part.strip() for part in frames.split(",") if part.strip()]
    elif isinstance(frames, (int, np.integer)):
        raw_values = [str(int(frames))]
    else:
        raw_values = [str(int(value)) if isinstance(value, (int, np.integer)) else str(value) for value in frames]

    normalized: list[str] = []
    for value in raw_values:
        if not _is_frame_id(value):
            raise ValueError(f"Invalid frame identifier: {value!r}.")
        frame_id = available_by_model.get(str(_model_number(str(value))))
        if frame_id is None:
            raise ValueError(f"Frame {value!r} not found. Available frame IDs include: {available[:10]}")
        if frame_id in normalized:
            raise ValueError(f"Duplicate frame in conversion selection: {value!r}.")
        normalized.append(frame_id)
    return normalized


def _normalize_bead_window(n_beads: int, start: int | None, stop: int | None) -> tuple[int, int]:
    start_row = 0 if start is None else int(start)
    stop_row = int(n_beads) if stop is None else int(stop)
    if start_row < 0:
        raise ValueError("start must be non-negative.")
    if stop_row < start_row:
        raise ValueError("stop must be greater than or equal to start.")
    if stop_row > int(n_beads):
        raise ValueError(f"stop={stop_row} exceeds bead count {n_beads}.")
    return start_row, stop_row


def _check_memory_budget(
    trajectory: StructureTrajectory,
    *,
    max_memory_mb: float | None,
    allow_large: bool,
) -> None:
    _check_memory_bytes(_estimated_payload_bytes(trajectory),
                        max_memory_mb=max_memory_mb, allow_large=allow_large)


def _check_memory_bytes(estimated: int, *, max_memory_mb, allow_large: bool) -> None:
    if max_memory_mb is not None and (not np.isfinite(float(max_memory_mb)) or float(max_memory_mb) < 0):
        raise ValueError("max_memory_mb must be finite and non-negative, or None.")
    if allow_large or max_memory_mb is None:
        return
    limit = int(float(max_memory_mb) * 1024 * 1024)
    if estimated > limit:
        raise ValueError(
            "Estimated converted coordinate payload or parser workspace is "
            f"{estimated / 1024 / 1024:.3f} MiB, above max_memory_mb={max_memory_mb}. "
            "Use frames/start/stop for HDF5 inputs, or pass allow_large=True. "
            "Text inputs must fit in full before selection."
        )


def _check_text_input_budget(path: Path, *, max_memory_mb, allow_large: bool) -> None:
    # Text parsers retain Python records as well as coordinate arrays. Use a
    # conservative full-input workspace estimate BEFORE constructing them.
    # This is an allocation guard, not a hard bound on Python/HDF5 process RSS.
    _check_memory_bytes(16 * path.stat().st_size,
                        max_memory_mb=max_memory_mb, allow_large=allow_large)


def _estimated_payload_bytes(trajectory: StructureTrajectory) -> int:
    frame_bytes = sum(int(np.asarray(coords).nbytes) for coords in trajectory.frames.values())
    genomic = trajectory.genomic_positions
    genomic_bytes = int(np.asarray(genomic).nbytes) if genomic is not None else 0
    # Type labels are tiny compared with coordinates, but count them so the
    # estimate remains honest for small fixtures.
    type_bytes = sum(len(label.encode("utf-8")) for label in trajectory.types)
    metadata_bytes = sum(np.asarray(value).nbytes for value in
                         (trajectory.chain_indices, trajectory.sigma, trajectory.loops) if value is not None)
    chain_bytes = sum(len(chain.encode()) for chain in trajectory.chain_ids or [])
    return frame_bytes + genomic_bytes + type_bytes + metadata_bytes + chain_bytes


def _validate_structure(trajectory: StructureTrajectory) -> None:
    """Reject inconsistent or nonfinite models before writing any output."""
    n_beads = trajectory.n_beads
    if not trajectory.frames or not n_beads:
        raise ValueError("A converted structure must include at least one frame and one bead.")
    if len({_model_number(key) for key in trajectory.frames}) != len(trajectory.frames):
        raise ValueError("Coordinate models must have unique numeric identifiers.")
    for frame_id, coordinates in trajectory.frames.items():
        if coordinates.shape != (n_beads, 3) or not np.isfinite(coordinates).all():
            raise ValueError(f"Frame {frame_id!r} must contain {n_beads} finite 3D coordinates.")
    _genomic_positions_or_default(trajectory)
    for value in (trajectory.chain_ids, trajectory.chain_indices, trajectory.sigma):
        if value is not None and len(value) != n_beads:
            raise ValueError("Per-bead metadata must match the coordinate bead count.")


def _resolve_input_format(path: Path, input_format: str) -> str:
    if input_format != "auto":
        return _normalize_format(input_format)
    suffix_format = _format_from_suffix(path)
    if suffix_format in {"pdb", "gro"}:
        return suffix_format
    info = detect_structural_file(path)
    if info.detected_text_ndb:
        return "ndb"
    if info.detected_spacewalk:
        return "sw"
    if info.detected_hdf5 or info.layout == "cndb-binary-v5":
        return info.file_type if info.file_type != "unknown" else "hdf5"
    return suffix_format


def _resolve_output_format(output_path: str | Path | None, output_format: str | None) -> str | None:
    # SWB is a readable binary HDF5 layout, not a spelling of our text writer.
    # Check both values so an explicit format cannot create mislabeled files.
    if ((output_path is not None and Path(output_path).suffix.lower() == ".swb")
            or (output_format is not None and output_format.lower().lstrip(".") == "swb")):
        raise ValueError("Cannot write binary SpaceWalk (.swb); use .sw or .spw for text output.")
    if output_format is not None:
        return _normalize_format(output_format)
    if output_path is None:
        return None
    return _format_from_suffix(Path(output_path))


def _normalize_format(value: str) -> str:
    text = value.lower().lstrip(".")
    if text in {"swb", "spw", "spacewalk", "spacewalk-text"}:
        return "sw"
    if text in {"h5", "hdf5"}:
        return "hdf5"
    return text


def _format_from_suffix(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    return _normalize_format(suffix)


def _is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https", "ftp"}


def _root_frame_ids(h5: h5py.File) -> list[str]:
    return sort_frame_ids(
        [
            name
            for name, obj in h5.items()
            if isinstance(obj, h5py.Dataset)
            and _is_frame_id(name)
            and len(obj.shape) == 2
            and int(obj.shape[1]) == 3
        ]
    )


def _group_frame_ids(group: h5py.Group) -> list[str]:
    return sort_frame_ids(
        [
            name
            for name, obj in group.items()
            if isinstance(obj, h5py.Dataset)
            and _is_frame_id(name)
            and len(obj.shape) == 2
            and int(obj.shape[1]) == 3
        ]
    )


def _nested_trajectory_names(h5: h5py.File) -> list[str]:
    return sorted(
        name
        for name, obj in h5.items()
        if isinstance(obj, h5py.Group)
        and "spatial_position" in obj
        and isinstance(obj["spatial_position"], h5py.Group)
    )


def _select_trajectory(names: list[str], trajectory: str | None) -> str:
    if trajectory is not None:
        if trajectory not in names:
            raise ValueError(f"Trajectory {trajectory!r} not found. Available trajectories: {names}")
        return trajectory
    if len(names) == 1:
        return names[0]
    raise ValueError(f"Multiple trajectories are available; specify trajectory=. Available: {names}")


def _is_frame_id(value: str) -> bool:
    text = str(value)
    return text.isdigit() or (text.startswith("t_") and text[2:].isdigit())


def _numeric_frame_name(frame_id: str) -> str:
    text = str(frame_id)
    if text.startswith("t_") and text[2:].isdigit():
        return text[2:]
    if text.isdigit():
        return text
    return str(_model_number(text))


def _model_number(frame_id: str) -> int:
    text = str(frame_id)
    if text.startswith("t_") and text[2:].isdigit():
        return int(text[2:])
    if text.isdigit():
        return int(text)
    return 1


def _read_types_dataset(dataset: h5py.Dataset) -> list[str]:
    values = np.asarray(dataset[()]).reshape(-1)
    return [_normalize_type_label(value) for value in values]


def _normalize_type_label(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.integer):
        return NUMERIC_TYPE_TO_LABEL.get(int(value), "UN")
    if isinstance(value, (int, np.int64, np.int32)):
        return NUMERIC_TYPE_TO_LABEL.get(int(value), "UN")
    return str(value)


def _default_genomic_positions(n_beads: int) -> np.ndarray:
    return np.array(
        [[index * 50000 + 1, (index + 1) * 50000] for index in range(int(n_beads))],
        dtype=np.int64,
    )


def _genomic_positions_or_default(trajectory: StructureTrajectory) -> np.ndarray:
    if trajectory.genomic_positions is None:
        return _default_genomic_positions(trajectory.n_beads)
    genomic = np.asarray(trajectory.genomic_positions, dtype=np.int64)
    if genomic.shape != (trajectory.n_beads, 2):
        raise ValueError(f"Expected genomic intervals of shape ({trajectory.n_beads}, 2), got {genomic.shape}.")
    return genomic


def _first_frame_dtype(trajectory: StructureTrajectory) -> str:
    if not trajectory.frames:
        return "float32"
    return str(next(iter(trajectory.frames.values())).dtype)


def _parse_pdb_atom_line(line: str) -> dict[str, Any]:
    try:
        return {
            "residue": line[17:20].strip() or "GLY",
            "x": float(line[30:38]),
            "y": float(line[38:46]),
            "z": float(line[46:54]),
        }
    except ValueError:
        parts = line.split()
        residue = parts[3] if len(parts) > 3 else "GLY"
        for start in (6, 5, max(0, len(parts) - 6)):
            try:
                return {
                    "residue": residue,
                    "x": float(parts[start]),
                    "y": float(parts[start + 1]),
                    "z": float(parts[start + 2]),
                }
            except (IndexError, ValueError):
                continue
    raise ValueError(f"Could not parse PDB ATOM line: {line.rstrip()}")


def _parse_gro_atom_line(line: str) -> dict[str, Any]:
    try:
        return {
            "residue": line[5:10].strip() or "GLY",
            "x": float(line[20:28]),
            "y": float(line[28:36]),
            "z": float(line[36:44]),
        }
    except (ValueError, IndexError):
        parts = line.split()
        if len(parts) >= 6:
            residue_token = parts[0]
            residue = "".join(character for character in residue_token if character.isalpha()) or "GLY"
            try:
                return {
                    "residue": residue[-5:],
                    "x": float(parts[3]),
                    "y": float(parts[4]),
                    "z": float(parts[5]),
                }
            except (ValueError, IndexError):
                pass
    raise ValueError(f"Could not parse GRO atom line: {line.rstrip()}")


def _parse_spacewalk_row(line: str) -> dict[str, Any]:
    parts = line.split()
    if len(parts) < 6:
        raise ValueError("SpaceWalk rows require chromosome, start, end, x, y, z fields.")
    return {
        "chromosome": parts[0],
        "start": int(float(parts[1])),
        "end": int(float(parts[2])),
        "x": float(parts[3]),
        "y": float(parts[4]),
        "z": float(parts[5]),
    }


def _spacewalk_title_from_header(line: str, *, default: str) -> str:
    for token in line[2:].split():
        if token.startswith("name="):
            value = token.split("=", 1)[1].strip()
            return value or default
    return default


def _spacewalk_trace_number(frame_id: str) -> int:
    return max(0, _model_number(frame_id) - 1)


def _spacewalk_safe_field(value: str) -> str:
    text = str(value).strip().replace("\t", "_").replace("\n", "_")
    return text.replace(" ", "_") or "converted"


def _pdb_atom_name(value: str) -> str:
    text = str(value).strip() or "CA"
    if len(text) > 4:
        raise ValueError("PDB atom name must be at most 4 characters.")
    return text[:4]


def _pdb_residue_name(value: str) -> str:
    text = str(value).strip().upper() or "GLY"
    if len(text) > 3:
        raise ValueError("PDB residue name must be at most 3 characters.")
    return text[:3]


def _pdb_chain_id(value: str) -> str:
    text = str(value).strip() or "A"
    if len(text) != 1:
        raise ValueError("PDB chain ID must be exactly 1 character.")
    return text


def _pdb_element(value: str) -> str:
    text = str(value).strip().upper() or "C"
    if len(text) > 2:
        raise ValueError("PDB element must be at most 2 characters.")
    return text[:2]
