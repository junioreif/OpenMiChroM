"""Metadata and allocation contracts for selected structural conversions."""
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from OpenMiChroM.CndbTools import CndbTools
from OpenMiChroM.Converters import ndb_to_pdb
from OpenMiChroM._structural_io import converters
from OpenMiChroM._structural_io.readers import NDBTextReader


def two_chain_ndb(path):
    path.write_text(
        "MODEL 1\nCHROM 1 A1 C1 1 1 2 3 1 50000 0\n"
        "CHROM 2 B4 C2 1 4 5 6 1 50000 0\nENDMDL\nEND\n"
    )
    return path


@pytest.mark.parametrize("options", [{"frames": [1]}, {"max_memory_mb": 512}, {"max_frames": 1}])
def test_pdb_selection_preserves_typed_chromosome_identity(tmp_path, options):
    source = two_chain_ndb(tmp_path / "two-chain.ndb")
    pdb = ndb_to_pdb(source, tmp_path / "two-chain.pdb")
    normal = CndbTools.convert(pdb, tmp_path / "normal.ndb")
    selected = CndbTools.convert(pdb, tmp_path / "selected.ndb", **options)
    first, second = NDBTextReader(normal), NDBTextReader(selected)
    assert first.types == second.types == ["A1", "B4"]
    assert first.chain_ids == second.chain_ids == ["C1", "C2"]
    assert first.chain_indices == second.chain_indices == [1, 1]
    np.testing.assert_array_equal(first.get_coordinates(1), second.get_coordinates(1))
    np.testing.assert_array_equal(first.genomic_positions, second.genomic_positions)


def test_selected_pdb_writer_preserves_multiple_chains(tmp_path):
    source = two_chain_ndb(tmp_path / "two-chain.ndb")
    pdb = CndbTools.convert(source, tmp_path / "selected.pdb", frames=[1])
    result = CndbTools.convert(pdb, tmp_path / "roundtrip.ndb", frames=[1])
    reader = NDBTextReader(result)
    assert reader.types == ["A1", "B4"]
    assert reader.chain_ids == ["C1", "C2"]
    assert reader.chain_indices == [1, 1]


@pytest.mark.parametrize("invalid", ["duplicate", "topology", "nonfinite"])
def test_malformed_pdb_never_replaces_existing_output(tmp_path, invalid):
    atom = "ATOM      1  CA  ASP A   1       1.000   2.000   3.000  1.00  0.00           C\n"
    next_atom = atom.replace("1.000", "9.000")
    next_id = 2
    if invalid == "duplicate":
        next_id = 1
    elif invalid == "topology":
        next_atom += atom
    else:
        next_atom = atom.replace("1.000", "  nan")
    source = tmp_path / "invalid.pdb"
    source.write_text(f"MODEL 1\n{atom}ENDMDL\nMODEL {next_id}\n{next_atom}ENDMDL\nEND\n")
    output = tmp_path / "existing.cndb"
    output.write_bytes(b"previous output")
    with pytest.raises(ValueError):
        converters.convert_structure_file(source, output, overwrite=True)
    assert output.read_bytes() == b"previous output"


def hdf5_frames(path, *, nested=False, compressed=False):
    with h5py.File(path, "w") as h5:
        h5.attrs["format"] = "OpenMiChroM-CNDB"
        h5.attrs["format_version"] = "1.0.0"
        group = h5.create_group("replica1") if nested else h5
        group.create_dataset("types", data=np.zeros(1000, dtype="i4"))
        spatial = group.create_group("spatial_position") if nested else group
        for frame in range(1, 4):
            spatial.create_dataset(str(frame), data=np.full((1000, 3), frame, dtype="f8"),
                                   compression="gzip" if compressed else None)
    return path


@pytest.mark.parametrize("nested,compressed", [(False, False), (True, False), (True, True)])
def test_hdf5_selection_reads_only_requested_coordinate_window(tmp_path, nested, compressed):
    source = hdf5_frames(tmp_path / "large.cndb", nested=nested, compressed=compressed)
    reads = []
    original = h5py.Dataset.__getitem__

    def spy(dataset, key, *args, **kwargs):
        value = original(dataset, key, *args, **kwargs)
        if dataset.name.rsplit("/", 1)[-1].isdigit():
            reads.append((dataset.name, np.asarray(value).nbytes))
        return value

    with patch.object(h5py.Dataset, "__getitem__", spy):
        result = converters.convert_structure_file(source, tmp_path / "selected.cndb",
                    frames=[2], start=6, stop=7, max_memory_mb=0.001)
    prefix = "/replica1/spatial_position" if nested else ""
    assert reads == [(prefix + "/2", 12)]
    with h5py.File(result) as h5:
        np.testing.assert_array_equal(h5["2"][()], [[2, 2, 2]])
        np.testing.assert_array_equal(h5["_ndb_genomic_intervals"][()], [[300001, 350000]])


def test_hdf5_budget_fails_before_coordinate_allocation(tmp_path):
    source = hdf5_frames(tmp_path / "large.cndb")
    original = h5py.Dataset.__getitem__

    def reject_coordinate_read(dataset, key, *args, **kwargs):
        assert not dataset.name.strip("/").isdigit(), "Budget checked after coordinates were read"
        return original(dataset, key, *args, **kwargs)

    with patch.object(h5py.Dataset, "__getitem__", reject_coordinate_read):
        with pytest.raises(ValueError, match="above max_memory_mb"):
            converters.convert_structure_file(source, tmp_path / "output.cndb", max_memory_mb=.001)
    assert not (tmp_path / "output.cndb").exists()


def test_hdf5_vlen_metadata_uses_bounded_buffers(tmp_path):
    source = tmp_path / "long-type.cndb"
    with h5py.File(source, "w") as h5:
        h5.attrs["format_version"] = "1.0.0"
        h5.create_dataset("1", data=np.zeros((1, 3)))
        h5.create_dataset("types", data=["x" * 8192], dtype=h5py.string_dtype())
    reads = []
    original = h5py.Dataset.__getitem__

    def bounded_metadata_read(dataset, key, *args, **kwargs):
        value = original(dataset, key, *args, **kwargs)
        if dataset.name == "/types":
            size = sum(len(v) for v in value)
            reads.append(size)
            assert size <= 1024, "An oversized variable-length string was materialized"
        return value

    with patch.object(h5py.Dataset, "__getitem__", bounded_metadata_read):
        with pytest.raises(ValueError, match="above max_memory_mb"):
            converters.convert_structure_file(source, tmp_path / "output.cndb", max_memory_mb=.001)
    assert reads
    assert not (tmp_path / "output.cndb").exists()


def test_hdf5_default_metadata_is_budgeted_before_allocation(tmp_path):
    source = tmp_path / "coordinates-only.cndb"
    with h5py.File(source, "w") as h5:
        h5.attrs["format_version"] = "1.0.0"
        h5.create_dataset("1", shape=(10000, 3), dtype="f4")
    # Coordinates alone fit; the missing default intervals do not. Neither
    # the intervals nor the coordinate payload may be allocated first.
    with patch.object(converters.np, "empty", side_effect=AssertionError("Unbudgeted default array")), \
         patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError("Unbudgeted coordinate read")):
        with pytest.raises(ValueError, match="above max_memory_mb"):
            converters.convert_structure_file(source, tmp_path / "output.cndb", max_memory_mb=.14)
    assert not (tmp_path / "output.cndb").exists()


def test_hdf5_vlen_labels_are_not_truncated(tmp_path):
    source = tmp_path / "long-labels.cndb"
    label = "chromosome-" + "α" * 40
    with h5py.File(source, "w") as h5:
        h5.attrs["format_version"] = "1.0.0"
        h5.create_dataset("1", data=np.zeros((1, 3)))
        h5.create_dataset("types", data=["B4"], dtype=h5py.string_dtype())
        h5.create_dataset("_ndb_chain_ids", data=[label], dtype=h5py.string_dtype())
    result = converters.convert_structure_file(source, tmp_path / "output.cndb", max_memory_mb=.01)
    with h5py.File(result) as h5:
        assert list(h5["types"].asstr()[:]) == ["B4"]
        assert list(h5["_ndb_chain_ids"].asstr()[:]) == [label]


def test_text_guard_checks_whole_input_before_parser(tmp_path):
    source = two_chain_ndb(tmp_path / "text.ndb")
    with patch.object(converters, "_read_structure", side_effect=AssertionError("Parser must not run")):
        with pytest.raises(ValueError, match="Text inputs must fit in full"):
            converters.convert_structure_file(source, tmp_path / "output.cndb", frames=[1], stop=1,
                                              max_memory_mb=.001)
    assert not (tmp_path / "output.cndb").exists()


@pytest.mark.parametrize("budget", [-1, np.nan, np.inf])
def test_invalid_memory_budgets_are_rejected(tmp_path, budget):
    source = two_chain_ndb(tmp_path / "text.ndb")
    with pytest.raises(ValueError, match="finite and non-negative"):
        converters.convert_structure_file(source, tmp_path / "output.cndb", max_memory_mb=budget)


def test_hdf5_selected_loops_and_metadata_are_rebased(tmp_path):
    source = hdf5_frames(tmp_path / "annotated.cndb")
    with h5py.File(source, "a") as h5:
        h5.create_dataset("_ndb_chain_ids", data=[b"C2"] * 1000)
        h5.create_dataset("_ndb_chain_indices", data=np.arange(1, 1001))
        h5.create_dataset("_ndb_sigma", data=np.arange(1000) / 1000)
        h5.create_dataset("loops", data=[[1, 2], [7, 8], [8, 9]])
    result = converters.convert_structure_file(source, tmp_path / "selected.cndb", frames=[3, 1],
                                              start=6, stop=8)
    with h5py.File(result) as h5:
        assert sorted(k for k in h5 if k.isdigit()) == ["1", "3"]
        assert list(h5["_ndb_chain_ids"].asstr()[()]) == ["C2", "C2"]
        np.testing.assert_array_equal(h5["_ndb_chain_indices"][()], [7, 8])
        np.testing.assert_allclose(h5["_ndb_sigma"][()], [.006, .007])
        np.testing.assert_array_equal(h5["loops"][()], [[1, 2]])
