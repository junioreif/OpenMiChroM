"""Native simulation output: ownership, annotation and streaming guarantees."""
import numpy as np
import pytest

from OpenMiChroM.CndbTools import CndbTools
from OpenMiChroM.CustomReporter import SaveStructure
from tests.test_indexed_cndb_writer import _FakeState
from OpenMiChroM.test import _range_server


def make(folder, **options):
    return SaveStructure("sample", 1, mode="cndb5", folder=folder,
                         chains=[(0, 1, False), (2, 3, True)],
                         typeListLetter=["A1", "B1", "B2", "NA"], **options)


def test_native_chain_boundaries_and_annotations(tmp_path):
    intervals = np.arange(8, dtype=np.int64).reshape(4, 2)
    data = np.linspace(-1, 1, 12).reshape(4, 3)
    with make(tmp_path, genomic_positions=intervals, coordinate_dtype="float32") as reporter:
        reporter.report(None, _FakeState(data))
        reporter.report(None, _FakeState(data + 1))
        assert not list(tmp_path.glob("*.cndb"))
    reporter.close()
    with pytest.raises(ValueError, match="closed"):
        reporter.report(None, _FakeState(data))

    path = tmp_path / "sample_1.cndb"
    with _range_server(path) as (url, requests):
        with CndbTools().load(url) as reader:
            assert reader.types == ["B2", "NA"] and reader.format_version == "5.0"
            np.testing.assert_equal(reader.genomic_positions, intervals[2:])
            assert reader.trajectory_annotations["attrs"]["is_ring"].item()
            xyz = reader.xyz(frames=[1, 0], beadSelection=[1, 0, 1])
            assert xyz.dtype == np.float32
            np.testing.assert_equal(xyz, np.stack((data + 1, data)).astype("f4")[:, [3, 2, 3]])
        assert requests
    with CndbTools.open(path, annotations=False) as reader:
        assert reader.trajectory_annotations is None and not reader.types
    # Annotations can be restored to a conventional HDF5 group.
    import h5py
    restored = CndbTools.repack(path, tmp_path / "copy.h5", version="4.0")
    with h5py.File(restored) as hdf:
        assert hdf.attrs["coordinate_units"] == "nanometer"
        np.testing.assert_equal(hdf["genomic_position"][:], intervals[2:])


@pytest.mark.parametrize("reason", ["empty", "broken", "interrupted", "collision", "exists"])
def test_no_partial_or_replaced_chains(tmp_path, reason):
    state = _FakeState(np.ones((4, 3)))
    existing = tmp_path / "sample_1.cndb"
    if reason == "exists":
        existing.write_bytes(b"prior")
        with pytest.raises(FileExistsError):
            make(tmp_path)
    elif reason == "empty":
        make(tmp_path).close()
    elif reason == "broken":
        reporter = make(tmp_path)
        reporter.report(None, state)
        with pytest.raises(ValueError):
            reporter.report(None, _FakeState(np.zeros((3, 3))))
        reporter.close()
    elif reason == "interrupted":
        with pytest.raises(RuntimeError):
            with make(tmp_path) as reporter:
                reporter.report(None, state)
                raise RuntimeError("interrupted")
    else:
        with pytest.raises(FileExistsError):
            with make(tmp_path) as reporter:
                reporter.report(None, state)
                existing.write_bytes(b"prior")
    if reason in ("exists", "collision"):
        assert existing.read_bytes() == b"prior"
        assert list(tmp_path.iterdir()) == [existing]
    else:
        assert not list(tmp_path.iterdir())


def test_decline_inconsistent_settings(tmp_path):
    with pytest.raises(ValueError, match="directory"):
        make(tmp_path, indexed=False)
    with pytest.raises(ValueError, match="integer genomic positions"):
        make(tmp_path, genomic_positions=np.zeros((4, 2)))
    with make(tmp_path, metadata=False) as reporter:
        reporter.report(None, _FakeState(np.zeros((4, 3))))
    with CndbTools.open(tmp_path / "sample_0.cndb") as reader:
        assert reader.types == ["A1", "B1"]
        assert reader.trajectory_annotations["attrs"] == {}
