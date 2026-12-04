"""GRO selection fidelity and race-safe text publication contracts."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from OpenMiChroM.CndbTools import CndbTools
from OpenMiChroM.Converters import ndb_to_pdb
import OpenMiChroM.Converters as converters
from OpenMiChroM._structural_io.readers import NDBTextReader


def _gro_atom(residue, code, serial, x):
    return f"{residue:5d}{'ChrA':<5}{code:>5}{serial:5d}{x:8.3f}{0.:8.3f}{0.:8.3f}\n"


def _gro_frame(*, offset=0., changed=False):
    codes = ["ZA", "LB", "OA", "FB"]
    if changed:
        codes[0], codes[1] = codes[1], codes[0]
    rows = "".join(_gro_atom(residue, code, serial, serial + offset)
                   for serial, (residue, code) in enumerate(zip([1, 2, 1, 2], codes), 1))
    return "two chromosomes\n4\n" + rows + "10.0 10.0 10.0\n"


def _gro(path, *, changed=False):
    path.write_text(_gro_frame() + _gro_frame(offset=10., changed=changed))
    return path


def _ndb(path):
    path.write_text("MODEL 1\nCHROM 1 A1 C1 1 1 2 3 1 50000 0\nENDMDL\nEND\n")
    return path


@pytest.mark.parametrize("options", [
    {"frames": [1]}, {"max_frames": 1}, {"max_memory_mb": 512},
    {"start": 0}, {"stop": 4},
])
def test_gro_selection_preserves_canonical_types_chains_and_intervals(tmp_path, options):
    source = _gro(tmp_path / "input.gro")
    baseline = NDBTextReader(CndbTools.convert(source, tmp_path / "baseline.ndb"))
    selected = NDBTextReader(CndbTools.convert(source, tmp_path / "selected.ndb", **options))
    assert selected.types == baseline.types == ["A1", "B4", "A2", "B1"]
    assert selected.chain_ids == baseline.chain_ids == ["C1", "C1", "C2", "C2"]
    assert selected.chain_indices == baseline.chain_indices == [1, 2, 1, 2]
    np.testing.assert_array_equal(selected.genomic_positions, baseline.genomic_positions)
    np.testing.assert_array_equal(selected.get_coordinates(1), baseline.get_coordinates(1))


def test_gro_selection_retains_frame_ids_and_window_metadata_in_cndb(tmp_path):
    source = _gro(tmp_path / "input.gro")
    output = CndbTools.convert(source, tmp_path / "selected.cndb", frames=[2, 1], start=1, stop=3)
    with h5py.File(output) as handle:
        assert list(handle["types"].asstr()[:]) == ["B4", "A2"]
        assert list(handle["_ndb_chain_ids"].asstr()[:]) == ["C1", "C2"]
        np.testing.assert_array_equal(handle["_ndb_chain_indices"][:], [2, 1])
        np.testing.assert_array_equal(handle["_ndb_genomic_intervals"][:], [[50001, 100000], [1, 50000]])
        np.testing.assert_array_equal(handle["1"][:], [[2., 0., 0.], [3., 0., 0.]])
        np.testing.assert_array_equal(handle["2"][:], [[12., 0., 0.], [13., 0., 0.]])


@pytest.mark.parametrize("options", [{}, {"frames": [1]}, {"frames": [1, 2]}, {"max_memory_mb": 512}])
def test_gro_changed_bead_identity_is_rejected_before_output_changes(tmp_path, options):
    source = _gro(tmp_path / "invalid.gro", changed=True)
    destination = tmp_path / "existing.ndb"
    destination.write_text("previous result")
    with pytest.raises(ValueError, match="identities"):
        CndbTools.convert(source, destination, overwrite=True, **options)
    assert destination.read_text() == "previous result"


@pytest.mark.parametrize("suffix", [".pdb", ".loops"])
def test_text_outputs_reject_existing_broken_symlink_without_creating_other_outputs(tmp_path, suffix):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    blocked = output.with_suffix(suffix)
    blocked.symlink_to(tmp_path / "missing-target")
    with pytest.raises(FileExistsError):
        ndb_to_pdb(source, output)
    assert blocked.is_symlink()
    other = output.with_suffix(".loops" if suffix == ".pdb" else ".pdb")
    assert not other.exists()
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("suffix", [".pdb", ".loops"])
def test_text_outputs_reject_files_created_while_staging(tmp_path, monkeypatch, suffix):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    blocked = output.with_suffix(suffix)
    original = converters._temporary_path

    def concurrent_creation(destination):
        if destination == output:
            blocked.write_text("concurrent result")
        return original(destination)

    monkeypatch.setattr(converters, "_temporary_path", concurrent_creation)
    with pytest.raises(FileExistsError):
        ndb_to_pdb(source, output)
    assert blocked.read_text() == "concurrent result"
    other = output.with_suffix(".loops" if suffix == ".pdb" else ".pdb")
    assert not other.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_text_publication_checks_absence_atomically(tmp_path, monkeypatch):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    original = converters.os.link

    def concurrent_creation(staged, destination):
        Path(destination).write_text("concurrent result")
        return original(staged, destination)

    monkeypatch.setattr(converters.os, "link", concurrent_creation)
    with pytest.raises(FileExistsError):
        ndb_to_pdb(source, output, write_loops=False)
    assert output.read_text() == "concurrent result"
    assert not list(tmp_path.glob(".*.tmp"))


def test_staging_failure_preserves_all_existing_outputs(tmp_path, monkeypatch):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    sidecar = output.with_suffix(".loops")
    output.write_text("existing result")
    sidecar.write_text("existing loops")
    original = converters._temporary_path

    def fail_second_stage(destination):
        if destination == sidecar:
            raise OSError("Unable to stage sidecar")
        return original(destination)

    monkeypatch.setattr(converters, "_temporary_path", fail_second_stage)
    with pytest.raises(OSError, match="Unable to stage sidecar"):
        ndb_to_pdb(source, output, overwrite=True)
    assert output.read_text() == "existing result"
    assert sidecar.read_text() == "existing loops"
    assert not list(tmp_path.glob(".*.tmp"))


def test_multi_output_collision_never_rolls_back_a_concurrent_replacement(tmp_path, monkeypatch):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    sidecar = output.with_suffix(".loops")
    original = converters.os.link

    def concurrent_creation(staged, destination):
        if destination == sidecar:
            # Another process replaces the earlier published output and
            # creates the sidecar before this writer can publish its sidecar.
            replacement = tmp_path / "replacement"
            replacement.write_text("concurrent primary result")
            replacement.replace(output)
            sidecar.write_text("concurrent sidecar")
        return original(staged, destination)

    monkeypatch.setattr(converters.os, "link", concurrent_creation)
    with pytest.raises(FileExistsError, match="already published outputs were retained"):
        ndb_to_pdb(source, output)
    assert output.read_text() == "concurrent primary result"
    assert sidecar.read_text() == "concurrent sidecar"
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("kind", ["regular", "broken-symlink", "live-symlink"])
def test_overwrite_true_replaces_outputs_not_symlink_targets(tmp_path, kind):
    source = _ndb(tmp_path / "source.ndb")
    output = tmp_path / "result.pdb"
    sidecar = output.with_suffix(".loops")
    target = tmp_path / "unrelated-target"
    if kind == "regular":
        output.write_text("old result")
    else:
        if kind == "live-symlink":
            target.write_text("unrelated data")
        output.symlink_to(target)
    sidecar.write_text("old loops")
    ndb_to_pdb(source, output, overwrite=True)
    assert output.is_file() and not output.is_symlink()
    assert output.read_text().startswith("TITLE     source\n")
    assert "ATOM      1  A1  ASP A   1" in output.read_text()
    assert sidecar.read_text() == ""
    if kind == "live-symlink":
        assert target.read_text() == "unrelated data"
    elif kind == "broken-symlink":
        assert not target.exists()
    assert not list(tmp_path.glob(".*.tmp"))
