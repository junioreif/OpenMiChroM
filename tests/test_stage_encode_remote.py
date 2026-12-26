"""Exercise the scratch workflow without a network connection."""
import hashlib
import os
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from scripts import stage_encode_remote as staging


pytestmark = pytest.mark.skipif(os.name != "posix", reason="Unix scratch staging")
ACCESSION = "ENCFF161DID"


@pytest.fixture
def remote(monkeypatch, tmp_path):
    with h5py.File(tmp_path / "tiny", "x") as h5:
        h5.attrs.update(format="cndb", format_version="1.0")
        h5["10"] = np.arange(9, dtype=np.float32).reshape(3, 3)
    payload = (tmp_path / "tiny").read_bytes()
    monkeypatch.setitem(staging.ORIGINALS, ACCESSION,
                        (len(payload), hashlib.md5(payload, usedforsecurity=False).hexdigest()))
    calls = []

    class FakeRangeFile:
        def __init__(self, url, timeout):
            self.size = len(payload)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def fetch(self, start, stop):
            calls.append(start)
            if len(calls) == 2:
                raise TimeoutError
            return payload[start:stop]

    monkeypatch.setattr(staging, "BLOCK", 512)
    monkeypatch.setattr(staging, "RangeFile", FakeRangeFile)
    monkeypatch.setattr(staging, "sleep", lambda seconds: None)
    return tmp_path.resolve(), payload, calls


def test_resume_verify_and_reuse(remote):
    folder, payload, calls = remote
    partial = folder / f"{ACCESSION}.cndb.part"
    partial.write_bytes(payload[:50])
    staging.stage(folder, ACCESSION)
    assert calls[:3] == [50, 562, 562]
    assert not partial.exists()
    assert (folder / f"{ACCESSION}.cndb").read_bytes() == payload
    assert not (folder / f"{ACCESSION}-4.0.cndb").exists()
    for version in ("2.1", "3.0"):
        target = folder / f"{ACCESSION}-{version}.cndb"
        with h5py.File(target) as h5:
            assert h5.attrs["format_version"] == version
    calls.clear()
    staging.stage(folder, ACCESSION)
    assert not calls
    target.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        staging.stage(folder, ACCESSION)
    assert target.read_bytes() == b"damaged"


def test_reject_symlinks_and_corrupted_source(remote):
    folder, payload, calls = remote
    partial = folder / f"{ACCESSION}.cndb.part"
    partial.symlink_to(folder / "tiny")
    with pytest.raises(ValueError, match="regular file"):
        staging.stage(folder, ACCESSION)
    assert not calls
    partial.unlink()
    partial.write_bytes(b"x" + payload[1:])
    with pytest.raises(ValueError, match="MD5 mismatch"):
        staging.stage(folder, ACCESSION)
    assert not list(folder.glob("*.cndb"))


def test_stage_v4_checks_space_and_reuses_source(remote, monkeypatch):
    folder, payload, calls = remote
    monkeypatch.setattr(staging.shutil, "disk_usage", lambda path: SimpleNamespace(free=3*len(payload)))
    with pytest.raises(OSError, match="Insufficient scratch"):
        staging.stage(folder, ACCESSION, include_v4=True)
    assert not calls
    staging.stage(folder, ACCESSION)
    calls.clear()
    staging.stage(folder, ACCESSION, include_v4=True)
    assert not calls
    with h5py.File(folder / f"{ACCESSION}-4.0.cndb") as h5:
        assert h5.attrs["format_version"] == "4.0"
        assert h5["coordinates"].chunks is None
        assert h5["coordinates"].compression is None
        np.testing.assert_array_equal(h5["coordinates"][0], np.arange(9).reshape(3, 3))


def test_require_designated_host(monkeypatch, remote):
    folder, _, calls = remote
    monkeypatch.setattr(staging.socket, "gethostname", lambda: "other")
    monkeypatch.setattr(sys, "argv", ["stage", ACCESSION, "--scratch", str(folder), "--execute-on", "node"])
    with pytest.raises(SystemExit):
        staging.main()
    assert not calls
