"""Small loopback fixtures for the measurement harness, not latency measurements."""
import json
import os
import threading

import h5py
import numpy as np
import pytest

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.embedded_writer import write_embedded_index
from OpenMiChroM._cndb_stream.exceptions import LegacyCNDBVersionWarning
from scripts import benchmark_cndb_remote_versions as bench
from scripts.serve_cndb_benchmark import serve

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Unix scratch server")


@pytest.fixture
def archives(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "sample.cndb"
    with h5py.File(original, "x") as h:
        for trajectory in (bench.GROUP, "replica2_chr1"):
            group = h.create_group(trajectory)
            group["types"] = [b"A1", b"B2"] * 64
            group["genomic_position"] = np.arange(256).reshape(128, 2)
            frames = group.create_group("spatial_position")
            for frame in range(1, 13):
                frames[str(frame)] = np.arange(384, dtype="f4").reshape(128, 3) + frame
    write_embedded_index(original)
    monkeypatch.setitem(bench.COUNTS, "sample", (2, 12))
    monkeypatch.setitem(bench.ORIGINALS, "sample", (original.stat().st_size, None))
    with pytest.warns(LegacyCNDBVersionWarning):
        for ver in ("2.1", "3.0", "4.0"):
            CndbTools.repack(original, f"sample-{ver}.cndb", version=ver)
    return [path.name for path in tmp_path.glob("*.cndb")]


def run(files, *, separate_links=False, repeats=3, **kwargs):
    with serve(files) as (server, url):
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            links = {"original": url + "sample.cndb", "2.1": url + "sample-2.1.cndb",
                     "3.0": url + "sample-3.0.cndb", "4.0": url + "sample-4.0.cndb"}
            with pytest.warns(LegacyCNDBVersionWarning):
                report = bench.compare("sample", links if separate_links else url,
                                       repeats=repeats, warm=1, **kwargs)
            assert url not in json.dumps(report)
            return report
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("include_v4", [False, True])
def test_paired_frames_and_index_timing(archives, include_v4):
    report = run(archives, include_v4=include_v4, separate_links=include_v4)
    assert report["trajectories"] == 2
    expected = {"original", "2.1", "3.0"}
    if include_v4:
        expected.add("4.0")
    assert set(report["summary"]) == expected
    ids = [row["ids"] for row in report["trials"]["original"]]
    regions = [row["region_id"] for row in report["trials"]["original"]]
    singles = [row["single_frame_id"] for row in report["trials"]["original"]]
    assert sorted(sum(ids, []) + regions + singles) == list(range(1, 13))
    for rows in report["trials"].values():
        assert [row["ids"] for row in rows] == ids
        assert [row["region_id"] for row in rows] == regions
        assert [row["single_frame_id"] for row in rows] == singles
        for row in rows:
            assert 0 <= row["index_lookup_s"] <= row["open_s"] <= row["cold_s"]
            assert 0 < row["cold_bytes"] <= row["total_bytes"]
            assert row["cold_requests"] == row["open_requests"] + row["first_read_requests"]
            assert row["total_requests"] == row["cold_requests"] + sum(row["warm_requests"]) + row["region_requests"]
            assert row["total_bytes"] == row["cold_bytes"] + sum(row["warm_bytes"]) + row["region_bytes"]
            assert row["region_beads"] == 100 and row["region_payload_bytes"] == 1200
            assert row["region_s"] >= 0
            assert row["index_payload_bytes"] > 0
            assert row["index_transfer_requests"] == 1
            assert row["index_transfer_s"] >= 0 and row["single_frame_s"] >= 0
            assert row["single_frame_bytes"] > 0 and row["single_frame_requests"] > 0
    for version in ("3.0", "4.0") if include_v4 else ("3.0",):
        assert report["summary"][version]["index_payload_bytes"]["median"] == 12 * 8
    if include_v4:
        assert report["summary"]["4.0"]["region_requests"]["median"] == 1
        assert report["summary"]["4.0"]["region_bytes"]["median"] == 1200


def test_random_trajectories_are_paired(archives):
    report = run(archives, trajectory=None, include_v4=True, repeats=2)
    expected = [row["trajectory"] for row in report["trials"]["original"]]
    assert set(expected) == {bench.GROUP, "replica2_chr1"}
    for rows in report["trials"].values():
        assert [row["trajectory"] for row in rows] == expected
        assert [row["frame_bytes"] for row in rows] == [128 * 12] * 2


def test_reject_incomplete_archive_even_outside_selected_trajectory(archives):
    with h5py.File("sample-3.0.cndb", "r+") as h:
        del h["replica2_chr1"]
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        run(archives)


def test_reject_coordinate_mismatch(archives):
    with h5py.File("sample-3.0.cndb", "r+") as h:
        h[bench.GROUP]["coordinates"][:] = -1
    with pytest.raises(AssertionError):
        run(archives)


def test_no_local_benchmark_path(tmp_path):
    with pytest.raises(ValueError, match="HTTP"):
        bench.compare("sample", str(tmp_path))
    with pytest.raises(ValueError, match="staged copies"):
        bench.compare("sample", None, include_v4=True)


@pytest.mark.parametrize("annotations", [False, True])
def test_hybrid_and_binary_archives_are_paired(archives, annotations):
    from scripts import benchmark_cndb_archives as arc
    for version in ("4.0S", "4.1", "5.0"):
        path = f"sample-{version}.cndb"
        CndbTools.repack("sample-4.0.cndb", path, version=version.rstrip("S"),
                         fast_start=version == "4.0S")
        archives.append(path)
    with serve(archives) as (server, url):
        thread = threading.Thread(target=server.serve_forever, args=(0.02,))
        thread.start()
        try:
            head, *rows = arc.compare("sample", url, random_count=1, fixed_count=3,
                                      warm=2, seed=615, annotations=annotations)
            links = arc.links(url, "sample")
            retry = list(arc.compare("sample", links, random_count=1, fixed_count=3,
                                     warm=2, seed=615, annotations=annotations, first=3))
        finally:
            server.shutdown()
            thread.join()
    assert retry[-1]["ids"] == rows[-1]["ids"]
    assert head["groups"] == 2 and len(rows) == 4
    assert url not in json.dumps([head, rows])
    assert len({next(iter(row["entries"])) for row in rows}) == 4
    for row in rows:
        assert len(set(row["ids"])) == 5
        for version, stats in row["entries"].items():
            assert stats["frame_bytes"] == 128 * 3 * 4
            assert len(stats["warm_s"]) == len(stats["warm_bytes"]) == 2
            if version == "3.0":
                assert stats["index_payload_bytes"] == 12 * 8
                continue
            expected = 2 if version == "4.1" else 1
            assert stats["index_transfer_requests"] == expected
            assert stats["single_requests"] == expected + 1
            if not annotations:
                assert stats["open_requests"] == expected
            assert stats["region_requests"] == 1
            assert stats["warm_requests"] == [1, 1]
