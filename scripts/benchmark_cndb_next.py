"""Compare cold opens and nonsequential reads; never request a full ENCODE file."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from OpenMiChroM import CndbTools

SOURCES = {
    "ENCFF161DID": "7f75d816-342a-4b49-adbd-aaa499dc5201",
    "ENCFF837YND": "4f20cd70-8d00-4794-88f0-9cd6ecbbf059",
}
GROUP = "replica1_chr1"
FRAMES = [7312, 1, 9999, 427, 5023, 10, 100, 1000]


def read(url, **options):
    start = perf_counter()
    with CndbTools.from_remote(url, trajectory=GROUP, **options) as tool:
        opened = perf_counter()
        stats = tool.stream_stats()
        data, times = [], []
        for frame in FRAMES:
            t = perf_counter()
            data.append(tool.xyz(frames=[frame])[0])
            times.append(perf_counter() - t)
        total = tool.stream_stats()
        result = dict(open_s=opened-start, first_s=opened-start+times[0],
                      open_bytes=stats["bytes_read"],
                      reads_s=times, total_bytes=total["bytes_read"], frames=tool.Nframes)
        return result, data, tool


def capture(folder, name, url):
    result, data, tool = read(url, strategy="embedded")
    print(name, "baseline", json.dumps(result), flush=True)
    with h5py.File(folder / (name + ".cndb"), "x") as h:
        group = h.create_group(GROUP)
        group["types"] = np.asarray(tool.types, dtype="S")
        group["genomic_position"] = tool.genomic_positions
        frames = group.create_group("spatial_position")
        for fid, xyz in zip(FRAMES, data):
            frames[str(fid)] = xyz
    return result


def compare(folder, name, url, options):
    result, data, tool = read(url, **options)
    with h5py.File(folder / (name + ".cndb")) as h:
        group = h[GROUP]
        for key, frame in zip(FRAMES, data):
            expected = group["spatial_position"][str(key)]
            if frame.shape != expected.shape or frame.tobytes() != expected[:].tobytes():
                raise ValueError(f"{name}: coordinate mismatch at {key}")
        np.testing.assert_array_equal(tool.types, group["types"].asstr()[:])
        np.testing.assert_array_equal(tool.genomic_positions, group["genomic_position"][:])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--accession", choices=SOURCES, help="Run just one ENCODE file")
    parser.add_argument("--directories", action="store_true",
                        help="Add a loopback directory / live source comparison to an existing run.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    sources = {args.accession: SOURCES[args.accession]} if args.accession else SOURCES
    if not args.directories:
        args.folder.mkdir(parents=True, exist_ok=False)
    elif not all((args.folder / (name + ".cndb")).exists() for name in sources):
        parser.error("Capture the two reference files first.")
    from tests.test_cndbtools_stream import _serve_directory
    rows = []
    def record(name, method, result):
        row = dict(accession=name, method=method, **result)
        print(json.dumps(row), flush=True)
        rows.append(row)
        report = "directory-results.json" if args.directories else "results.json"
        (args.folder / report).write_text(json.dumps(dict(
            trajectory=GROUP, frames=FRAMES, runs=rows), indent=2) + "\n")

    for name, uid in sources.items():
        url = f"https://encode-public.s3.amazonaws.com/2023/02/02/{uid}/{name}.cndb"
        if args.directories:
            target = args.folder / (name + ".cndi")
            start = perf_counter()
            CndbTools.build_remote_index(url, target, trajectory=GROUP, timeout=60)
            generation = perf_counter() - start
            with _serve_directory(args.folder) as server:
                for _ in range(args.repeat):
                    result = compare(args.folder, name, url, dict(directory_url=server + "/" + target.name))
                    record(name, "loopback-directory-live-archive", dict(
                        result, build_s=generation, directory_bytes=target.stat().st_size))
            continue
        record(name, "original-embedded", capture(args.folder, name, url))
        for i in range(args.repeat):
            if i:
                record(name, "original-embedded", compare(args.folder, name, url, dict(strategy="embedded")))
            record(name, "original-paged", compare(args.folder, name, url, dict(strategy="paged")))
            record(name, "original-selected", compare(args.folder, name, url, dict(frames=FRAMES)))

        with _serve_directory(args.folder) as server:
            for version in ("2.1", "3.0"):
                target = args.folder / (name + "-" + version + ".cndb")
                CndbTools.repack(args.folder / (name + ".cndb"), target, version=version)
                for _ in range(args.repeat):
                    record(name, "loopback-" + version, compare(
                        args.folder, name, server + "/" + target.name, dict(strategy="paged")))


if __name__ == "__main__":
    main()
