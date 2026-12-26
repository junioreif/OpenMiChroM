"""Paired HTTP measurements for complete 3.0, 4.0 fast start, 4.1 and 5.0 files.

Use CNDB_BENCHMARK_URL for a private base URL or CNDB_BENCHMARK_URLS for a
JSON mapping of versions to direct URLs. Results contain no URLs or payloads.
"""
import argparse
import json
import os
import random
from time import perf_counter

import h5py
import numpy as np

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.archive import HEADER, HYBRID, NATIVE, read_directory
from OpenMiChroM._cndb_stream.fast_start import _decode, _HEADER
from OpenMiChroM._cndb_stream.http_file import RangeFile
from OpenMiChroM._cndb_stream.layout import format_info, remote_catalog, trajectory_names
from OpenMiChroM._cndb_stream.remote import validate_http_url
from scripts.benchmark_cndb_remote_versions import COUNTS, GROUP, index_transfer

VERSIONS = ("3.0", "4.0S", "4.1", "5.0")


def links(base, accession):
    if isinstance(base, str):
        base = {v: base.rstrip("/") + "/" + accession + "-" + v + ".cndb" for v in VERSIONS}
    if not isinstance(base, dict) or set(base) != set(VERSIONS):
        raise ValueError(f"Expected HTTP URLs for {VERSIONS}.")
    return {k: validate_http_url(base[k]) for k in VERSIONS}


def catalog(file, version):
    """Only public HTTP ranges; never consult local files or saved indexes."""
    if version == "3.0":
        with h5py.File(file, "r") as h5:
            if format_info(h5)["cndb_format_version"] != version:
                raise ValueError("Expected CNDB 3.0.")
            return remote_catalog(h5) or trajectory_names(h5, True)
    page = file.pages[0]
    if version == "4.0S":
        return list(_decode(page, file.size))
    magic, records = read_directory(page, file.size)
    if magic != {"4.1": HYBRID, "5.0": NATIVE}[version]:
        raise ValueError("Archive version mismatch.")
    return list(records["trajectories"])


def transfer(url, name, version):
    """Isolate exact stored index bytes, after locating them on this connection."""
    if version == "3.0":
        return index_transfer(url, name, version)
    with RangeFile(url, timeout=90) as file:
        page = file.pages[0]
        header = _HEADER if version == "4.0S" else HEADER
        spans = [(0, header.size + header.unpack_from(page)[2])]
        if version == "4.0S":
            if name not in _decode(page, file.size):
                raise ValueError("Missing trajectory.")
        else:
            def read(offset, length):
                spans.append((offset, length))
                return file.fetch(offset, offset + length)

            entry = read_directory(page, file.size, read)[1]["trajectories"][name]
            if version == "4.1":
                spans.append(entry["index"])
            elif not entry["step"]:
                spans.append(entry["ids"])
        before, requests = file.bytes_read, file.requests
        t = perf_counter()
        for begin, length in spans:
            file.fetch(begin, begin + length)
        return dict(index_transfer_s=perf_counter() - t, index_payload_bytes=file.bytes_read - before,
                    index_transfer_requests=file.requests - requests)


def trial(url, name, version, ids, start, frame_count, annotations):
    """Fresh open, random reads in that session, independent cold read, pure index."""
    begin = perf_counter()
    with CndbTools.open(url, trajectory=name, annotations=annotations, timeout=90) as reader:
        opened = perf_counter()
        stats = reader.stream_stats()
        if (not reader.is_remote or reader.stream_index_cache_hit
                or reader.format_version != version.rstrip("S")
                or reader.frame_ids != [str(i) for i in range(1, frame_count + 1)]):
            raise ValueError("Unexpected ENCODE file, index or access mode.")
        row = dict(open_s=opened - begin, open_bytes=stats["bytes_read"],
                   open_requests=stats["http_requests"], index_lookup_s=stats["index_lookup_s"],
                   index_bytes=stats["index_bytes_read"], n_beads=reader.Nbeads)
        readings, frames = [], []
        for i, key in enumerate(ids[:-1]):
            region = range(start, start + 100) if i == len(ids) - 2 else None
            t = perf_counter()
            frame = reader.xyz(frames=[key], beadSelection=region)[0]
            elapsed = perf_counter() - t
            after = reader.stream_stats()
            readings.append((elapsed, after["bytes_read"] - stats["bytes_read"],
                             after["http_requests"] - stats["http_requests"]))
            frames.append(frame)
            stats = after
        for i, metric in enumerate(("s", "bytes", "requests")):
            row["first_" + metric] = readings[0][i]
            row["cold_" + metric] = row["open_" + metric] + readings[0][i]
            row["warm_" + metric] = [r[i] for r in readings[1:-1]]
            row["region_" + metric] = readings[-1][i]
        extra = (reader.types, reader.genomic_positions)
    # A different frame, no reuse of the reader, connection or decoded index.
    t = perf_counter()
    direct, traffic = CndbTools.read_frame(url, ids[-1], trajectory=name,
                                            timeout=90, return_stats=True)
    row.update(single_s=perf_counter() - t, single_requests=traffic["http_requests"],
               single_bytes=traffic["bytes_read"], frame_bytes=direct.nbytes)
    if (frames[-1].shape != (100, 3) or direct.shape != frames[0].shape
            or not row["single_requests"] or not row["open_requests"]):
        raise AssertionError("Unexpected frame dimensions or missing HTTP traffic.")
    frames.append(direct)
    row.update(transfer(url, name, version))
    return row, (frames, extra)


def compare(accession, base, *, random_count=16, fixed_count=8, warm=4, seed=451,
            annotations=False, first=0):
    """Yield complete paired trials. Restart with the same seed and the first missing trial."""
    urls = links(base, accession)
    count, frame_count = COUNTS[accession]
    if (not 0 <= random_count < count or fixed_count < 0 or not 0 <= first < random_count + fixed_count
            or not 1 <= warm <= frame_count - 3):
        raise ValueError("Invalid trial design.")
    sizes = {}
    names = None
    for version, url in urls.items():
        with RangeFile(url, timeout=90) as file:
            current = sorted(catalog(file, version))
            if len(current) != count or len(set(current)) != count or (names and current != names):
                raise ValueError("Incomplete or inconsistent trajectory catalog.")
            names = current
            sizes[version] = file.size
            if version == "4.0S":
                dimensions = _decode(file.pages[0], file.size)
    rng = random.Random(seed)
    cases = [GROUP] * fixed_count + rng.sample([k for k in names if k != GROUP], random_count)
    rng.shuffle(cases)
    yield dict(accession=accession, sizes=sizes, groups=count, frames=frame_count, seed=seed,
               first=first, random_count=random_count, fixed_count=fixed_count, warm=warm,
               annotations=annotations)
    # Balanced Latin square: each format occurs in each position once per block.
    order = [0, 1, 3, 2]
    for i, name in enumerate(cases):
        ids = rng.sample(range(1, frame_count + 1), warm + 3)
        start = rng.randrange(dimensions[name][4] - 99)
        if i < first:
            continue
        entries = {}
        reference = None
        for offset in order:
            version = VERSIONS[(i + offset) % len(VERSIONS)]
            row, result = trial(urls[version], name, version, ids, start, frame_count, annotations)
            if reference is None:
                reference = result
            else:
                for a, b in zip(reference[0], result[0]):
                    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                        raise AssertionError(f"Coordinate mismatch in {version}/{name}.")
                for a, b in zip(reference[1], result[1]):
                    np.testing.assert_equal(a, b)
            entries[version] = row
        yield dict(trial=i, trajectory=name, ids=ids, start=start, entries=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession", choices=COUNTS)
    parser.add_argument("--random-count", type=int, default=16)
    parser.add_argument("--fixed-count", type=int, default=8)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--annotations", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    args = parser.parse_args()
    base = os.environ.get("CNDB_BENCHMARK_URL")
    separate = os.environ.get("CNDB_BENCHMARK_URLS")
    if bool(base) == bool(separate):
        parser.error("Set exactly one of CNDB_BENCHMARK_URL or CNDB_BENCHMARK_URLS.")
    for item in compare(base=base or json.loads(separate), **vars(args)):
        print(json.dumps(item, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
