"""Compare complete ENCODE archives. No client-side files or persistent index cache."""
import argparse
import json
import os
import random
from time import perf_counter
from urllib.parse import urlsplit

import h5py
import numpy as np

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.http_file import RangeFile
from OpenMiChroM._cndb_stream.layout import child, format_info, labels
from OpenMiChroM._cndb_stream.paged import object_map
from scripts.benchmark_cndb_next import GROUP, SOURCES
from scripts.stage_encode_remote import ORIGINALS, versions

# Trajectories and frames per trajectory, counted in the two original directories.
COUNTS = {"ENCFF161DID": (438, 9999), "ENCFF837YND": (437, 9999)}


def index_ranges(h5, trajectory, version):
    """Locate the stored directory payload, excluding HDF5 traversal and decoding."""
    if version is None:
        table = child(h5, "_index")
    else:
        name = "_cndb_offsets" if version == "2.1" else "frame_ids"
        table = child(child(h5, trajectory), name)
    nbytes = table.id.get_storage_size()
    if not 0 < nbytes <= 64 * 1024**2:
        raise ValueError("Invalid or oversized ENCODE directory.")
    if table.chunks is None:
        start = table.id.get_offset()
        if start is None:
            raise ValueError("Expected a contiguous ENCODE directory.")
        return [(start, start + nbytes)]
    chunks = table.id.get_num_chunks()
    if not 0 < chunks <= 4096:
        raise ValueError("Unexpected number of ENCODE directory chunks.")
    spans = []
    for item in sorted((table.id.get_chunk_info(i) for i in range(chunks)),
                       key=lambda c: c.byte_offset):
        start, end = item.byte_offset, item.byte_offset + item.size
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    if sum(end - start for start, end in spans) != nbytes:
        raise ValueError("Incomplete directory ranges.")
    return spans


def index_transfer(url, trajectory, version):
    """Re-fetch exact index bytes over the established connection. No page cache."""
    with RangeFile(url, timeout=90) as stream, h5py.File(stream, "r") as h5:
        if format_info(h5)["cndb_format_version"] != version:
            raise ValueError("Version changed between trials.")
        spans = index_ranges(h5, trajectory, version)
        before = stream.bytes_read
        requests = stream.requests
        start = perf_counter()
        for begin, end in spans:
            stream.fetch(begin, end)
        return dict(index_transfer_s=perf_counter() - start,
                    index_payload_bytes=stream.bytes_read - before,
                    index_transfer_requests=stream.requests - requests)


def trial(url, trajectory, ids, version, region_id, single_id):
    """First read includes opening the URL with no hints about requested frames."""
    start = perf_counter()
    with CndbTools().load(url, trajectory=trajectory, timeout=90) as reader:
        opened = perf_counter()
        stats = reader.stream_stats()
        if not reader.is_remote or reader.stream_index_cache_hit or reader.format_version != version:
            raise ValueError("Unexpected file version or non-remote access.")
        coordinates, times, requests, sizes = [], [], [], []
        before = stats
        for frame in ids + [region_id]:
            selection = range(min(100, reader.Nbeads)) if frame == region_id else None
            t = perf_counter()
            coordinates.append(reader.xyz(frames=[frame], beadSelection=selection))
            times.append(perf_counter() - t)
            after = reader.stream_stats()
            requests.append(after["http_requests"] - before["http_requests"])
            sizes.append(after["bytes_read"] - before["bytes_read"])
            before = after
        region = coordinates.pop()
        result = dict(ids=ids, index_lookup_s=stats["index_lookup_s"],
                      index_bytes=stats["index_bytes_read"], open_s=opened-start,
                      open_requests=stats["http_requests"], first_read_s=times[0],
                      first_read_requests=requests[0], first_read_bytes=sizes[0],
                      cold_s=opened-start+times[0], cold_bytes=stats["bytes_read"]+sizes[0],
                      cold_requests=stats["http_requests"]+requests[0],
                      warm_s=times[1:-1], warm_requests=requests[1:-1], warm_bytes=sizes[1:-1],
                      region_id=region_id, region_beads=region.shape[1],
                      region_payload_bytes=region.nbytes, region_s=times[-1],
                      region_requests=requests[-1], region_bytes=sizes[-1],
                      total_requests=after["http_requests"], total_bytes=after["bytes_read"])
        sample = (reader.frame_ids, reader.types, reader.genomic_positions, coordinates, region)
    # Independently open by known ID. For legacy files this can skip the
    # global object index. This measurement is NOT added to cold_s.
    start = perf_counter()
    direct, traffic = CndbTools.read_frame(url, single_id, trajectory=trajectory, timeout=90,
                                           return_stats=True)
    result["single_frame_s"] = perf_counter() - start
    result.update(single_frame_id=single_id, single_frame_bytes=traffic["bytes_read"],
                  single_frame_requests=traffic["http_requests"])
    if direct.shape != coordinates[0].shape[1:] or not traffic["http_requests"]:
        raise ValueError("Unexpected single-frame shape or non-remote read.")
    result.update(index_transfer(url, trajectory, version))
    return result, (*sample, direct)


def summary(rows):
    def describe(values):
        median, p95 = np.percentile(values, (50, 95))
        return {"median": float(median), "p95": float(p95)}
    scalar = ("index_lookup_s", "index_bytes", "index_transfer_s", "index_payload_bytes",
              "index_transfer_requests", "single_frame_s", "single_frame_bytes",
              "single_frame_requests", "open_s", "open_requests",
              "first_read_s", "first_read_requests", "first_read_bytes",
              "cold_s", "cold_bytes", "cold_requests", "region_s", "region_requests",
              "region_bytes", "region_payload_bytes")
    return {key: describe([row[key] for row in rows]) for key in scalar} | {
        key: describe([x for row in rows for x in row[key]])
        for key in ("warm_s", "warm_requests", "warm_bytes")}


def inventory(url, accession, version):
    """Check every trajectory's ID directory outside timed trials."""
    trajectories, frames = COUNTS[accession]
    ids = [str(i) for i in range(1, frames + 1)]
    with RangeFile(url, timeout=90) as stream, h5py.File(stream, "r") as h5:
        if format_info(h5)["cndb_format_version"] != version:
            raise ValueError("Wrong CNDB version.")
        if version is None:
            if stream.size != ORIGINALS[accession][0]:
                raise ValueError("Wrong size for the original ENCODE archive.")
            index = object_map(h5, stream)
            groups = set(index["/"]) - {"Header", "_index"}
        else:
            groups = set(h5) - {"Header"}
        if len(groups) != trajectories:
            raise ValueError("Incomplete trajectory collection.")
        for name in sorted(groups):
            if version is None:
                if index[f"/{name}/spatial_position"].keys() != set(ids):
                    raise ValueError(f"Incomplete original directory for {name}")
                continue
            group = child(h5, name)
            if version == "2.1":
                actual = labels(child(group, "_cndb_offsets"), column=True)
                count = len(child(group, "spatial_position"))
            else:
                actual = labels(child(group, "frame_ids"))
                count = len(child(group, "coordinates"))
            if actual != ids or count != frames:
                raise ValueError(f"Incomplete frame directory for {name}")
        return groups, stream.size


def compare(accession, base, *, trajectory=GROUP, repeats=6, warm=4, seed=420, include_v4=False):
    """Rotate order, reading identical non-repeated random frames in each version."""
    if repeats < 1 or warm < 1:
        raise ValueError("Use positive repeats and warm read counts.")
    if isinstance(base, dict):
        expected = {"original", *versions(include_v4)}
        if set(base) != expected or not all(
            isinstance(u, str) and urlsplit(u).scheme in ("http", "https")
            and urlsplit(u).hostname and urlsplit(u).username is None for u in base.values()
        ):
            raise ValueError("Supply one HTTP(S) link for each version and the original.")
        # Preserve query strings, including pre-signed URLs, without logging them.
        urls = {None: base["original"]}
        urls.update({ver: base[ver] for ver in versions(include_v4)})
    elif base is None:
        if include_v4:
            raise ValueError("CNDB 4.0 requires a server with staged copies.")
        urls = {None: f"https://encode-public.s3.amazonaws.com/2023/02/02/{SOURCES[accession]}/{accession}.cndb"}
    else:
        parts = urlsplit(base)
        if (parts.scheme not in ("http", "https") or not parts.hostname or
                parts.username is not None or parts.query or parts.fragment):
            raise ValueError("Use an HTTP(S) server base URL.")
        prefix = base.rstrip("/") + "/" + accession
        urls = {None: prefix + ".cndb"}
        urls.update({ver: f"{prefix}-{ver}.cndb" for ver in versions(include_v4)})
    groups, sizes = None, {}
    for ver, url in urls.items():
        names, sizes[ver or "original"] = inventory(url, accession, ver)
        if (trajectory is not None and trajectory not in names) or (groups is not None and names != groups):
            raise ValueError("Mismatched or missing trajectories.")
        groups = names
    n = warm + 3  # first full frame, warm frames, separate region and one-shot read
    rng = random.Random(seed)
    frames = rng.sample(range(1, COUNTS[accession][1]+1), repeats*n)
    targets = [trajectory] * repeats if trajectory is not None else rng.sample(sorted(groups), repeats)
    results = {v or "original": [] for v in urls}
    order = list(urls)
    for i, target in enumerate(targets):
        selected = frames[n*i:n*(i+1)]
        reference = None
        for version in order:
            row, sample = trial(urls[version], target, selected[:-2], version, *selected[-2:])
            row.update(trajectory=target, frame_bytes=sample[3][0].nbytes)
            if reference is None:
                reference = sample
            else:
                for original, candidate in zip(reference, sample):
                    np.testing.assert_array_equal(original, candidate)
            results[version or "original"].append(row)
        order = order[1:] + order[:1]
    return dict(accession=accession, trajectory=trajectory, seed=seed, sizes=sizes,
                trajectories=len(groups), frames_per_trajectory=COUNTS[accession][1],
                summary={k: summary(v) for k, v in results.items()}, trials=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession", choices=COUNTS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--original-only", action="store_true", help="Read the original directly from ENCODE")
    mode.add_argument("--include-v4", action="store_true", help="Also compare staged CNDB 4.0")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--trajectory", default=GROUP)
    target.add_argument("--random-trajectories", action="store_true",
                        help="Choose distinct trajectories without replacement, one per trial")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--warm", type=int, default=4)
    parser.add_argument("--seed", type=int, default=420)
    args = parser.parse_args()
    base = None if args.original_only else os.environ.get("CNDB_BENCHMARK_URL")
    links = None if args.original_only else os.environ.get("CNDB_BENCHMARK_URLS")
    if links:
        if base:
            parser.error("Select either the shared base URL or individual file links.")
        try:
            base = json.loads(links)
        except ValueError:
            parser.error("CNDB_BENCHMARK_URLS must be a JSON object.")
        if not isinstance(base, dict):
            parser.error("CNDB_BENCHMARK_URLS must be a JSON object.")
    if not args.original_only and not base:
        parser.error("Set CNDB_BENCHMARK_URL to the private server's base URL.")
    print(json.dumps(compare(args.accession, base,
                             trajectory=None if args.random_trajectories else args.trajectory,
                             repeats=args.repeats, warm=args.warm, seed=args.seed,
                             include_v4=args.include_v4), indent=2))
