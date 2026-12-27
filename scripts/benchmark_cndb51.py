"""Compare CNDB 5.0 and 5.1 from one local HDF5 input over loopback HTTP.

Run from the checkout: python -m scripts.benchmark_cndb51 input.cndb
Each JSON line reports one version. Times are local, not WAN predictions.
Repacking verifies all coordinates. Timed reads are checked separately against
the source after stopping the clock; byte counts exclude HTTP headers.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import h5py

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.layout import Layout, format_info, packed, trajectory_names
from scripts.serve_cndb_benchmark import _Ranges, serve


class PinnedRanges(_Ranges):
    """Require the client's If-Match on all reads after the initial probe."""

    def do_GET(self):
        if not self.headers.get("Range", "").startswith("bytes=0-") and "If-Match" not in self.headers:
            return self.send_error(412)
        super().do_GET()


@contextmanager
def loopback(path):
    # serve() accepts only basenames; it pins open descriptors, not paths.
    previous = Path.cwd()
    try:
        os.chdir(path.parent)
        with serve([path.name]) as (server, base):
            os.chdir(previous)
            server.RequestHandlerClass = PinnedRanges
            thread = Thread(target=server.serve_forever, args=(0.05,))
            thread.start()
            try:
                yield base + path.name
            finally:
                server.shutdown()
                thread.join()
    finally:
        os.chdir(previous)


def read(reader, reference, labels, **options):
    before = reader.stream_stats()
    start = perf_counter()
    xyz = reader.xyz(frames=labels, **options)
    elapsed = perf_counter() - start
    after = reader.stream_stats()
    if (xyz.shape != (len(labels), reference.n, 3)
            or xyz.dtype.newbyteorder("=") != reference.dtype.newbyteorder("=")):
        raise ValueError("Unexpected xyz shape or precision.")
    for key, frame in zip(labels, xyz):
        # np.stack may change byte order. Compare even NaN payloads and signed zeros.
        original_order = frame if frame.dtype == reference.dtype else frame.byteswap()
        if original_order.tobytes() != reference.read(key).tobytes():
            raise ValueError(f"Coordinate mismatch at {key}.")
    return dict(seconds=elapsed, requests=after["http_requests"] - before["http_requests"],
                bytes=after["bytes_read"] - before["bytes_read"])


def measure(url, version, trajectory, reference, keys, batch):
    start = perf_counter()
    with CndbTools.from_remote(url, trajectory=trajectory, annotations=False) as bare:
        index_open_s = perf_counter() - start
        index = bare.stream_stats()
    start = perf_counter()
    with CndbTools.from_remote(url, trajectory=trajectory) as reader:
        open_s = perf_counter() - start
        stats = reader.stream_stats()
        if (reader.format_version != version or reader.frame_ids != reference.ids
                or not reader.is_remote or stats["index_cache_hit"]
                or stats["index_bytes_read"] != index["bytes_read"]):
            raise ValueError("Unexpected format, labels or HTTP index access.")
        return dict(
            index_only_open=dict(seconds=index_open_s, requests=index["http_requests"],
                                 bytes=index["bytes_read"]),
            annotated_open=dict(seconds=open_s, requests=stats["http_requests"],
                                bytes=stats["bytes_read"], index_lookup_s=stats["index_lookup_s"],
                                post_index_s=open_s - stats["index_lookup_s"],
                                annotation_bytes=stats["metadata_bytes_read"],
                                annotation_requests=stats["http_requests"] - index["http_requests"]),
            single=[dict(frame=key, **read(reader, reference, [key])) for key in keys],
            unbatched=read(reader, reference, batch, batch_frames=1),
            automatic=read(reader, reference, batch),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--trajectory", help="Group to time; both files contain all trajectories.")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--batch", type=int, default=500, help="Maximum ordered frames (64 MiB decoded cap).")
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--versions", nargs="+", choices=("5.0", "5.1"), default=["5.0", "5.1"])
    args = parser.parse_args()
    if min(args.samples, args.batch) < 1:
        parser.error("Samples and batch size must be positive.")
    source = args.source.resolve(strict=True)
    rng = random.Random(args.seed)
    with h5py.File(source, "r") as h5:
        stacked = packed(format_info(h5))
        names = trajectory_names(h5, stacked) or ["/"]
        name = args.trajectory or names[0]
        if name not in names:
            parser.error("Unknown trajectory.")
        reference = Layout(h5[name], stacked)
        ids = reference.ids
        keys = rng.sample(ids, min(args.samples, len(ids)))
        count = min(args.batch, len(ids), max(1, 64 * 1024**2 // (3 * reference.n * reference.dtype.itemsize)))
        start = rng.randrange(len(ids) - count + 1)
        batch = ids[start:start + count]  # Physical neighbors need not have consecutive IDs.
        for version in args.versions:
            with TemporaryDirectory(prefix="cndb-benchmark-") as tmp:
                begin = perf_counter()
                path = CndbTools.repack(source, Path(tmp) / "sample.cndb", version=version)
                row = dict(version=version, source=source.name, source_bytes=source.stat().st_size,
                           archive_bytes=path.stat().st_size, repack_verify_s=perf_counter() - begin,
                           trajectory=name, frames=len(ids), beads=reference.n, dtype=reference.dtype.str,
                           seed=args.seed, batch_frames=count, batch_first=batch[0], batch_last=batch[-1])
                with loopback(path) as url:
                    row.update(measure(url, version, name, reference, keys, batch))
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
