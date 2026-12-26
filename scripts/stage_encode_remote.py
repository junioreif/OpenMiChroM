"""Stage one full ENCODE original and verified copies on a remote scratch host.

Run as a module from the repository root on the designated compute node only.
This is a large transfer (~139 GB input per accession), not a benchmark.
"""
import argparse
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import shutil
import socket
import stat
from time import sleep

from OpenMiChroM import CndbTools
from OpenMiChroM._cndb_stream.exceptions import RemoteAccessError
from OpenMiChroM._cndb_stream.http_file import RangeFile
from scripts.benchmark_cndb_next import SOURCES


# ENCODE file metadata: original bytes and published checksums (not multipart ETags).
ORIGINALS = {
    "ENCFF161DID": (139009629470, "a4c4cbeea648f61dd82665f9411a2c78"),
    "ENCFF837YND": (138709351271, "1d9a5d7f3f8c072597a791c3f02a4f54"),
}
BLOCK = 16 * 1024**2


def _digest(handle, algorithm):
    digest = hashlib.new(algorithm, usedforsecurity=False)
    for data in iter(lambda: handle.read(BLOCK), b""):
        digest.update(data)
    return digest.hexdigest()


def _download(url, output, size):
    """Resume an interrupted transfer; never write unvalidated ranges."""
    import fcntl

    fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
    info = os.fstat(output.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > size:
        raise ValueError("Unsafe or oversized partial file.")
    pos = info.st_size
    failures = 0
    while pos < size:
        try:
            with RangeFile(url, timeout=120) as remote:
                if remote.size != size:
                    raise ValueError("Source size differs from the ENCODE record.")
                while pos < size:
                    data = remote.fetch(pos, min(pos + BLOCK, size))
                    output.write(data)
                    pos += len(data)
                    failures = 0
                    if pos == size or pos % (1024**3) < BLOCK:
                        print(f"Downloaded {pos}/{size} bytes", flush=True)
        except (ConnectionError, TimeoutError, HTTPException, RemoteAccessError):
            failures += 1
            if failures >= 5:
                raise
            sleep(2**failures)
    output.flush()
    os.fsync(output)


def _original(path, accession):
    size, md5 = ORIGINALS[accession]
    partial = path.with_suffix(".cndb.part")
    if not path.exists():
        url = f"https://encode-public.s3.amazonaws.com/2023/02/02/{SOURCES[accession]}/{accession}.cndb"
        with open(partial, "ab", opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW, 0o600)) as out:
            _download(url, out, size)
            with partial.open("rb") as src:
                if _digest(src, "md5") != md5:
                    raise ValueError(f"MD5 mismatch; inspect {partial} before retrying.")
            os.link(partial, path)
            partial.unlink()
    else:
        with path.open("rb") as src:
            if path.stat().st_size != size or _digest(src, "md5") != md5:
                raise ValueError(f"Unverified existing source: {path}")
    print(f"Verified original {accession}", flush=True)


def versions(include_v4):
    return ("2.1", "3.0", "4.0") if include_v4 else ("2.1", "3.0")


def stage(scratch, accession, *, include_v4=False):
    if not scratch.is_absolute() or scratch.resolve(strict=True) != scratch or not scratch.is_dir():
        raise ValueError("Specify an existing absolute scratch directory without symlinks.")
    info = scratch.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Use a private scratch directory owned by you (mode 700).")
    source = scratch / f"{accession}.cndb"
    targets = {v: scratch / f"{accession}-{v}.cndb" for v in versions(include_v4)}
    partial = source.with_suffix(".cndb.part")
    for path in (source, partial, *targets.values(),
                 *(p.with_suffix(".sha256") for p in targets.values())):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular file: {path}")
    # Estimate only: HDF5 allocation and compression vary, and quota may be lower.
    size = ORIGINALS[accession][0]
    remaining = 0 if source.exists() else size - (partial.stat().st_size if partial.exists() else 0)
    estimate = max(0, remaining) + size * sum(not p.exists() for p in targets.values())
    if shutil.disk_usage(scratch).free < estimate:
        raise OSError(f"Insufficient scratch space; estimated {estimate} more bytes for {accession}.")
    _original(source, accession)
    for version, target in targets.items():
        receipt = target.with_suffix(".sha256")
        if target.exists() or receipt.exists():
            if not target.exists() or not receipt.exists():
                raise ValueError(f"Incomplete verification record for {target}")
            with target.open("rb") as handle:
                if receipt.read_text().strip() != _digest(handle, "sha256"):
                    raise ValueError(f"Checksum mismatch for {target}")
        else:
            print(f"Repacking and verifying all frames: {target.name}", flush=True)
            CndbTools.repack(source, target, version=version)
            with target.open("rb") as handle:
                digest = _digest(handle, "sha256")
            with receipt.open("x") as result:
                print(digest, file=result)
        print(f"Verified {target.name} ({target.stat().st_size} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accession", choices=ORIGINALS)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--execute-on", required=True, help="Exact designated compute node hostname")
    parser.add_argument("--include-v4", action="store_true", help="Also stage uncompressed CNDB 4.0")
    args = parser.parse_args()
    if args.execute_on != socket.gethostname():
        parser.error("Run on the designated scratch host only.")
    stage(args.scratch, args.accession, include_v4=args.include_v4)


if __name__ == "__main__":
    main()
