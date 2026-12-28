"""Stage verified CNDB copies in a new tree. This does not publish or replace files."""
import argparse
import json
from pathlib import Path

from OpenMiChroM import CndbTools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the original CNDB files")
    parser.add_argument("destination", type=Path, help="New directory outside the source tree")
    parser.add_argument("--version", required=True, choices=["2.1", "3.0", "4.0", "4.1", "5.0", "5.1"])
    parser.add_argument("--write", action="store_true", help="Without this flag only print inventory")
    args = parser.parse_args()
    root = args.source.resolve(strict=True)
    dest = args.destination.resolve()
    if not root.is_dir() or dest.is_relative_to(root) or dest.exists():
        parser.error("Use an input directory and a new, separate output directory.")
    paths = sorted(root.rglob("*.cndb"))
    if not paths or any(p.is_symlink() or not p.is_file() for p in paths):
        parser.error("Expected regular CNDB input files; symbolic links are not supported.")
    print(f"{len(paths)} files, {sum(p.stat().st_size for p in paths)} source bytes")
    if not args.write:
        return
    dest.mkdir(parents=True)
    failures = 0
    with (dest / "manifest.jsonl").open("x") as report:
        for path in paths:
            relative = path.relative_to(root)
            target = dest / relative
            record = dict(path=str(relative), version=args.version, source_bytes=path.stat().st_size)
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                CndbTools.repack(path, target, version=args.version)
                record.update(verified=True, output_bytes=target.stat().st_size)
            except Exception as exc:
                failures += 1
                record.update(verified=False, error=str(exc))
            print(json.dumps(record), file=report, flush=True)
    if failures:
        raise SystemExit(f"{failures} files require review. See manifest.jsonl.")


if __name__ == "__main__":
    main()
