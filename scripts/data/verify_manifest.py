"""Re-hash files against a manifest. Exits 1 if anything is missing or corrupt.

On the archive machine, add ``--record <name> --archive`` to note the verified copies. Send the
updated manifest back to the work machine, where safe_cleanup.py needs it.
"""

import argparse
import sys
from pathlib import Path

from drivevla.utils.manifest import Manifest, ManifestError, mark_archive_root, verify_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="*", help="only check these entries (default: all)")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True, help="folder the paths are relative to")
    parser.add_argument(
        "--merge", type=Path, help="manifest that came with new files: add it, check only its files"
    )
    parser.add_argument("--record", metavar="NAME", help="on success, record a copy at NAME")
    parser.add_argument(
        "--archive", action="store_true", help="with --record: this root is a permanent archive"
    )
    args = parser.parse_args()
    if args.archive and not args.record:
        parser.error("--archive needs --record")

    try:
        if args.merge and not args.manifest.exists():
            manifest = Manifest()
        else:
            manifest = Manifest.load(args.manifest)
        paths = args.paths or None
        if args.merge:
            incoming = Manifest.load(args.merge)
            manifest.merge(incoming)
            paths = paths or list(incoming.entries)
        report = verify_files(manifest, args.root, paths)
    except (ManifestError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    for path in report.missing:
        print(f"MISSING  {path}")
    for path in report.corrupt:
        print(f"CORRUPT  {path}")
    print(
        f"{len(report.verified)} verified, {len(report.missing)} missing, "
        f"{len(report.corrupt)} corrupt"
    )
    if not report.ok:
        print("manifest not changed")
        return 1
    if args.record:
        for path in report.verified:
            manifest.record_location(path, args.record, archive=args.archive)
        if args.archive:
            mark_archive_root(args.root)
    if args.record or args.merge:
        manifest.save(args.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
