"""Delete local files that have a verified copy in the archive. Dry run unless --delete is given.

If any requested file is not safe to delete, nothing is deleted and the exit code is 1.
"""

import argparse
import sys
from pathlib import Path

from drivevla.utils.manifest import Manifest, ManifestError, plan_cleanup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="manifest entries to delete")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--archive-manifest", type=Path, help="manifest from the archive, which lists its copies"
    )
    parser.add_argument("--delete", action="store_true", help="really delete")
    args = parser.parse_args()

    try:
        manifest = Manifest.load(args.manifest)
        if args.archive_manifest:
            archive = Manifest.load(args.archive_manifest)
            shared = {p: e for p, e in archive.entries.items() if p in manifest.entries}
            manifest.merge(Manifest(shared))
        plan = plan_cleanup(manifest, args.root, dict.fromkeys(args.paths))
    except (ManifestError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    refused = [item for item in plan if item.refusal]
    for item in refused:
        print(f"REFUSED  {item.path}: {item.refusal}", file=sys.stderr)
    if refused:
        print("nothing deleted", file=sys.stderr)
        return 1

    if args.delete:
        manifest.save(args.manifest)  # keep the proof that the archive has these files
    for item in plan:
        if args.delete:
            (args.root / item.path).unlink()
        print(f"{'deleted' if args.delete else 'would delete'}  {item.path}")
    if not args.delete:
        print("dry run: pass --delete to really delete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
