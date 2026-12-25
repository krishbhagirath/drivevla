"""Bundle files into one tar and add it to a manifest.

Example: python scripts/data/pack.py episodes/town03_r1_s0 --root $WORK --out $WORK/out/a.tar
    --manifest $WORK/out/manifest.json --hardware-config configs/hardware/rtx4090.local.yaml
    --storage-root $WORK
"""

import argparse
import sys
from pathlib import Path

import yaml

from drivevla.utils.bundle import BundleError, pack_files
from drivevla.utils.manifest import Manifest, ManifestError
from drivevla.utils.storage import StorageGuard, StorageLimitError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="files or folders, relative to --root")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="tar to create")
    parser.add_argument("--manifest", type=Path, required=True, help="created if missing")
    parser.add_argument("--n-samples", type=int)
    parser.add_argument("--split")
    parser.add_argument("--source")
    parser.add_argument("--hardware-config", type=Path, required=True, help="has the disk budget")
    parser.add_argument(
        "--storage-root", type=Path, required=True, help="folder the budget applies to"
    )
    args = parser.parse_args()

    try:
        out_name = args.out.resolve().relative_to(args.manifest.resolve().parent).as_posix()
    except ValueError:
        parser.error("--out must be in the manifest's folder or below it")
    try:
        hardware = yaml.safe_load(args.hardware_config.read_text(encoding="utf-8")) or {}
        guard = StorageGuard.from_config(hardware, args.storage_root)
        manifest = Manifest.load(args.manifest) if args.manifest.exists() else Manifest()
        pack_files(args.root, args.paths, args.out, guard)
        entry = manifest.add_file(
            args.manifest.resolve().parent,
            out_name,
            n_samples=args.n_samples,
            split=args.split,
            source=args.source,
        )
        manifest.save(args.manifest)
    except (BundleError, ManifestError, StorageLimitError, ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"packed {entry.path}: {entry.bytes} bytes, sha256 {entry.sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
