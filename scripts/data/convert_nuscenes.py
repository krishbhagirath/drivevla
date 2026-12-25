"""Convert nuScenes front-camera key frames to raw episodes. See docs/datasets.md."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

from drivevla.data.adapters.nuscenes import convert_nuscenes
from drivevla.utils.storage import StorageGuard, StorageLimitError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True, help="the v1.0-trainval folder")
    parser.add_argument("--can-bus", type=Path, required=True, help="the can_bus folder")
    parser.add_argument("--images", type=Path, required=True, help="has samples/CAM_FRONT in it")
    parser.add_argument("--out", type=Path, required=True, help="raw episode folder")
    parser.add_argument("--doscenes", type=Path, help="folder with doScenes annotation CSVs")
    parser.add_argument("--seed", type=int, default=0, help="which human instruction is picked")
    parser.add_argument("--hardware-config", type=Path, required=True, help="has the disk budget")
    parser.add_argument(
        "--storage-root", type=Path, required=True, help="folder the budget applies to"
    )
    args = parser.parse_args()
    try:
        hardware = yaml.safe_load(args.hardware_config.read_text(encoding="utf-8")) or {}
        report = convert_nuscenes(
            args.meta,
            args.can_bus,
            args.images,
            args.out,
            doscenes=args.doscenes,
            seed=args.seed,
            guard=StorageGuard.from_config(hardware, args.storage_root),
        )
    except (ValueError, KeyError, StorageLimitError, OSError) as err:
        print(f"error: {type(err).__name__}: {err}", file=sys.stderr)
        return 1
    for reason, count in Counter(report.skipped.values()).most_common():
        print(f"skipped {count} scenes: {reason}")
    print(f"converted {len(report.written)} scenes (seed {args.seed}) to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
