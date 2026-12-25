"""Pack raw recorded episodes into tar shards. Run it again after recording more episodes."""

import argparse
import sys
from pathlib import Path

import yaml

from drivevla.data.labels import LabelConfig
from drivevla.data.sharding import make_shards
from drivevla.data.splits import DEFAULT_SPEC_PATH, SplitSpec
from drivevla.utils.storage import GB, StorageGuard, StorageLimitError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="folder with one folder per episode"
    )
    parser.add_argument("--out", type=Path, required=True, help="shard folder")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPEC_PATH)
    parser.add_argument("--target-gb", type=float, default=1.0, help="shard size (default: 1)")
    parser.add_argument("--horizon-steps", type=int, default=LabelConfig.horizon_steps)
    parser.add_argument("--spacing-s", type=float, default=LabelConfig.spacing_s)
    parser.add_argument("--max-gap-s", type=float, default=LabelConfig.max_gap_s)
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--jpeg-quality", type=int, help="re-encode at this quality")
    parser.add_argument("--hardware-config", type=Path, required=True, help="has the disk budget")
    parser.add_argument(
        "--storage-root", type=Path, required=True, help="folder the budget applies to"
    )
    args = parser.parse_args()
    try:
        hardware = yaml.safe_load(args.hardware_config.read_text(encoding="utf-8")) or {}
        written = make_shards(
            args.raw,
            args.out,
            SplitSpec.load(args.splits),
            target_bytes=int(args.target_gb * GB),
            labels=LabelConfig(args.horizon_steps, args.spacing_s, max_gap_s=args.max_gap_s),
            image_size=tuple(args.image_size) if args.image_size else None,
            jpeg_quality=args.jpeg_quality,
            guard=StorageGuard.from_config(hardware, args.storage_root),
        )
    except (ValueError, StorageLimitError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for name in written:
        print(f"wrote {name}")
    print(f"{len(written)} new shards in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
