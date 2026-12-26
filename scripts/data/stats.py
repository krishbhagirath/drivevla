"""Summarise a shard folder, and optionally draw random samples with their waypoints."""

import argparse
import json
import sys
from pathlib import Path

from drivevla.data.mixing import telemetry_stats
from drivevla.data.sharding import MANIFEST_NAME
from drivevla.data.validation import dataset_stats, format_stats, sample_grid
from drivevla.utils.manifest import Manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True, help="folder with manifest.json")
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument("--grid", type=Path, help="write an image of random samples here")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="which samples the grid shows")
    args = parser.parse_args()
    try:
        manifest = Manifest.load(args.shards / MANIFEST_NAME)
        stats = dataset_stats(manifest, args.shards)
        print(format_stats(stats))
        if args.json:
            report = {
                **stats,
                "train_telemetry_by_source": telemetry_stats(manifest, args.shards),
                "seed": args.seed,
            }
            args.json.write_text(json.dumps(report, indent=2) + "\n")
        if args.grid:
            sample_grid(manifest, args.shards, args.rows, args.columns, args.seed).save(args.grid)
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
