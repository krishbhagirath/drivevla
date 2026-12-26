"""Check shards for damaged images, bad records, wrong labels and split mistakes.

Prints one line per problem and exits 1 if there are any.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from drivevla.data.sharding import MANIFEST_NAME
from drivevla.data.splits import DEFAULT_SPEC_PATH, SplitSpec
from drivevla.data.validation import validate_dataset
from drivevla.utils.manifest import Manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True, help="folder with manifest.json")
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPEC_PATH)
    args = parser.parse_args()
    try:
        manifest = Manifest.load(args.shards / MANIFEST_NAME)
        issues = validate_dataset(manifest, args.shards, SplitSpec.load(args.splits))
    except (ValueError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    for issue in issues:
        print(issue)
    summary = dict(Counter(issue.code for issue in issues)) if issues else "no problems found"
    print(f"{len(manifest.entries)} shards checked: {summary}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
