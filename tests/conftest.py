from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def shard_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Read-only synthetic shards: 12 train-town episodes, small enough to give several shards."""
    pytest.importorskip("PIL")
    from drivevla.data.sharding import make_shards
    from drivevla.data.splits import default_spec
    from drivevla.data.synthetic import write_raw_dataset

    root = tmp_path_factory.mktemp("synthetic")
    write_raw_dataset(root / "raw", n_episodes=12, seed=0)
    make_shards(root / "raw", root / "shards", default_spec(), target_bytes=300_000)
    return root / "shards"
