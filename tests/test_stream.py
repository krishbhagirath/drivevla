from collections import Counter
from pathlib import Path

import pytest

from drivevla.data.cache import LocalFetcher, ShardCache
from drivevla.data.sampler import SamplerState, WindowedSampler
from drivevla.data.splits import SplitVersionError
from drivevla.data.stream import ShardStream, select_shards
from drivevla.utils.manifest import Manifest
from drivevla.utils.storage import directory_size


@pytest.fixture
def manifest(shard_dir: Path) -> Manifest:
    manifest = Manifest.load(shard_dir / "manifest.json")
    for name in manifest.entries:
        manifest.record_location(name, "laptop", archive=True)
    return manifest


def _stream(tmp_path: Path, shard_dir: Path, manifest: Manifest, window: int = 2):
    shards = select_shards(manifest, "train")
    assert len(shards) >= 4
    largest = max(e.bytes for e in manifest.entries.values())
    cache = ShardCache(tmp_path / "cache", 3 * largest, manifest, LocalFetcher(shard_dir))
    return ShardStream(WindowedSampler(shards, window, seed=0, balance=True), cache), cache


def test_epochs_cover_every_sample_with_a_three_shard_cache(
    tmp_path: Path, shard_dir: Path, manifest: Manifest
) -> None:
    stream, cache = _stream(tmp_path, shard_dir, manifest)
    total = sum(e.n_samples for e in manifest.entries.values() if e.split == "train")
    seen: Counter = Counter()
    with cache:
        for sample, jpeg, state in stream.samples(SamplerState()):
            if state.epoch == 2:  # first position of epoch 2: epochs 0 and 1 are done
                seen[(sample.episode_id, sample.frame)] += 1
                break
            assert jpeg[:2] == b"\xff\xd8"
            assert directory_size(cache.root) <= cache.limit_bytes
            seen[(sample.episode_id, sample.frame)] += 1
    assert len(seen) == total
    assert set(seen.values()) == {2}


def test_resume_mid_epoch_gives_the_same_samples(
    tmp_path: Path, shard_dir: Path, manifest: Manifest
) -> None:
    def keys(state: SamplerState, n: int, folder: str):
        stream, cache = _stream(tmp_path / folder, shard_dir, manifest)
        out = []
        with cache:
            for sample, _, position in stream.samples(state):
                out.append((sample.episode_id, sample.frame))
                if len(out) == n:
                    return out, position

    everything, _ = keys(SamplerState(), 100, "a")
    _, state = keys(SamplerState(), 37, "b")
    rest, _ = keys(SamplerState(**state.to_dict()), 63, "b")
    assert rest == everything[37:]


def test_window_that_cannot_fit_is_rejected_up_front(
    tmp_path: Path, shard_dir: Path, manifest: Manifest
) -> None:
    with pytest.raises(ValueError, match="window"):
        _stream(tmp_path, shard_dir, manifest, window=50)


def test_select_shards_refuses_mixed_split_versions(manifest: Manifest) -> None:
    next(iter(manifest.entries.values())).meta["split_id"] = "v0-deadbeef"
    with pytest.raises(SplitVersionError):
        select_shards(manifest, "train")


def test_select_shards_refuses_mixed_label_settings(manifest: Manifest) -> None:
    entry = next(iter(manifest.entries.values()))
    entry.meta["labels"] = {**entry.meta["labels"], "spacing_s": 0.25}
    with pytest.raises(ValueError, match="label"):
        select_shards(manifest, "train")


def test_select_shards_refuses_an_episode_in_two_shards(manifest: Manifest) -> None:
    a, b = list(manifest.entries.values())[:2]
    b.meta["episodes"] = [*b.meta["episodes"], a.meta["episodes"][0]]
    with pytest.raises(ValueError, match="two shards"):
        select_shards(manifest, "train")


def test_select_shards_with_no_match_is_an_error(manifest: Manifest) -> None:
    with pytest.raises(ValueError, match="test_town"):
        select_shards(manifest, "test_town")
