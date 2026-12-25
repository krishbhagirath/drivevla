from collections import Counter
from itertools import islice
from pathlib import Path

import pytest

from drivevla.data.cache import LocalFetcher, ShardCache
from drivevla.data.mixing import MixedStream, MixState, SourceMixer, telemetry_stats
from drivevla.data.sampler import WindowedSampler
from drivevla.data.sharding import make_shards
from drivevla.data.splits import default_spec
from drivevla.data.stream import ShardStream, select_shards
from drivevla.utils.manifest import Manifest


@pytest.mark.parametrize("real", [0.5, 0.25, 0.1, 1 / 3])
def test_ratio_holds_overall_and_in_every_batch(real: float) -> None:
    mixer = SourceMixer({"carla": 1 - real, "nuscenes": real})
    state, picks = MixState(), []
    for _ in range(3200):
        name, state = mixer.pick(state)
        picks.append(name)
    assert picks.count("nuscenes") / len(picks) == pytest.approx(real, abs=0.02)
    for i in range(0, len(picks), 32):
        assert abs(picks[i : i + 32].count("nuscenes") - 32 * real) <= 1


def test_weights_are_relative_and_validated() -> None:
    mixer, state, picks = SourceMixer({"a": 3, "b": 1}), MixState(), Counter()
    for _ in range(400):
        name, state = mixer.pick(state)
        picks[name] += 1
    assert picks == {"a": 300, "b": 100}
    for bad in ({}, {"a": 0}, {"a": 1, "b": -1}):
        with pytest.raises(ValueError):
            SourceMixer(bad)


@pytest.fixture(scope="module")
def two_sources(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("PIL")
    from drivevla.data.synthetic import write_raw_dataset, write_raw_episode

    root = tmp_path_factory.mktemp("mixed")
    write_raw_dataset(root / "raw", n_episodes=6, seed=0)
    for i in range(3):
        folder = write_raw_episode(root / "raw", f"real_{i}", speed=4.0, route_id=f"q{i}")
        frames = folder / "frames.jsonl"
        text = frames.read_text().replace('"source": "carla"', '"source": "nuscenes"')
        frames.write_text(text.replace('"accel": [0.0, 0.0]', '"accel": null'))
    make_shards(root / "raw", root / "shards", default_spec(), target_bytes=300_000)
    return root / "shards"


def _mixed(shards: Path, cache_root: Path) -> tuple[MixedStream, ShardCache]:
    manifest = Manifest.load(shards / "manifest.json")
    for name in manifest.entries:
        manifest.record_location(name, "laptop", archive=True)
    cache = ShardCache(cache_root, 10**8, manifest, LocalFetcher(shards))
    streams = {
        source: ShardStream(
            WindowedSampler(select_shards(manifest, "train", source=source), 1, seed=0), cache
        )
        for source in ("carla", "nuscenes")
    }
    return MixedStream(streams, {"carla": 3, "nuscenes": 1}), cache


def test_mixed_stream_keeps_the_ratio_and_resumes(two_sources: Path, tmp_path: Path) -> None:
    mixed, cache = _mixed(two_sources, tmp_path / "a")
    with cache:
        everything = [(s.source, s.episode_id, s.frame, state)
                      for s, _, state in islice(mixed.samples(MixState()), 400)]  # fmt: skip
    assert sum(e[0] == "nuscenes" for e in everything) == 100

    state = MixState.from_dict(everything[122][3].to_dict())
    mixed, cache = _mixed(two_sources, tmp_path / "b")
    with cache:
        rest = [(s.source, s.episode_id, s.frame) for s, _, _ in islice(mixed.samples(state), 100)]
    assert rest == [e[:3] for e in everything[123:223]]


def test_select_shards_by_source(two_sources: Path) -> None:
    manifest = Manifest.load(two_sources / "manifest.json")
    both = {s.name for s in select_shards(manifest, "train")}
    parts = [
        {s.name for s in select_shards(manifest, "train", source=x)} for x in ("carla", "nuscenes")
    ]
    assert parts[0] | parts[1] == both and not parts[0] & parts[1]
    with pytest.raises(ValueError, match="waymo"):
        select_shards(manifest, "train", source="waymo")


def test_telemetry_stats_are_per_source_and_train_only(two_sources: Path) -> None:
    manifest = Manifest.load(two_sources / "manifest.json")
    stats = telemetry_stats(manifest, two_sources)
    assert stats["carla"]["speed"]["mean"] == pytest.approx(8.0)
    assert stats["nuscenes"]["speed"]["mean"] == pytest.approx(4.0)
    assert stats["carla"]["speed"]["std"] == pytest.approx(0.0)
    assert stats["nuscenes"]["accel_forward"] is None  # never recorded there
    n_train = sum(e.n_samples for e in manifest.entries.values() if e.split == "train")
    assert sum(s["speed"]["count"] for s in stats.values()) == n_train
