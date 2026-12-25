import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

from drivevla.data.labels import LabelConfig, PoseLog, make_labels
from drivevla.data.schema import SchemaError
from drivevla.data.sharding import ShardingError, ShardReader, make_shards
from drivevla.data.splits import default_spec
from drivevla.utils.manifest import Manifest, verify_files
from drivevla.utils.storage import StorageGuard, StorageLimitError

pytest.importorskip("PIL")
from drivevla.data.synthetic import write_raw_dataset, write_raw_episode  # noqa: E402

SPEC = default_spec()


def _manifest(out: Path) -> Manifest:
    return Manifest.load(out / "manifest.json")


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    write_raw_dataset(tmp_path / "raw", n_episodes=6, seed=1)
    return tmp_path / "raw"


def test_every_episode_is_in_exactly_one_shard_of_its_own_split(raw: Path, tmp_path: Path) -> None:
    write_raw_episode(raw, "town05_a", town="Town05")
    write_raw_episode(raw, "wet_a", weather="WetSunset")
    make_shards(raw, tmp_path / "out", SPEC, target_bytes=300_000)
    manifest = _manifest(tmp_path / "out")
    seen: dict[str, str] = {}
    for entry in manifest.entries.values():
        for episode in entry.meta["episodes"]:
            assert episode not in seen
            seen[episode] = entry.split
    assert set(seen) == {p.name for p in raw.iterdir()}
    assert seen["town05_a"] == "test_town" and seen["wet_a"] == "test_weather"
    assert verify_files(manifest, tmp_path / "out").ok
    assert {e.meta["split_id"] for e in manifest.entries.values()} == {SPEC.split_id}


def test_shard_contents_match_the_raw_episode(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_raw_episode(raw, "ep1")
    make_shards(raw, tmp_path / "out", SPEC)
    (entry,) = _manifest(tmp_path / "out").entries.values()
    with ShardReader(tmp_path / "out" / entry.path) as reader:
        assert len(reader) == entry.n_samples > 0
        log = PoseLog.load(raw / "ep1" / "poses.npz")
        np.testing.assert_array_equal(reader.poses("ep1").x, log.x)
        assert reader.camera("ep1") is not None
        for i in range(len(reader)):
            sample, jpeg = reader.read(i)
            assert sample.labels == make_labels(log, sample.timestamp)
            assert jpeg == (raw / "ep1" / "images" / f"{sample.frame:06d}.jpg").read_bytes()


def test_frames_with_no_known_future_are_dropped(tmp_path: Path) -> None:
    write_raw_episode(tmp_path / "raw", "ep1")
    make_shards(tmp_path / "raw", tmp_path / "out", SPEC)
    (entry,) = _manifest(tmp_path / "out").entries.values()
    n_raw = len((tmp_path / "raw/ep1/frames.jsonl").read_text().splitlines())
    with ShardReader(tmp_path / "out" / entry.path) as reader:
        assert 0 < len(reader) < n_raw
        assert all(any(reader.read(i)[0].labels.mask) for i in range(len(reader)))


def test_commands_are_recorded_in_sample_order(raw: Path, tmp_path: Path) -> None:
    make_shards(raw, tmp_path / "out", SPEC, target_bytes=300_000)
    for entry in _manifest(tmp_path / "out").entries.values():
        runs = [c for c, n in entry.meta["commands"] for _ in range(n)]
        with ShardReader(tmp_path / "out" / entry.path) as reader:
            assert runs == [reader.read(i)[0].command for i in range(len(reader))]


def test_shards_stay_near_the_target_size(raw: Path, tmp_path: Path) -> None:
    make_shards(raw, tmp_path / "out", SPEC, target_bytes=300_000)
    entries = _manifest(tmp_path / "out").entries.values()
    assert len(entries) > 1
    assert all(e.bytes <= 300_000 or len(e.meta["episodes"]) == 1 for e in entries)


def test_rerun_builds_nothing_and_new_episodes_get_new_shards(raw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = make_shards(raw, out, SPEC, target_bytes=300_000)
    assert first
    before = {p.name: p.read_bytes() for p in out.glob("*.tar")}
    assert make_shards(raw, out, SPEC, target_bytes=300_000) == []

    write_raw_episode(raw, "a_new_one")
    (added,) = make_shards(raw, out, SPEC, target_bytes=300_000)
    assert _manifest(out).entries[added].meta["episodes"] == ["a_new_one"]
    assert {name: (out / name).read_bytes() for name in before} == before


def test_a_lost_shard_is_rebuilt_byte_for_byte(raw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    name = make_shards(raw, out, SPEC, target_bytes=300_000)[0]
    original = (out / name).read_bytes()
    (out / name).unlink()
    assert make_shards(raw, out, SPEC, target_bytes=300_000) == [name]
    assert (out / name).read_bytes() == original


def test_an_archived_shard_is_not_rebuilt_after_cleanup(raw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    name = make_shards(raw, out, SPEC, target_bytes=300_000)[0]
    manifest = _manifest(out)
    manifest.record_location(name, "laptop", archive=True)
    manifest.save(out / "manifest.json")
    (out / name).unlink()
    assert make_shards(raw, out, SPEC, target_bytes=300_000) == []


def test_a_corrupt_shard_stops_the_build(raw: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    name = make_shards(raw, out, SPEC, target_bytes=300_000)[0]
    (out / name).write_bytes(b"garbage")
    with pytest.raises(ShardingError, match="corrupt"):
        make_shards(raw, out, SPEC, target_bytes=300_000)


def test_changing_settings_in_the_same_folder_is_refused(raw: Path, tmp_path: Path) -> None:
    make_shards(raw, tmp_path / "out", SPEC)
    write_raw_episode(raw, "extra")
    with pytest.raises(ShardingError, match="settings"):
        make_shards(raw, tmp_path / "out", SPEC, labels=LabelConfig(horizon_steps=8))


def test_reencode_changes_resolution(tmp_path: Path) -> None:
    import io

    from PIL import Image

    write_raw_episode(tmp_path / "raw", "ep1", image_size=(64, 36))
    make_shards(tmp_path / "raw", tmp_path / "out", SPEC, image_size=(32, 18), jpeg_quality=80)
    (entry,) = _manifest(tmp_path / "out").entries.values()
    with ShardReader(tmp_path / "out" / entry.path) as reader:
        assert Image.open(io.BytesIO(reader.read(0)[1])).size == (32, 18)
        assert (reader.camera("ep1").width, reader.camera("ep1").height) == (32, 18)


def test_missing_image_and_bad_record_name_the_episode(tmp_path: Path) -> None:
    folder = write_raw_episode(tmp_path / "raw", "ep1")
    shutil.copytree(folder, tmp_path / "raw2" / "ep1")
    next((folder / "images").iterdir()).unlink()
    with pytest.raises(ShardingError, match="ep1"):
        make_shards(tmp_path / "raw", tmp_path / "out", SPEC)

    frames = tmp_path / "raw2/ep1/frames.jsonl"
    lines = frames.read_text().splitlines()
    record = json.loads(lines[2])
    record["ego"]["speed"] = "fast"
    lines[2] = json.dumps(record)
    frames.write_text("\n".join(lines))
    with pytest.raises(SchemaError, match=r"ep1.*ego\.speed"):
        make_shards(tmp_path / "raw2", tmp_path / "out2", SPEC)


def test_budget_is_checked_before_writing(raw: Path, tmp_path: Path) -> None:
    guard = StorageGuard(tmp_path / "out", 1000, 0, free_bytes=lambda _: 10**12)
    with pytest.raises(StorageLimitError):
        make_shards(raw, tmp_path / "out", SPEC, guard=guard)
    assert not list((tmp_path / "out").glob("*.tar"))


def test_shards_are_plain_webdataset_tars(shard_dir: Path) -> None:
    """Every sample is a pair of adjacent files sharing the key before the first dot."""
    with tarfile.open(next(iter(sorted(shard_dir.glob("*.tar"))))) as tar:
        names = [n for n in tar.getnames() if n.rsplit("/", 1)[1][:6].isdigit()]
    assert names and len(names) % 2 == 0
    for jpg, record in zip(names[::2], names[1::2], strict=True):
        assert jpg.removesuffix(".jpg") == record.removesuffix(".json")
