import io
import json
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from drivevla.data.sharding import make_shards
from drivevla.data.splits import default_spec
from drivevla.utils.manifest import Manifest

Image = pytest.importorskip("PIL.Image")
from drivevla.data.synthetic import write_raw_dataset, write_raw_episode  # noqa: E402
from drivevla.data.validation import dataset_stats, sample_grid, validate_dataset  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "data"


@pytest.fixture
def shards(tmp_path: Path) -> Path:
    write_raw_episode(tmp_path / "raw", "ep1", maneuver="left")
    make_shards(tmp_path / "raw", tmp_path / "shards", default_spec())
    return tmp_path / "shards"


def _tamper(shards: Path, edit: Callable[[str, bytes], bytes | None]) -> None:
    """Rewrite the only shard, passing each member through ``edit``, and re-hash it."""
    (path,) = shards.glob("*.tar")
    with tarfile.open(path) as tar:
        members = [(m.name, tar.extractfile(m).read()) for m in tar.getmembers()]
    with tarfile.open(path, "w") as tar:
        for name, data in members:
            data = edit(name, data)
            if data is not None:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    manifest = Manifest.load(shards / "manifest.json")
    entry = manifest.entries[path.name]
    manifest.add_file(
        shards, path.name, n_samples=entry.n_samples, split=entry.split, source=entry.source,
        meta=entry.meta,
    )  # fmt: skip
    manifest.save(shards / "manifest.json")


def _edit_records(change: Callable[[dict], None], frame: int | None = None):
    def edit(name: str, data: bytes) -> bytes:
        stem = name.rsplit("/", 1)[1]
        if not stem.endswith(".json") or not stem[:6].isdigit():
            return data
        if frame is not None and int(stem[:6]) != frame:
            return data
        record = json.loads(data)
        change(record)
        return json.dumps(record).encode()

    return edit


def _codes(shards: Path) -> set[str]:
    manifest = Manifest.load(shards / "manifest.json")
    return {issue.code for issue in validate_dataset(manifest, shards, default_spec())}


def test_clean_data_has_no_issues(shard_dir: Path) -> None:
    manifest = Manifest.load(shard_dir / "manifest.json")
    assert validate_dataset(manifest, shard_dir, default_spec()) == []


def test_truncated_image_is_caught(shards: Path) -> None:
    _tamper(shards, lambda n, d: d[: len(d) // 2] if n.endswith("000008.jpg") else d)
    assert _codes(shards) == {"image"}


def test_blank_image_is_caught(shards: Path) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 36)).save(buffer, "JPEG")
    _tamper(shards, lambda n, d: buffer.getvalue() if n.endswith("000008.jpg") else d)
    assert _codes(shards) == {"image"}


def test_nan_is_caught(shards: Path) -> None:
    _tamper(shards, _edit_records(lambda r: r["ego"].update(speed=float("nan")), frame=8))
    assert "schema" in _codes(shards)


def test_labels_shifted_by_one_step_are_caught(shards: Path) -> None:
    def shift(record: dict) -> None:
        points = record["labels"]["waypoints"]
        record["labels"]["waypoints"] = [*points[1:], None]

    _tamper(shards, _edit_records(shift))
    assert {"labels", "speed"} <= _codes(shards)


def test_labels_with_a_flipped_axis_are_caught(shards: Path) -> None:
    def flip(record: dict) -> None:
        points = record["labels"]["waypoints"]
        record["labels"]["waypoints"] = [p and [p[0], -p[1]] for p in points]

    _tamper(shards, _edit_records(flip))
    assert "labels" in _codes(shards)


def test_repeated_timestamp_is_caught(shards: Path) -> None:
    _tamper(shards, _edit_records(lambda r: r.update(timestamp=0.2), frame=8))  # same as frame 4
    assert "time" in _codes(shards)


def test_record_filed_under_the_wrong_frame_is_caught(shards: Path) -> None:
    _tamper(shards, _edit_records(lambda r: r.update(frame=9999), frame=8))
    assert "key" in _codes(shards)


def test_image_without_record_and_record_without_image_are_caught(shards: Path) -> None:
    _tamper(shards, lambda n, d: None if n.endswith(("000008.jpg", "000012.json")) else d)
    assert {"pair", "count"} <= _codes(shards)


def test_shard_in_the_wrong_split_is_caught(shards: Path) -> None:
    _tamper(shards, _edit_records(lambda r: r["scenario"].update(town="Town05")))
    assert "split" in _codes(shards)


def test_corrupt_pose_log_is_caught(shards: Path) -> None:
    _tamper(shards, lambda n, d: d[:50] if n.endswith("poses.npz") else d)
    assert "poses" in _codes(shards)


def test_checksum_and_missing_shards_are_caught(shards: Path) -> None:
    (path,) = shards.glob("*.tar")
    path.write_bytes(b"not a tar")
    assert _codes(shards) == {"file"}
    path.unlink()
    assert _codes(shards) == {"file"}


def test_stats_count_what_is_there(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    write_raw_episode(raw, "a", maneuver="left", town="Town03", speed=8.0)
    write_raw_episode(raw, "b", maneuver="straight", town="Town04", speed=4.0)
    make_shards(raw, tmp_path / "out", default_spec())
    manifest = Manifest.load(tmp_path / "out" / "manifest.json")
    stats = dataset_stats(manifest, tmp_path / "out")
    total = sum(e.n_samples for e in manifest.entries.values())
    assert stats["samples"] == total and stats["episodes"] == 2
    assert stats["samples_by"]["town"] == {"Town03": total // 2, "Town04": total // 2}
    assert set(stats["samples_by"]["maneuver"]) >= {"LEFT"}
    assert sum(stats["histograms"]["speed_mps"]["counts"]) == total
    assert stats["hours"] == pytest.approx(2 * (total / 2 - 1) * 0.2 / 3600)
    json.dumps(stats)


def test_grid_draws_the_waypoints(shard_dir: Path) -> None:
    manifest = Manifest.load(shard_dir / "manifest.json")
    grid = sample_grid(manifest, shard_dir, rows=2, columns=3, seed=0)
    plain = sample_grid(manifest, shard_dir, rows=2, columns=3, seed=0, draw=False)
    assert grid.size == plain.size == (3 * 64, 2 * 36)
    assert (np.asarray(grid) != np.asarray(plain)).any()


def test_scripts_build_validate_and_report(tmp_path: Path) -> None:
    def run(script: str, *args: object) -> subprocess.CompletedProcess:
        command = [sys.executable, str(SCRIPTS / script), *map(str, args)]
        return subprocess.run(command, capture_output=True, text=True)

    write_raw_dataset(tmp_path / "raw", n_episodes=3, seed=0)
    (tmp_path / "hw.yaml").write_text("storage: {budget_gb: 1, min_free_gb: 0.001}\n")
    out = tmp_path / "shards"
    built = run(
        "make_shards.py", "--raw", tmp_path / "raw", "--out", out,
        "--hardware-config", tmp_path / "hw.yaml", "--storage-root", tmp_path,
    )  # fmt: skip
    assert built.returncode == 0, built.stderr

    assert run("validate.py", "--shards", out).returncode == 0
    report = run(
        "stats.py", "--shards", out, "--json", tmp_path / "s.json", "--grid", tmp_path / "g.jpg"
    )
    assert report.returncode == 0, report.stderr
    assert json.loads((tmp_path / "s.json").read_text())["episodes"] == 3
    assert Image.open(tmp_path / "g.jpg").size[0] > 0

    next(out.glob("*.tar")).write_bytes(b"broken")
    broken = run("validate.py", "--shards", out)
    assert broken.returncode == 1 and "file" in broken.stdout
