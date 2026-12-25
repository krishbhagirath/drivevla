import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from drivevla.data.adapters.nuscenes import (
    ROUTE_VISIBLE_M,
    RouteCommander,
    convert_nuscenes,
    iterate_json_array,
)
from drivevla.data.schema import Instruction, InstructionSource, InstructionType, NavCommand
from drivevla.data.sharding import ShardReader, make_shards
from drivevla.data.splits import default_spec
from drivevla.data.validation import validate_dataset
from drivevla.utils.manifest import Manifest
from drivevla.utils.storage import StorageGuard, StorageLimitError


def _path(turn: float, before: float, after: float, radius: float = 12.0) -> np.ndarray:
    """0.2 m polyline: straight, a 90 degree arc (turn is +1 left, -1 right, 0 none), straight."""
    step = 0.2
    arc = round(math.pi / 2 * radius / step) if turn else 0
    heading = np.concatenate(
        [np.zeros(round(before / step)), turn * np.arange(arc) * step / radius,
         np.full(round(after / step), turn * math.pi / 2)]
    )  # fmt: skip
    deltas = step * np.stack([np.cos(heading), np.sin(heading)], axis=1)
    return np.concatenate([[[0.0, 0.0]], np.cumsum(deltas, axis=0)])


@pytest.mark.parametrize(("turn", "command"), [(1, NavCommand.LEFT), (-1, NavCommand.RIGHT)])
def test_turn_command_appears_before_the_turn_and_ends_after_it(
    turn: float, command: NavCommand
) -> None:
    path = _path(turn, before=100, after=100)
    commander = RouteCommander(path)
    commands, distances = zip(*(commander.update(x, y) for x, y in path[::5]), strict=True)
    s = np.arange(len(commands)) * 1.0
    active = s[[c is command for c in commands]]
    assert {c for c in commands} == {NavCommand.FOLLOW_LANE, command}
    assert 100 - ROUTE_VISIBLE_M < active.min() < 85  # announced well ahead of the turn at 100 m
    assert 112 < active.max() < 130  # the arc ends at 118.8 m
    announced = [d for d in distances if d is not None]
    assert announced[0] > 10 and announced[-1] == 0
    assert all(a >= b for a, b in zip(announced, announced[1:], strict=False))


def test_straight_and_gently_curved_routes_are_follow_lane() -> None:
    for path in (_path(0, 100, 100), _path(1, 60, 60, radius=80)):
        commander = RouteCommander(path)
        assert {commander.update(x, y)[0] for x, y in path[::5]} == {NavCommand.FOLLOW_LANE}


def test_a_sideways_jump_in_the_route_is_not_a_turn() -> None:
    path = _path(0, 100, 100)
    path[500:, 1] += 3.3  # seen in the real data
    commander = RouteCommander(path)
    assert {commander.update(x, y)[0] for x, y in path[::5]} == {NavCommand.FOLLOW_LANE}


def test_commands_ignore_everything_beyond_the_visible_distance() -> None:
    """nuScenes cuts each route 50 m past the ego's last pose, so its end reveals the future."""
    assert ROUTE_VISIBLE_M < 50
    path = _path(1, before=100, after=100)
    for i in range(0, len(path), 25):
        end = i + int(ROUTE_VISIBLE_M / 0.2) + 2
        cut = RouteCommander(path[:end]).update(*path[i])
        assert cut == RouteCommander(path).update(*path[i])


def test_ego_far_from_the_route_gets_no_command() -> None:
    assert RouteCommander(_path(0, 100, 100)).update(50, 20) == (None, None)


def test_a_route_that_crosses_itself_is_followed_in_order() -> None:
    first, second = _path(1, 60, 20), _path(1, 0, 20)
    loop = [first]
    for k in range(1, 4):  # three more left turns come back over the start
        c, s = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        loop.append(second[1:] @ np.array([[c, s], [-s, c]]) + loop[-1][-1])
    path = np.concatenate(loop)
    commander = RouteCommander(path)
    for i in range(0, len(path), 5):
        commander.update(*path[i])
        assert commander.progress_m == pytest.approx(i * 0.2, abs=1.0)


def test_ego_is_not_snapped_to_a_later_part_of_the_route_next_to_it() -> None:
    out = np.stack([np.arange(0, 100, 0.2), np.zeros(500)], axis=1)
    back = np.stack([np.arange(100, 0, -0.2), np.full(500, 3.0)], axis=1)
    commander = RouteCommander(np.concatenate([out, back]))
    commander.update(0, 0)
    for x in range(0, 60, 5):
        commander.update(x, 2.0)  # drifting toward the lane it will come back on
        assert commander.progress_m == pytest.approx(x, abs=1.0)


def test_json_arrays_are_read_piece_by_piece(tmp_path: Path) -> None:
    records = [{"a": i, "text": '}{][, \\" \u00e9' * (i % 7)} for i in range(500)]
    path = tmp_path / "table.json"
    for indent in (None, 0):
        path.write_text(json.dumps(records, indent=indent), encoding="utf-8")
        assert list(iterate_json_array(path, chunk_chars=37)) == records
    path.write_text("[]")
    assert list(iterate_json_array(path)) == []
    path.write_text(json.dumps(records)[:-20])
    with pytest.raises(ValueError, match="table"):
        list(iterate_json_array(path))


# --- Conversion of a tiny fake download -------------------------------------------------------

SPEED = 8.0
T0 = 1531883530_000000  # microseconds


def _write_scene(root: Path, number: int, turn: float, *, route: bool = True) -> dict[str, list]:
    from PIL import Image

    name = f"scene-{number:04d}"
    path = _path(turn, before=70, after=200)
    ego = path[250:]  # the route starts 50 m before the ego
    n = 20 * 50  # 20 s at 50 Hz, 0.16 m per tick
    s = np.arange(n) * SPEED / 50
    along = np.arange(len(ego)) * 0.2
    xy = np.stack([np.interp(s, along, ego[:, k]) for k in (0, 1)], axis=1)
    heading = np.unwrap(np.arctan2(*np.gradient(xy, axis=0).T[::-1]))
    offset = np.array([1000.0, 600.0])

    can = root / "can_bus"
    can.mkdir(parents=True, exist_ok=True)
    poses = [
        {
            "utime": T0 + i * 20_000,
            "pos": [*(xy[i] + offset).tolist(), 0.0],
            "orientation": [math.cos(heading[i] / 2), 0.0, 0.0, math.sin(heading[i] / 2)],
            "vel": [SPEED, 0.0, 0.0],
            "accel": [0.1, 0.2, 9.8],
            "rotation_rate": [0.0, 0.0, 0.05],
        }
        for i in range(n)
    ]
    (can / f"{name}_pose.json").write_text(json.dumps(poses))
    if route:
        end = 250 + int((s[-1] + 50) / 0.2)
        (can / f"{name}_route.json").write_text(json.dumps((path[:end] + offset).tolist()))

    tables: dict[str, list] = {
        "scene": [{"token": f"s{number}", "name": name, "log_token": "log0",
                   "description": "Night, parked cars, turn left" if turn else "Rain, wait"}],
        "sample": [], "sample_data": [],
    }  # fmt: skip
    (root / "samples" / "CAM_FRONT").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(number)
    for k in range(38):  # 2 Hz key frames from 0.5 s on
        filename = f"samples/CAM_FRONT/{name}__CAM_FRONT__{k}.jpg"
        pixels = rng.integers(0, 255, size=(36, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / filename)
        tables["sample"].append({"token": f"{name}-{k}", "scene_token": f"s{number}"})
        common = {"sample_token": f"{name}-{k}", "calibrated_sensor_token": "cal0"}
        when = T0 + 500_000 * (k + 1)
        tables["sample_data"] += [
            {**common, "timestamp": when, "filename": filename, "is_key_frame": True},
            {**common, "timestamp": when + 80_000, "is_key_frame": False,
             "filename": filename.replace("samples", "sweeps")},
            {**common, "timestamp": when, "is_key_frame": True,
             "filename": filename.replace("CAM_FRONT", "CAM_FRONT_LEFT")},
        ]  # fmt: skip
    return tables


@pytest.fixture
def download(tmp_path: Path) -> Path:
    pytest.importorskip("PIL")
    root = tmp_path / "nuscenes"
    tables: dict[str, list] = {
        "log": [{"token": "log0", "logfile": "n015-2018-07-18", "location": "singapore-onenorth"}],
        # Camera axes (right, down, forward) mounted level, facing ego x.
        "calibrated_sensor": [
            {"token": "cal0", "translation": [1.7, 0.0, 1.5], "rotation": [0.5, -0.5, 0.5, -0.5],
             "camera_intrinsic": [[50.0, 0, 32.0], [0, 50.0, 18.0], [0, 0, 1]]}
        ],
    }  # fmt: skip
    for scene in (_write_scene(root, 1, turn=1), _write_scene(root, 2, turn=0, route=False)):
        for name, rows in scene.items():
            tables.setdefault(name, []).extend(rows)
    (root / "v1.0-trainval").mkdir()
    for name, rows in tables.items():
        (root / "v1.0-trainval" / f"{name}.json").write_text(json.dumps(rows, indent=0))
    return root


def _convert(download: Path, out: Path, **kwargs):
    return convert_nuscenes(
        download / "v1.0-trainval", download / "can_bus", download, out, **kwargs
    )


def _records(out: Path, scene: str) -> list[dict]:
    return [json.loads(line) for line in (out / scene / "frames.jsonl").read_text().splitlines()]


def test_converted_scenes_become_valid_shards(download: Path, tmp_path: Path) -> None:
    report = _convert(download, tmp_path / "raw")
    assert report.written == ["scene-0001", "scene-0002"] and report.skipped == {}
    make_shards(tmp_path / "raw", tmp_path / "shards", default_spec())
    manifest = Manifest.load(tmp_path / "shards" / "manifest.json")
    assert validate_dataset(manifest, tmp_path / "shards", default_spec()) == []
    (entry,) = manifest.entries.values()
    assert entry.source == "nuscenes"
    with ShardReader(tmp_path / "shards" / entry.path) as reader:
        samples = [reader.sample(i) for i in range(len(reader))]
        assert reader.camera("scene-0001").project([[21.7, 0.0]])[0] == pytest.approx(
            np.array([[32.0, 18.0 + 50 * 1.5 / 20]])
        )
    first = samples[0]
    assert first.timestamp == pytest.approx(0.5)
    assert first.ego.x == pytest.approx(1000 + 50 + 4.0, abs=0.01)
    assert first.ego.accel == (0.1, 0.2) and first.ego.yaw_rate == 0.05
    assert first.labels.waypoints[0] == pytest.approx((4.0, 0.0), abs=0.05)
    assert first.controls is None and first.last_controls is None
    turning = [s for s in samples if s.command is NavCommand.LEFT]
    assert turning and max(s.labels.waypoints[-1][1] for s in turning if s.labels.mask[-1]) > 3


def test_scene_metadata_is_mapped(download: Path, tmp_path: Path) -> None:
    _convert(download, tmp_path / "raw")
    night, rain = (
        _records(tmp_path / "raw", "scene-0001")[0],
        _records(tmp_path / "raw", "scene-0002")[0],
    )
    assert night["scenario"]["town"] == "singapore-onenorth"
    assert (night["scenario"]["time_of_day"], night["scenario"]["weather"]) == ("night", "dry")
    assert (rain["scenario"]["time_of_day"], rain["scenario"]["weather"]) == ("day", "rain")
    # Scenes cut from one drive overlap in place and time, so they must share a split.
    assert night["scenario"]["route_id"] == rain["scenario"]["route_id"] == "n015-2018-07-18"


def test_without_a_route_there_is_no_command_rather_than_a_guess(
    download: Path, tmp_path: Path
) -> None:
    _convert(download, tmp_path / "raw")
    assert {r["command"] for r in _records(tmp_path / "raw", "scene-0002")} == {None}


def test_human_instructions_are_used_and_marked(download: Path, tmp_path: Path) -> None:
    folder = tmp_path / "doscenes"
    folder.mkdir()
    for annotator, text in [(1, "turn left at the light"), (2, "")]:
        with (folder / f"doScenesAnnotations - Annotator {annotator}.csv").open("w") as f:
            csv.writer(f).writerows(
                [
                    ["Scene Number", "Instruction Type", "Instruction"],
                    ["1", "s", text],
                    ["2", "", ""],
                ]
            )

    def from_command(command: NavCommand, distance: float | None) -> Instruction:
        return Instruction("t", InstructionType.NAVIGATION, InstructionSource.TEMPLATE, "x")

    _convert(download, tmp_path / "raw", doscenes=folder, instruct=from_command)
    human = _records(tmp_path / "raw", "scene-0001")[0]["instruction"]
    assert (human["text"], human["source"]) == ("turn left at the light", "human")
    assert _records(tmp_path / "raw", "scene-0002")[0]["instruction"] is None  # no command either

    _convert(download, tmp_path / "raw2", instruct=from_command)
    assert _records(tmp_path / "raw2", "scene-0001")[0]["instruction"]["source"] == "template"


def test_rerun_skips_finished_scenes_and_partial_downloads_are_reported(
    download: Path, tmp_path: Path
) -> None:
    lost = download / "samples/CAM_FRONT/scene-0002__CAM_FRONT__3.jpg"
    lost.rename(tmp_path / "kept.jpg")
    report = _convert(download, tmp_path / "raw")
    assert report.written == ["scene-0001"]
    assert "1 of 38 images" in report.skipped["scene-0002"]
    (tmp_path / "kept.jpg").rename(lost)
    again = _convert(download, tmp_path / "raw")
    assert again.written == ["scene-0002"] and again.skipped == {}


def test_scene_without_can_bus_poses_is_skipped(download: Path, tmp_path: Path) -> None:
    (download / "can_bus" / "scene-0002_pose.json").unlink()
    assert "pose" in _convert(download, tmp_path / "raw").skipped["scene-0002"]


def test_conversion_respects_the_budget(download: Path, tmp_path: Path) -> None:
    guard = StorageGuard(tmp_path / "raw", 1000, 0, free_bytes=lambda _: 10**12)
    with pytest.raises(StorageLimitError):
        _convert(download, tmp_path / "raw", guard=guard)
    assert not (tmp_path / "raw").exists() or not list((tmp_path / "raw").iterdir())
