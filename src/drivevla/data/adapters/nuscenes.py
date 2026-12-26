"""nuScenes front-camera key frames + CAN bus poses -> raw episodes (docs/datasets.md).

One nuScenes scene becomes one episode folder, which ``make_shards`` then packs like any other.

Commands come from the CAN bus expansion's *route*: the path the driver was told to follow, not
the one they drove. That avoids the usual leak of working out "turn left" from the label. One
trap remains. Each route file is cut 50 m after the ego's last pose, so where it ends gives away
where the ego will be. :class:`RouteCommander` therefore never looks further than 45 m ahead.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from drivevla.data.camera import Camera
from drivevla.data.labels import PoseLog
from drivevla.data.schema import (
    SCHEMA_VERSION,
    Instruction,
    InstructionSource,
    InstructionType,
    NavCommand,
)
from drivevla.utils.storage import StorageGuard

InstructionMaker = Callable[[NavCommand, "float | None"], Instruction]
"""Turns a command and the distance to its turn into text. Sees nothing else, so cannot leak."""

# --- Route -> command -------------------------------------------------------------------------

ROUTE_VISIBLE_M = 45.0  # must stay below 50, see the module docstring
_CHORD_M = 10  # headings are measured over chords this long, which irons out sideways jumps
_HALF_SPAN_M = 15  # each point is judged by the route this far either side of it
_TURN_RAD = math.radians(45)
_MAX_OFF_ROUTE_M = 8.0


class RouteCommander:
    """Turn command from the planned route, for an ego that is followed along it.

    Call :meth:`update` with successive ego positions. Only LEFT, RIGHT and FOLLOW_LANE are
    produced: without the lane map, driving straight over a junction looks like following a lane.
    """

    def __init__(self, route: ArrayLike) -> None:
        route = np.asarray(route, dtype=np.float64)
        step = np.linalg.norm(np.diff(route, axis=0), axis=1)
        route = route[np.concatenate([[True], step > 1e-6])]
        length = np.concatenate([[0.0], np.cumsum(step[step > 1e-6])])
        grid = np.arange(0.0, length[-1] + 1e-9, 1.0)  # one point per metre: index == metres
        self._points = np.stack([np.interp(grid, length, route[:, k]) for k in (0, 1)], axis=1)
        self.progress_m: float | None = None

    def _locate(self, x: float, y: float) -> int | None:
        """Index of the ego on the route. Searches near the last position, as routes can cross."""
        low, high = 0, len(self._points)
        if self.progress_m is not None:
            low, high = max(0, int(self.progress_m) - 5), int(self.progress_m) + 31
        distance = np.linalg.norm(self._points[low:high] - (x, y), axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] > _MAX_OFF_ROUTE_M:
            self.progress_m = None
            return None
        self.progress_m = float(low + nearest)
        return low + nearest

    def _bend(self, at: NDArray[np.int64]) -> NDArray[np.float64]:
        """Heading change across each point, left positive."""
        p = self._points
        before = p[at - _HALF_SPAN_M + _CHORD_M] - p[at - _HALF_SPAN_M]
        after = p[at + _HALF_SPAN_M] - p[at + _HALF_SPAN_M - _CHORD_M]
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        return np.arctan2(cross, (before * after).sum(axis=1))

    def update(self, x: float, y: float) -> tuple[NavCommand | None, float | None]:
        """(command, metres to the turn). (None, None) if the ego has left the route."""
        here = self._locate(x, y)
        if here is None:
            return None, None
        end = min(here + int(ROUTE_VISIBLE_M), len(self._points) - 1)
        candidates = np.arange(max(here, _HALF_SPAN_M), end - _HALF_SPAN_M + 1)
        if len(candidates):
            bend = self._bend(candidates)
            turning = np.flatnonzero(np.abs(bend) >= _TURN_RAD)
            if len(turning):
                first = turning[0]
                command = NavCommand.LEFT if bend[first] > 0 else NavCommand.RIGHT
                return command, float(candidates[first] - here)
        return NavCommand.FOLLOW_LANE, None


# --- Reading the download ---------------------------------------------------------------------


def iterate_json_array(path: Path, chunk_chars: int = 1 << 22) -> Iterator[Any]:
    """Yield the objects of a huge JSON array one by one. ``sample_data.json`` is 1.3 GB."""
    decoder = json.JSONDecoder()
    skip = re.compile(r"[\s,]*")
    with Path(path).open(encoding="utf-8") as f:
        buffer = f.read(chunk_chars).lstrip()
        if not buffer.startswith("["):
            raise ValueError(f"{path} is not a JSON array")
        position = 1
        while True:
            position = skip.match(buffer, position).end()
            if buffer.startswith("]", position):
                return
            try:
                item, position = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                more = f.read(max(chunk_chars, len(buffer) - position))
                if not more:
                    raise ValueError(f"{path} ends early or is damaged") from None
                buffer, position = buffer[position:] + more, 0
                continue
            yield item


def _table(meta: Path, name: str) -> list[dict[str, Any]]:
    return json.loads((meta / f"{name}.json").read_text(encoding="utf-8"))


def _rotation_matrix(quaternion: ArrayLike) -> NDArray[np.float64]:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _camera(calibration: Mapping[str, Any], width: int, height: int) -> Camera:
    # nuScenes camera axes are right, down, forward. Ours are forward, left, up.
    right, down, forward = _rotation_matrix(calibration["rotation"]).T
    left, up = -right, -down
    (fx, _, cx), (_, fy, cy), _ = calibration["camera_intrinsic"]
    x, y, z = calibration["translation"]
    return Camera(
        width, height, fx, fy, cx, cy, x, y, z,
        yaw=math.atan2(forward[1], forward[0]),
        pitch=math.asin(max(-1.0, min(1.0, -forward[2]))),
        roll=math.atan2(left[2], up[2]),
    )  # fmt: skip


@dataclass(frozen=True)
class _CanPoses:
    """The 50 Hz ego pose messages of one scene. Times are seconds from the first message."""

    start_us: int
    log: PoseLog
    accel: NDArray[np.float64]
    yaw_rate: NDArray[np.float64]

    @classmethod
    def load(cls, path: Path) -> _CanPoses:
        messages = json.loads(path.read_text(encoding="utf-8"))
        by_time = {message["utime"]: message for message in messages}  # drops repeated messages
        times = sorted(by_time)
        rows = [by_time[t] for t in times]
        rotations = [_rotation_matrix(row["orientation"]) for row in rows]
        x, y, z = np.array([row["pos"] for row in rows], dtype=np.float64).T
        return cls(
            start_us=times[0],
            log=PoseLog(
                t=(np.array(times) - times[0]) / 1e6,
                x=x,
                y=y,
                z=z,
                yaw=np.array([math.atan2(r[1, 0], r[0, 0]) for r in rotations]),
                speed=np.array([row["vel"][0] for row in rows]),
            ),
            accel=np.array([row["accel"][:2] for row in rows], dtype=np.float64),
            yaw_rate=np.array([row["rotation_rate"][2] for row in rows], dtype=np.float64),
        )

    def at(self, t: float) -> dict[str, Any]:
        """The ``ego`` record at time ``t``."""

        def value(column: NDArray[np.float64]) -> float:
            return float(np.interp(t, self.log.t, column))

        yaw = value(np.unwrap(self.log.yaw))
        return {
            "x": value(self.log.x),
            "y": value(self.log.y),
            "z": value(self.log.z),
            "yaw": math.atan2(math.sin(yaw), math.cos(yaw)),
            "speed": value(self.log.speed),
            "accel": [value(self.accel[:, 0]), value(self.accel[:, 1])],
            "yaw_rate": value(self.yaw_rate),
        }


def _read_doscenes(folder: Path) -> dict[int, list[str]]:
    """Human-written instructions per scene number, from all annotators."""
    texts: dict[int, list[str]] = defaultdict(list)
    for path in sorted(Path(folder).glob("*.csv")):
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                number = (row.get("Scene Number") or "").strip()
                text = " ".join((row.get("Instruction") or "").split())
                if number.isdigit() and text:
                    texts[int(number)].append(text)
    return texts


# --- Conversion -------------------------------------------------------------------------------


@dataclass
class ConversionReport:
    written: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # scene -> reason


def convert_nuscenes(
    meta: Path,
    can_bus: Path,
    images: Path,
    out: Path,
    *,
    doscenes: Path | None = None,
    instruct: InstructionMaker | None = None,
    seed: int = 0,
    guard: StorageGuard | None = None,
) -> ConversionReport:
    """Convert every scene whose files are all there. Finished scenes are skipped on a rerun.

    Args:
        meta: the ``v1.0-trainval`` table folder.
        can_bus: folder with ``scene-0001_pose.json`` and friends.
        images: folder that contains ``samples/CAM_FRONT``.
        doscenes: folder with the doScenes annotation CSVs. Where a scene has human-written
            instructions, one is picked by ``seed`` and used for all its frames.
        instruct: makes text from the route command for scenes without a human instruction.
    """
    meta, can_bus, images, out = Path(meta), Path(can_bus), Path(images), Path(out)
    human = _read_doscenes(doscenes) if doscenes else {}
    logs = {log["token"]: log for log in _table(meta, "log")}
    scenes = {scene["token"]: scene for scene in _table(meta, "scene")}
    scene_of = {sample["token"]: sample["scene_token"] for sample in _table(meta, "sample")}
    calibrations = {c["token"]: c for c in _table(meta, "calibrated_sensor")}
    frames: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in iterate_json_array(meta / "sample_data.json"):
        if row["is_key_frame"] and row["filename"].startswith("samples/CAM_FRONT/"):
            frames[scene_of[row["sample_token"]]].append(row)

    report = ConversionReport()
    todo = []
    for token, scene in sorted(scenes.items(), key=lambda item: item[1]["name"]):
        name = scene["name"]
        if (out / name).exists():
            continue
        lost = sum(not (images / row["filename"]).is_file() for row in frames[token])
        if not frames[token] or lost:
            report.skipped[name] = f"{lost} of {len(frames[token])} images are not downloaded"
        elif not (can_bus / f"{name}_pose.json").is_file():
            report.skipped[name] = "no CAN bus pose log"
        else:
            todo.append((scene, sorted(frames[token], key=lambda row: row["timestamp"])))

    if guard is not None:
        sizes = ((images / row["filename"]).stat().st_size for _, rows in todo for row in rows)
        guard.check(sum(sizes) + 1_000_000 * len(todo))  # 1 MB per scene for the rest

    for scene, rows in todo:
        name = scene["name"]
        texts = human.get(int(name.rsplit("-", 1)[1]), [])
        instruction = None
        if texts:
            pick = int(hashlib.sha256(f"{seed}/{name}".encode()).hexdigest(), 16) % len(texts)
            instruction = Instruction(
                texts[pick], InstructionType.NAVIGATION, InstructionSource.HUMAN
            )
        route = can_bus / f"{name}_route.json"
        commander = None
        if route.is_file():
            commander = RouteCommander(json.loads(route.read_text(encoding="utf-8")))
        partial = out / f".{name}.partial"
        if partial.exists():
            shutil.rmtree(partial)  # left by an interrupted run
        _write_episode(
            partial, scene, logs[scene["log_token"]], rows, images,
            _CanPoses.load(can_bus / f"{name}_pose.json"), commander,
            calibrations[rows[0]["calibrated_sensor_token"]], instruction, instruct,
        )  # fmt: skip
        partial.rename(out / name)
        report.written.append(name)
    return report


def _write_episode(
    folder: Path,
    scene: Mapping[str, Any],
    log: Mapping[str, Any],
    rows: list[dict[str, Any]],
    images: Path,
    poses: _CanPoses,
    commander: RouteCommander | None,
    calibration: Mapping[str, Any],
    human: Instruction | None,
    instruct: InstructionMaker | None,
) -> None:
    from PIL import Image

    (folder / "images").mkdir(parents=True)
    poses.log.save(folder / "poses.npz")
    with Image.open(images / rows[0]["filename"]) as image:
        camera = _camera(calibration, *image.size)
    (folder / "camera.json").write_text(json.dumps(camera.to_dict()), encoding="utf-8")

    description = scene["description"].lower()
    records = []
    for frame, row in enumerate(rows):
        t = (row["timestamp"] - poses.start_us) / 1e6
        if not poses.log.t[0] <= t <= poses.log.t[-1]:
            continue  # the first or last image can fall outside the pose log
        ego = poses.at(t)
        command, distance = commander.update(ego["x"], ego["y"]) if commander else (None, None)
        instruction = human
        if instruction is None and instruct is not None and command is not None:
            instruction = instruct(command, distance)
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "source": "nuscenes",
                "episode_id": scene["name"],
                "frame": frame,
                "timestamp": t,
                "ego": ego,
                "command": None if command is None else int(command),
                "instruction": None if instruction is None else asdict(instruction),
                "scenario": {
                    "town": log["location"],
                    "weather": "rain" if "rain" in description else "dry",
                    "time_of_day": "night" if "night" in description else "day",
                    # Scenes from one drive overlap in place and time: keep them in one split.
                    "route_id": log["logfile"],
                },
            }
        )
        shutil.copyfile(images / row["filename"], folder / "images" / f"{frame:06d}.jpg")
    lines = [json.dumps(record) + "\n" for record in records]
    (folder / "frames.jsonl").write_text("".join(lines), encoding="utf-8")
