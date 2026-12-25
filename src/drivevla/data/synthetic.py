"""Tiny made-up episodes in the raw recorder layout, for tests and CPU smoke runs.

The images are noise with a horizon. They carry no driving information, so nothing trained on
them means anything.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drivevla.data.camera import Camera
from drivevla.data.geometry import wrap_angle
from drivevla.data.labels import PoseLog
from drivevla.data.schema import SCHEMA_VERSION, NavCommand

_TURN_SIGN = {"straight": 0.0, "left": 1.0, "right": -1.0}
_COMMAND = {
    "straight": NavCommand.STRAIGHT,
    "left": NavCommand.LEFT,
    "right": NavCommand.RIGHT,
}
TICK_HZ = 20
TICKS_PER_FRAME = 4  # images at 5 Hz


def write_raw_episode(
    raw: Path,
    episode_id: str,
    *,
    maneuver: str = "straight",
    town: str = "Town03",
    weather: str = "ClearNoon",
    route_id: str | None = None,
    speed: float = 8.0,
    duration_s: float = 8.0,
    turn_radius_m: float = 15.0,
    image_size: tuple[int, int] = (64, 36),
    seed: int = 0,
) -> Path:
    """Drive straight for 2 s, make a 90 degree turn (or go straight on), then drive straight."""
    from PIL import Image

    folder = Path(raw) / episode_id
    (folder / "images").mkdir(parents=True)

    n = round(duration_s * TICK_HZ) + 1
    t = np.arange(n) / TICK_HZ
    turn_start, turn_time = 2.0, (np.pi / 2) * turn_radius_m / speed
    yaw_rate = _TURN_SIGN[maneuver] * speed / turn_radius_m
    yaw = yaw_rate * np.clip(t - turn_start, 0.0, turn_time)
    turning = (t >= turn_start) & (t < turn_start + turn_time)
    middle = (yaw[1:] + yaw[:-1]) / 2
    x = np.concatenate([[0.0], np.cumsum(np.cos(middle)) * speed / TICK_HZ])
    y = np.concatenate([[0.0], np.cumsum(np.sin(middle)) * speed / TICK_HZ])
    yaw = wrap_angle(yaw)
    PoseLog(t, x, y, np.zeros(n), yaw, np.full(n, speed)).save(folder / "poses.npz")

    width, height = image_size
    camera = Camera.from_fov(width, height, fov_deg=90, x=1.5, z=2.0)
    (folder / "camera.json").write_text(json.dumps(camera.to_dict()))

    rng = np.random.default_rng(seed)
    lines = []
    for tick in range(0, n, TICKS_PER_FRAME):
        near_turn = turn_start - 1.0 <= t[tick] < turn_start + turn_time
        command = _COMMAND[maneuver] if near_turn else NavCommand.FOLLOW_LANE
        name = command.name.lower().replace("_", " ")
        controls = {"steer": 0.0, "throttle": 0.4, "brake": 0.0}
        record = {
            "schema_version": SCHEMA_VERSION,
            "source": "carla",
            "episode_id": episode_id,
            "frame": tick,
            "timestamp": float(t[tick]),
            "ego": {
                "x": float(x[tick]),
                "y": float(y[tick]),
                "z": 0.0,
                "yaw": float(yaw[tick]),
                "speed": speed,
                "accel": [0.0, 0.0],
                "yaw_rate": yaw_rate if turning[tick] else 0.0,
            },
            "last_controls": controls,
            "controls": controls,
            "command": int(command),
            "instruction": {
                "text": f"Synthetic instruction: {name}.",
                "type": "navigation",
                "source": "template",
                "template_id": f"synthetic_{command.name.lower()}",
            },
            "scenario": {"town": town, "weather": weather, "route_id": route_id or episode_id},
            "events": {"collision": False, "red_light": False, "lane_invasion": False},
        }
        lines.append(json.dumps(record))
        pixels = rng.integers(0, 60, size=(height, width, 3), dtype=np.uint8)
        pixels[: height // 2] += 150
        Image.fromarray(pixels).save(folder / "images" / f"{tick:06d}.jpg", quality=80)
    (folder / "frames.jsonl").write_text("\n".join(lines) + "\n")
    return folder


def write_raw_dataset(raw: Path, n_episodes: int, seed: int = 0) -> None:
    """Episodes with mixed maneuvers, each on its own route, in non-held-out towns."""
    for i in range(n_episodes):
        write_raw_episode(
            raw,
            f"synthetic_{i:04d}",
            maneuver=("straight", "left", "right")[i % 3],
            town=("Town03", "Town04")[i % 2],
            seed=seed * 100_003 + i,
        )
