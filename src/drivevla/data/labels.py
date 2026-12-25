"""Future-waypoint and target-speed labels from a high-rate pose log.

Only labels look at the future. Nothing in this module may be used to build a model input.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from drivevla.data.geometry import world_to_ego
from drivevla.data.schema import Labels

_TIME_EPS = 1e-6  # seconds; absorbs float error in t + k * spacing


@dataclass(frozen=True)
class LabelConfig:
    horizon_steps: int = 4
    spacing_s: float = 0.5
    target_speed_lookahead_s: float = 0.5
    stop_speed_mps: float = 0.2  # at or below this the car counts as standing still
    max_gap_s: float = 0.25  # never interpolate between poses further apart than this

    def __post_init__(self) -> None:
        if self.horizon_steps < 1:
            raise ValueError("horizon_steps must be at least 1")
        for name in ("spacing_s", "target_speed_lookahead_s", "stop_speed_mps", "max_gap_s"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, eq=False)
class PoseLog:
    """One episode's world poses (ENU, radians) and signed forward speed, e.g. at 20 Hz."""

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    yaw: NDArray[np.float64]
    speed: NDArray[np.float64]

    def __post_init__(self) -> None:
        for f in fields(self):
            column = np.asarray(getattr(self, f.name), dtype=np.float64)
            object.__setattr__(self, f.name, column)
            if column.ndim != 1 or len(column) != len(self.t) or len(column) == 0:
                raise ValueError(f"pose log: column {f.name!r} has the wrong length or shape")
            if not np.isfinite(column).all():
                raise ValueError(f"pose log: column {f.name!r} must be finite")
        if (np.diff(self.t) <= 0).any():
            raise ValueError("pose log: t must be strictly increasing")

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path) -> PoseLog:  # noqa: ANN001 - a path or a binary file object
        with np.load(path, allow_pickle=False) as data:
            return cls(**{f.name: data[f.name] for f in fields(cls)})

    def covers(self, times: NDArray[np.float64], max_gap_s: float) -> NDArray[np.bool_]:
        """True where a query time sits on a pose, or between two poses that are close enough."""
        after = np.clip(np.searchsorted(self.t, times), 0, len(self.t) - 1)
        before = np.maximum(after - 1, 0)
        on_pose = np.minimum(abs(self.t[after] - times), abs(self.t[before] - times)) <= _TIME_EPS
        inside = (times >= self.t[0]) & (times <= self.t[-1])
        close = self.t[after] - self.t[before] <= max_gap_s + _TIME_EPS
        return on_pose | (inside & close)


def make_labels(log: PoseLog, t: float, config: LabelConfig | None = None) -> Labels:
    """Labels for the ego at time ``t``, in the ego frame at ``t``."""
    cfg = config or LabelConfig()
    if not log.covers(np.array([t]), cfg.max_gap_s)[0]:
        raise ValueError(f"t={t} is outside the pose log or inside a gap in it")

    x0, y0 = np.interp(t, log.t, log.x), np.interp(t, log.t, log.y)
    yaw0 = np.interp(t, log.t, np.unwrap(log.yaw))

    times = t + cfg.spacing_s * np.arange(1, cfg.horizon_steps + 1)
    known = log.covers(times, cfg.max_gap_s)
    world = np.stack([np.interp(times, log.t, log.x), np.interp(times, log.t, log.y)], axis=1)
    ego = world_to_ego(world, float(x0), float(y0), float(yaw0))
    waypoints = tuple(
        (float(p[0]), float(p[1])) if ok else None for p, ok in zip(ego, known, strict=True)
    )

    speed_time = np.array([t + cfg.target_speed_lookahead_s])
    target_speed = None
    if log.covers(speed_time, cfg.max_gap_s)[0]:
        # The controller cannot reverse, so a reversing expert means "do not drive forward".
        target_speed = max(0.0, float(np.interp(speed_time[0], log.t, log.speed)))

    ahead = (log.t > t + _TIME_EPS) & (log.t <= times[-1] + _TIME_EPS)
    stop: bool | None = bool((np.abs(log.speed[ahead]) <= cfg.stop_speed_mps).any())
    if not stop and not known.all():
        stop = None  # it may have stopped in the part we did not see
    return Labels(waypoints, target_speed, stop, cfg.spacing_s)
