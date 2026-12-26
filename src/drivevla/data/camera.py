"""Pinhole camera model, used to draw ego-frame waypoints on images. Never a model input."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Camera:
    """Intrinsics in pixels and mounting pose in the ego frame (metres, radians).

    Angles are right-handed about the ego axes: yaw is positive to the left and pitch is positive
    nose DOWN. CARLA's pitch is positive up, so negate it when recording.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"camera.{f.name} must be a number, got {value!r}")
            if not math.isfinite(value):
                raise ValueError(f"camera.{f.name} must be finite, got {value}")
        for name in ("width", "height", "fx", "fy"):
            if getattr(self, name) <= 0:
                raise ValueError(f"camera.{name} must be positive")

    @classmethod
    def from_fov(cls, width: int, height: int, fov_deg: float, **pose: float) -> Camera:
        """CARLA-style camera: horizontal field of view, square pixels, centred."""
        focal = width / (2 * math.tan(math.radians(fov_deg) / 2))
        return cls(width, height, focal, focal, width / 2, height / 2, **pose)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> Camera:
        try:
            return cls(**record)
        except TypeError as err:
            raise ValueError(f"bad camera record: {err}") from None

    def resized(self, width: int, height: int) -> Camera:
        """The same camera after its images were scaled to ``width`` x ``height``."""
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
        )

    def _rotation(self) -> NDArray[np.float64]:
        (cy, sy), (cp, sp), (cr, sr) = (
            (math.cos(a), math.sin(a)) for a in (self.yaw, self.pitch, self.roll)
        )
        about_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        about_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        about_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        return about_z @ about_y @ about_x

    def project(
        self, points: ArrayLike, ground_z: float = 0.0
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Project ego-frame ground points (N, 2) to pixels (N, 2) plus a visibility mask."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        ego = np.column_stack([points, np.full(len(points), ground_z)])
        forward, left, up = ((ego - (self.x, self.y, self.z)) @ self._rotation()).T
        in_front = forward > 0.1
        depth = np.where(in_front, forward, 1.0)
        u = self.cx - self.fx * left / depth
        v = self.cy - self.fy * up / depth
        inside = (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return np.stack([u, v], axis=1), in_front & inside
