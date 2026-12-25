"""Planar frame transforms and the CARLA handedness conversion.

Conventions (docs/data-format.md): ego frame x forward, y left; world frame right-handed ENU;
metres and radians, yaw counter-clockwise positive and wrapped to [-pi, pi).

CARLA is left-handed (y right, yaw clockwise in degrees). The ``carla_*`` functions are the only
place that conversion is written down. Call them where CARLA data enters or leaves the program
(``drivevla.simulation``), never further in.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray


def wrap_angle(angle: ArrayLike) -> NDArray[np.float64]:
    """Wrap radians into [-pi, pi)."""
    return (np.asarray(angle, dtype=np.float64) + math.pi) % (2 * math.pi) - math.pi


def _as_points(points: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(points, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != 2:
        raise ValueError(f"expected points with shape (..., 2), got shape {array.shape}")
    return array


def _rotate(vectors: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    c, s = math.cos(angle), math.sin(angle)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def world_to_ego(points: ArrayLike, x: float, y: float, yaw: float) -> NDArray[np.float64]:
    """Express world points (..., 2) in the frame of an ego at world pose (x, y, yaw)."""
    return _rotate(_as_points(points) - (x, y), -yaw)


def ego_to_world(points: ArrayLike, x: float, y: float, yaw: float) -> NDArray[np.float64]:
    """Inverse of :func:`world_to_ego`."""
    return _rotate(_as_points(points), yaw) + (x, y)


def world_vector_to_ego(vectors: ArrayLike, yaw: float) -> NDArray[np.float64]:
    """Rotate free vectors (velocity, acceleration) into the ego frame, without translation."""
    return _rotate(_as_points(vectors), -yaw)


# --- CARLA boundary ---------------------------------------------------------------------------


def carla_location_to_enu(x: float, y: float, z: float) -> tuple[float, float, float]:
    """CARLA location or free vector -> ENU."""
    return (x, -y, z)


def enu_location_to_carla(x: float, y: float, z: float) -> tuple[float, float, float]:
    return (x, -y, z)


def carla_yaw_to_enu(yaw_deg: float) -> float:
    """CARLA yaw in degrees (clockwise) -> wrapped radians (counter-clockwise)."""
    return float(wrap_angle(-math.radians(yaw_deg)))


def enu_yaw_to_carla(yaw: float) -> float:
    return -math.degrees(yaw)


def carla_yaw_rate_to_enu(yaw_rate_deg_s: float) -> float:
    return -math.radians(yaw_rate_deg_s)


def carla_steer_to_left_positive(steer: float) -> float:
    """CARLA steers right for positive values; we store left as positive, like yaw.

    The conversion is its own inverse, so use it in both directions.
    """
    return -steer
