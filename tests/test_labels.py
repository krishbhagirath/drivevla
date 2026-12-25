import math
from pathlib import Path

import numpy as np
import pytest

from drivevla.data.geometry import carla_location_to_enu, carla_yaw_to_enu
from drivevla.data.labels import LabelConfig, PoseLog, make_labels


def _log(x, y, yaw, speed, dt: float = 0.05) -> PoseLog:
    n = len(x)
    return PoseLog(
        t=np.arange(n) * dt,
        x=np.asarray(x),
        y=np.asarray(y),
        z=np.zeros(n),
        yaw=np.asarray(yaw),
        speed=np.broadcast_to(np.asarray(speed, dtype=float), (n,)),
    )


def _straight(speed: float = 8.0, heading: float = 0.0, n: int = 101) -> PoseLog:
    s = np.arange(n) * 0.05 * speed
    return _log(s * math.cos(heading), s * math.sin(heading), np.full(n, heading), speed)


def _circle(radius: float, speed: float, start_yaw: float = 0.0, n: int = 101) -> PoseLog:
    """Positive radius turns left, negative turns right."""
    yaw = start_yaw + np.arange(n) * 0.05 * speed / radius
    x = radius * (np.sin(yaw) - math.sin(start_yaw))
    y = -radius * (np.cos(yaw) - math.cos(start_yaw))
    return _log(x, y, (yaw + math.pi) % (2 * math.pi) - math.pi, speed)


@pytest.mark.parametrize("heading", [0.0, 0.7, math.pi, -2.0])
def test_straight_waypoints_lie_on_ego_x_axis_for_any_heading(heading: float) -> None:
    labels = make_labels(_straight(heading=heading), t=1.0)
    np.testing.assert_allclose(labels.waypoints, [[4, 0], [8, 0], [12, 0], [16, 0]], atol=1e-6)
    assert labels.target_speed == pytest.approx(8.0)
    assert labels.stop is False


@pytest.mark.parametrize("radius", [20.0, -20.0])
@pytest.mark.parametrize("start_yaw", [0.0, 3.0])  # 3.0 crosses the +-pi seam
def test_circle_waypoints_match_the_analytic_arc(radius: float, start_yaw: float) -> None:
    labels = make_labels(_circle(radius, 8.0, start_yaw), t=0.5)
    phi = 8.0 * np.array([0.5, 1.0, 1.5, 2.0]) / radius
    expected = np.stack([radius * np.sin(phi), radius * (1 - np.cos(phi))], axis=1)
    np.testing.assert_allclose(labels.waypoints, expected, atol=1e-6)


def test_reversed_yaw_gives_negative_x() -> None:
    # The car faces +x but moves toward -x (reversing).
    log = _log(-np.arange(101) * 0.05 * 2, np.zeros(101), np.zeros(101), -2.0)
    labels = make_labels(log, t=0.0)
    np.testing.assert_allclose(labels.waypoints, [[-1, 0], [-2, 0], [-3, 0], [-4, 0]], atol=1e-6)


def test_carla_left_turn_gives_positive_y() -> None:
    # In CARLA (y right, yaw clockwise) a left turn from +x has decreasing yaw and y.
    yaw_deg = -np.arange(101) * 0.05 * 20.0
    phi = np.radians(-yaw_deg)
    points = [carla_location_to_enu(20 * math.sin(p), -20 * (1 - math.cos(p)), 0) for p in phi]
    x, y, _ = np.array(points).T
    log = _log(x, y, [carla_yaw_to_enu(d) for d in yaw_deg], 20 * math.radians(20))
    waypoints = np.array(make_labels(log, t=0.0).waypoints)
    assert (waypoints[:, 1] > 0).all()
    assert (waypoints[:, 0] > 0).all()


def test_interpolates_between_poses() -> None:
    labels = make_labels(_straight(speed=10.0), t=0.02, config=LabelConfig(1, 0.33))
    np.testing.assert_allclose(labels.waypoints, [[3.3, 0]], atol=1e-6)


def test_horizon_past_episode_end_is_masked_not_padded() -> None:
    labels = make_labels(_straight(), t=4.0)  # log ends at 5.0 s
    assert labels.mask == (True, True, False, False)
    assert labels.waypoints[2] is None and labels.waypoints[3] is None
    waypoints, mask = labels.to_arrays()
    assert waypoints.shape == (4, 2) and waypoints.dtype == np.float32
    assert mask.tolist() == [True, True, False, False]


def test_last_pose_has_no_labels_at_all() -> None:
    labels = make_labels(_straight(), t=5.0)
    assert labels.mask == (False,) * 4
    assert labels.target_speed is None
    assert labels.stop is None


def test_time_outside_the_log_is_an_error() -> None:
    with pytest.raises(ValueError, match="outside"):
        make_labels(_straight(), t=5.2)


def test_waypoints_are_not_interpolated_across_a_gap_in_the_log() -> None:
    log = _straight()
    keep = (log.t < 1.55) | (log.t > 2.45)
    gappy = PoseLog(*(getattr(log, f)[keep] for f in ("t", "x", "y", "z", "yaw", "speed")))
    assert make_labels(gappy, t=1.0).mask == (True, False, True, True)


def test_target_speed_looks_ahead() -> None:
    t = np.arange(101) * 0.05
    log = _log(t**2, np.zeros(101), np.zeros(101), 2 * t)
    config = LabelConfig(target_speed_lookahead_s=1.0)
    assert make_labels(log, t=1.0, config=config).target_speed == pytest.approx(4.0)


def test_stop_is_detected_within_horizon_only() -> None:
    t = np.arange(201) * 0.05
    speed = np.clip(8.0 - 2.0 * t, 0, None)  # standstill at t = 4 s
    x = np.where(t < 4, 8 * t - t**2, 16.0)
    log = _log(x, np.zeros(201), np.zeros(201), speed)
    assert make_labels(log, t=1.0).stop is False
    assert make_labels(log, t=3.0).stop is True
    assert make_labels(log, t=6.0).stop is True
    assert make_labels(log, t=6.0).target_speed == 0.0


def test_labels_do_not_depend_on_past_poses() -> None:
    log = _straight()
    keep = log.t >= 1.0 - 1e-9
    cut = PoseLog(*(getattr(log, f)[keep] for f in ("t", "x", "y", "z", "yaw", "speed")))
    assert make_labels(cut, t=1.0) == make_labels(log, t=1.0)


def test_pose_log_npz_round_trip(tmp_path: Path) -> None:
    log = _circle(20.0, 8.0)
    log.save(tmp_path / "poses.npz")
    loaded = PoseLog.load(tmp_path / "poses.npz")
    for field in ("t", "x", "y", "z", "yaw", "speed"):
        np.testing.assert_array_equal(getattr(loaded, field), getattr(log, field))


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("t", [0.0, 0.1, 0.1], "increasing"),
        ("x", [0.0, math.nan, 1.0], "finite"),
        ("speed", [0.0, 1.0], "length"),
    ],
)
def test_bad_pose_logs_are_rejected(field: str, value: list[float], match: str) -> None:
    columns = {f: np.zeros(3) for f in ("x", "y", "z", "yaw", "speed")}
    columns["t"] = np.array([0.0, 0.1, 0.2])
    columns[field] = np.array(value)
    with pytest.raises(ValueError, match=match):
        PoseLog(**columns)


@pytest.mark.parametrize("kwargs", [{"horizon_steps": 0}, {"spacing_s": 0.0}, {"max_gap_s": -1}])
def test_bad_label_config_is_rejected(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LabelConfig(**kwargs)


def test_heading_is_interpolated_across_the_pi_seam() -> None:
    log = _circle(20.0, 8.0, start_yaw=3.0)
    seam = int(np.flatnonzero(np.diff(log.yaw) < -math.pi)[0])
    labels = make_labels(log, t=float(log.t[seam] + 0.025))
    phi = 8.0 * 0.5 / 20.0
    expected = (20 * math.sin(phi), 20 * (1 - math.cos(phi)))
    assert labels.waypoints[0] == pytest.approx(expected, abs=5e-3)  # linear-interp chord error
