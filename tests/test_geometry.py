import math

import numpy as np
import pytest

from drivevla.data import geometry as g


@pytest.mark.parametrize("seed", range(5))
def test_world_ego_round_trip_is_identity(seed: int) -> None:
    rng = np.random.default_rng(seed)
    points = rng.uniform(-500, 500, size=(50, 2))
    x, y, yaw = rng.uniform(-500, 500), rng.uniform(-500, 500), rng.uniform(-math.pi, math.pi)
    back = g.ego_to_world(g.world_to_ego(points, x, y, yaw), x, y, yaw)
    np.testing.assert_allclose(back, points, atol=1e-9)


def test_world_to_ego_axes_are_forward_and_left() -> None:
    # Ego at (10, 5) facing north (+y): north is forward, west is left.
    ego = g.world_to_ego([[10, 8], [7, 5]], 10, 5, math.pi / 2)
    np.testing.assert_allclose(ego, [[3, 0], [0, 3]], atol=1e-12)


def test_points_must_be_two_dimensional_vectors() -> None:
    with pytest.raises(ValueError, match="shape"):
        g.world_to_ego(np.zeros((4, 3)), 0, 0, 0)


def test_wrap_angle_maps_into_minus_pi_pi() -> None:
    np.testing.assert_allclose(
        g.wrap_angle(np.array([0.0, 1.5 * math.pi, -1.5 * math.pi, 7.0])),
        [0.0, -0.5 * math.pi, 0.5 * math.pi, 7.0 - 2 * math.pi],
    )


def test_carla_pose_conversion_flips_y_and_yaw() -> None:
    assert g.carla_location_to_enu(1.0, 2.0, 3.0) == (1.0, -2.0, 3.0)
    # CARLA yaw +90 deg points to CARLA +y (its right), which is ENU -y.
    assert g.carla_yaw_to_enu(90.0) == pytest.approx(-math.pi / 2)
    assert g.carla_yaw_to_enu(350.0) == pytest.approx(math.radians(10))
    assert g.carla_yaw_rate_to_enu(-180.0) == pytest.approx(math.pi)
    assert g.carla_steer_to_left_positive(-0.25) == 0.25


def test_carla_conversion_round_trips() -> None:
    assert g.enu_location_to_carla(*g.carla_location_to_enu(4.0, -7.0, 0.5)) == (4.0, -7.0, 0.5)
    assert g.enu_yaw_to_carla(g.carla_yaw_to_enu(33.0)) == pytest.approx(33.0)


def test_world_vector_to_ego_rotates_without_translating() -> None:
    np.testing.assert_allclose(
        g.world_vector_to_ego([0.0, 2.0], math.pi / 2), [2.0, 0.0], atol=1e-12
    )
