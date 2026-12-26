import math

import numpy as np
import pytest

from drivevla.data.camera import Camera


def _camera(**kwargs) -> Camera:
    return Camera.from_fov(width=400, height=225, fov_deg=90, x=1.5, z=2.0, **kwargs)


def test_points_straight_ahead_project_to_the_centre_column() -> None:
    pixels, visible = _camera().project([[6, 0], [10, 0], [50, 0]])
    np.testing.assert_allclose(pixels[:, 0], 200)
    assert visible.all()
    assert (np.diff(pixels[:, 1]) < 0).all()  # further away is higher in the image
    assert (pixels[:, 1] > 112.5).all()  # ground is below the horizon


def test_left_is_left_and_known_pixel() -> None:
    pixels, _ = _camera().project([[11.5, 5.0]])
    # f = 200 px, depth 10 m: 5 m left -> 100 px left, 2 m below the camera -> 40 px down.
    np.testing.assert_allclose(pixels, [[100.0, 152.5]])


def test_points_behind_or_outside_are_not_visible() -> None:
    _, visible = _camera().project([[-5, 0], [1.0, 0], [5, 100]])
    assert not visible.any()


def test_pitching_down_moves_points_up() -> None:
    flat, _ = _camera().project([[20, 0]])
    down, _ = _camera(pitch=math.radians(10)).project([[20, 0]])
    assert down[0, 1] < flat[0, 1]
    assert down[0, 0] == pytest.approx(200)


def test_dict_round_trip_and_resize() -> None:
    camera = _camera(pitch=0.1)
    assert Camera.from_dict(camera.to_dict()) == camera
    half = camera.resized(200, 225)
    a, _ = camera.project([[20, 3]])
    b, _ = half.project([[20, 3]])
    np.testing.assert_allclose(b, a * [0.5, 1.0])


@pytest.mark.parametrize("bad", [{"width": 0}, {"fx": -1.0}, {"x": math.nan}, {"extra": 1}])
def test_bad_calibration_is_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        Camera.from_dict({**_camera().to_dict(), **bad})
