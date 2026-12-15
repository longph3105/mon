"""Tests for ``mon.data.augment.camera`` (synthetic cameras with known answers)."""

import math

import pytest
import torch

from mon.core.size import Size
from mon.data.augment.camera import Camera


def test_level_camera_projects_ground_points():
    cam = Camera.from_pose(1000, 1000, 960, 540, height=1.5)
    uv, depth = cam.project(torch.tensor([[2.0, 10.0, 0.0], [0.0, 20.0, 1.5]]))
    torch.testing.assert_close(uv, torch.tensor([[1160.0, 690.0], [960.0, 540.0]], dtype=torch.float64))
    torch.testing.assert_close(depth, torch.tensor([10.0, 20.0], dtype=torch.float64))
    torch.testing.assert_close(cam.center, torch.tensor([0.0, 0.0, 1.5], dtype=torch.float64))


def test_pitch_down_moves_axis_to_image_center():
    theta, height, d = 8.0, 1.5, 12.0
    cam = Camera.from_pose(900, 900, 640, 360, height=height, pitch=theta)
    point = torch.tensor([[0.0, d, height - d * math.tan(math.radians(theta))]])
    uv, depth = cam.project(point)
    torch.testing.assert_close(uv, torch.tensor([[640.0, 360.0]], dtype=torch.float64))
    assert float(depth) > 0


def test_horizon_row_matches_pitch():
    cam = Camera.from_pose(800, 800, 640, 360, height=1.4, pitch=3)
    assert cam.horizon_row() == pytest.approx(360 - 800 * math.tan(math.radians(3)))
    with pytest.raises(ValueError, match="straight down"):
        Camera.from_pose(800, 800, 640, 360, height=1.4, pitch=90).horizon_row()


def test_yaw_and_roll_directions():
    left = Camera.from_pose(1000, 1000, 500, 500, height=1.5, yaw=10)
    assert float(left.project(torch.tensor([[0.0, 10.0, 1.5]]))[0][0, 0]) > 500  # turned left: ahead is right
    roll = Camera.from_pose(1000, 1000, 500, 500, height=1.5, roll=10)
    assert float(roll.project(torch.tensor([[100.0, 1000.0, 1.5]]))[0][0, 1]) > 500  # scene turns clockwise


@pytest.mark.parametrize("pose", [{"pitch": 0}, {"pitch": 6, "roll": 2, "yaw": -15}])
def test_image_to_ground_inverts_ground_to_image(pose):
    cam = Camera.from_pose(1000, 1000, 960, 540, height=1.6, **pose)
    xy  = torch.tensor([[-3.0, 8.0], [4.0, 25.0], [0.5, 60.0]], dtype=torch.float64)
    uv, depth = cam.ground_to_image(xy)
    assert bool((depth > 0).all())
    torch.testing.assert_close(cam.image_to_ground(uv), xy)


def test_image_to_ground_above_horizon_is_nan():
    cam = Camera.from_pose(1000, 1000, 960, 540, height=1.5)
    out = cam.image_to_ground(torch.tensor([[960.0, 100.0]]))
    assert bool(torch.isnan(out).all())


def test_from_matrices_matches_from_pose():
    a = Camera.from_pose(1000, 990, 960, 540, height=1.5, pitch=4, image_size=(1080, 1920))
    b = Camera.from_matrices(a.K.tolist(), a.R.tolist(), a.t.tolist(), image_size=(1080, 1920))
    pts = torch.tensor([[1.0, 15.0, 0.0]])
    torch.testing.assert_close(a.project(pts)[0], b.project(pts)[0])
    assert b.image_size == Size(1080, 1920)


def test_resized_scales_intrinsics():
    cam = Camera.from_pose(1000, 1000, 960, 540, height=1.5, image_size=(1080, 1920))
    half = cam.resized((540, 960))
    pts  = torch.tensor([[1.0, 10.0, 0.0]])
    torch.testing.assert_close(half.project(pts)[0], cam.project(pts)[0] / 2)
    assert half.image_size == Size(540, 960)
    with pytest.raises(ValueError, match="original"):
        Camera.from_pose(1, 1, 0, 0, height=1).resized((10, 10))


def test_validation():
    with pytest.raises(ValueError, match="height"):
        Camera.from_pose(1, 1, 0, 0, height=0)
    with pytest.raises(ValueError, match="singular"):
        Camera(torch.zeros(3, 3), torch.eye(3), torch.zeros(3))
    with pytest.raises(ValueError, match="rotation"):
        Camera(torch.eye(3), 2 * torch.eye(3), torch.zeros(3))
    with pytest.raises(ValueError, match="9 finite"):
        Camera(torch.eye(2), torch.eye(3), torch.zeros(3))
