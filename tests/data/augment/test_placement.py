"""Tests for ``mon.data.augment.placement``."""

import pytest
import torch

from mon.core.size import Size
from mon.data.augment.camera import Camera
from mon.data.augment.placement import BEVPlacement, OriginalPlacement, PixelPlacement
from mon.data.augment.sources import PasteObject

OBJ = PasteObject(torch.ones(3, 20, 10), torch.ones(20, 10))


def test_pixel_default_keeps_size_and_stays_inside():
    place = PixelPlacement()
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        x1, y1, x2, y2 = place(OBJ, Size(30, 40), g)
        assert (x2 - x1, y2 - y1) == pytest.approx((10, 20))
        assert x1 >= 0 and y1 >= 0 and x2 <= 40 and y2 <= 30


@pytest.mark.parametrize(("anchor", "expected"), [
    ("bottom", (45.0, 50.0, 55.0, 70.0)),
    ("center", (45.0, 60.0, 55.0, 80.0)),
    ("top_left", (50.0, 70.0, 60.0, 90.0)),
])
def test_pixel_anchor(anchor, expected):
    assert PixelPlacement(height=20, x=50, y=70, anchor=anchor)(OBJ, Size(100, 100)) == expected


def test_pixel_relative_and_scale():
    box = PixelPlacement(height=0.5, x=0.5, y=1.0, relative=True)(OBJ, Size(200, 100))
    assert box == (25.0, 100.0, 75.0, 200.0)
    x1, y1, x2, y2 = PixelPlacement(scale=2.0)(OBJ, Size(100, 100))
    assert (x2 - x1, y2 - y1) == (20.0, 40.0)


def test_pixel_keep_inside_shifts_and_rejects():
    assert PixelPlacement(height=20, x=0, y=5)(OBJ, Size(100, 100)) == (0.0, 0.0, 10.0, 20.0)
    assert PixelPlacement(height=200)(OBJ, Size(100, 100)) is None
    assert PixelPlacement(height=20, x=0, y=5, keep_inside=False)(OBJ, Size(100, 100)) == (-5.0, -15.0, 5.0, 5.0)


def test_pixel_aspect_jitter():
    x1, _, x2, _ = PixelPlacement(height=20, aspect_jitter=2.0)(OBJ, Size(100, 100))
    assert x2 - x1 == pytest.approx(20)


def test_pixel_errors():
    with pytest.raises(ValueError, match="not both"):
        PixelPlacement(height=1, scale=1)
    with pytest.raises(ValueError, match="anchor"):
        PixelPlacement(anchor="top")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="low <= high"):
        PixelPlacement(height=(5, 1))


def test_original_placement():
    obj = PasteObject(torch.ones(3, 2, 2), torch.ones(2, 2), origin=(0.25, 0.5, 0.75, 1.0))
    assert OriginalPlacement()(obj, Size(40, 80)) == (20.0, 20.0, 60.0, 40.0)
    assert OriginalPlacement(scale_jitter=0.5)(obj, Size(40, 80)) == (30.0, 25.0, 50.0, 35.0)
    with pytest.raises(ValueError, match="origin"):
        OriginalPlacement()(OBJ, Size(10, 10))


def test_bev_perspective_scaling():
    cam   = Camera.from_pose(1000, 1000, 960, 540, height=1.5, image_size=(1080, 1920))
    near  = BEVPlacement(cam, x=0, y=10, height=1.8)(OBJ, Size(1080, 1920))
    far   = BEVPlacement(cam, x=0, y=20, height=1.8)(OBJ, Size(1080, 1920))
    assert near is not None and far is not None
    assert near[3] - near[1] == pytest.approx(180) and far[3] - far[1] == pytest.approx(90)
    assert near[3] == pytest.approx(690) and far[3] == pytest.approx(615)  # farther feet sit higher


def test_bev_rejections():
    cam = Camera.from_pose(1000, 1000, 960, 540, height=1.5, image_size=(1080, 1920))
    size = Size(1080, 1920)
    assert BEVPlacement(cam, x=0, y=-5, height=1.8)(OBJ, size) is None              # behind the camera
    assert BEVPlacement(cam, x=0, y=5000, height=1.8)(OBJ, size) is None            # under min_pixel_height
    assert BEVPlacement(cam, x=50, y=10, height=1.8)(OBJ, size) is None             # off the image
    assert BEVPlacement(cam, x=50, y=10, height=1.8, keep_inside=False)(OBJ, size) is not None
    with pytest.raises(ValueError, match="resized"):
        BEVPlacement(cam, x=0, y=10, height=1.8)(OBJ, Size(540, 960))
