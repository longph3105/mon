"""Where pasted objects go and how big they are: pixel ranges, original positions, or meters on the ground.

A *placement* is a callable ``placement(obj, canvas, generator) -> box | None`` that returns the
target box ``(x1, y1, x2, y2)`` in pixels (floats; ``x2``/``y2`` exclusive) or ``None`` when this
object can't be placed (``CopyPaste`` then retries with another object). Three ship here:

    ==================  ==========================================================================
    Placement           Use when
    ==================  ==========================================================================
    PixelPlacement      You know the sizes and positions in pixels (or as fractions of the image):
                        "people 80–120 px tall, feet between rows 600 and 1000".
    OriginalPlacement   The object should stay where it was in its source image (the paper's
                        in-batch copy-paste between same-size images; ``BatchCopyPaste``).
    BEVPlacement        A calibrated camera looks at a flat ground: give positions and heights in
                        meters and get perspective-correct sizes (far objects small and high up).
    ==================  ==========================================================================

The aspect ratio (width over height) always comes from the object itself, times an optional
``aspect_jitter`` factor.

Examples:
    >>> obj = PasteObject(torch.ones(3, 20, 10), torch.ones(20, 10))
    >>> place = PixelPlacement(height=40, x=50, y=90)          # fixed: 40 px tall, feet at (50, 90)
    >>> place(obj, Size(100, 100))
    (40.0, 50.0, 60.0, 90.0)
"""

__all__ = [
    "Anchor",
    "BEVPlacement",
    "OriginalPlacement",
    "PixelPlacement",
    "Placement",
]

from typing import Literal, Protocol, runtime_checkable

import torch

from mon.core.size import Size
from mon.data.augment._common import Box, RangeLike, as_range, uniform
from mon.data.augment.camera import Camera
from mon.data.augment.sources import PasteObject

type Anchor = Literal["bottom", "center", "top_left"]
"""Which point of the box the sampled ``(x, y)`` position is: bottom-center (feet on the ground), center,
or top-left corner."""


@runtime_checkable
class Placement(Protocol):
    """Anything that returns a target box for an object on a canvas, or ``None`` to skip it."""

    def __call__(self, obj: PasteObject, canvas: Size, generator: torch.Generator | None = None) -> Box | None: ...


def _box_at(anchor: Anchor, x: float, y: float, w: float, h: float) -> Box:
    if anchor == "bottom":
        return x - w / 2, y - h, x + w / 2, y
    if anchor == "center":
        return x - w / 2, y - h / 2, x + w / 2, y + h / 2
    return x, y, x + w, y + h


def _inside(box: Box, canvas: Size) -> bool:
    return box[0] >= 0 and box[1] >= 0 and box[2] <= canvas.width and box[3] <= canvas.height


class PixelPlacement:
    """Place objects by pixel (or relative) ranges: size, then position.

    The size comes from ``height`` (target height) or ``scale`` (factor on the object's own
    size), not both; with neither, objects keep their own size. The position ``(x, y)`` is the
    ``anchor`` point of the box, drawn uniformly from ``x`` and ``y`` (the whole canvas when
    ``None``).

    Args:
        height: Object height, a number or ``(low, high)``; pixels, or a fraction of the canvas
            height with ``relative=True``.
        scale: Factor on the object's own size, a number or ``(low, high)``.
        x, y: Anchor position ranges; pixels, or fractions of the width and height with
            ``relative=True``. ``None`` spans the canvas.
        anchor: ``"bottom"`` (bottom-center: things standing on the ground), ``"center"``, or
            ``"top_left"``.
        relative: Read ``height``, ``x``, ``y`` as fractions of the canvas, so one setting fits any
            image size.
        aspect_jitter: Factor on the width over height ratio (e.g. ``(0.9, 1.1)``).
        keep_inside: Shift boxes that stick out back inside the canvas, and return ``None`` for
            objects bigger than the canvas. With ``False``, boxes may stick out and ``CopyPaste``
            pastes the visible part (truncated objects, as at real image borders).

    Raises:
        ValueError: If both ``height`` and ``scale`` are given or a range is invalid.

    Examples:
        Pedestrians 80–120 px tall with their feet in the lower half of a 1080p frame::

            PixelPlacement(height=(80, 120), y=(540, 1080))

        The same at any resolution::

            PixelPlacement(height=(0.07, 0.11), y=(0.5, 1.0), relative=True)
    """

    def __init__(
        self,
        *,
        height       : RangeLike | None = None,
        scale        : RangeLike | None = None,
        x            : RangeLike | None = None,
        y            : RangeLike | None = None,
        anchor       : Anchor = "bottom",
        relative     : bool = False,
        aspect_jitter: RangeLike = 1.0,
        keep_inside  : bool = True,
    ) -> None:
        if height is not None and scale is not None:
            raise ValueError("give height or scale, not both")
        if anchor not in ("bottom", "center", "top_left"):
            raise ValueError(f"anchor must be 'bottom', 'center', or 'top_left', got {anchor!r}")
        self.height        = None if height is None else as_range(height, "height", low=0)
        self.scale         = None if scale is None else as_range(scale, "scale", low=0)
        self.x             = None if x is None else as_range(x, "x")
        self.y             = None if y is None else as_range(y, "y")
        self.anchor        = anchor
        self.relative      = relative
        self.aspect_jitter = as_range(aspect_jitter, "aspect_jitter", low=0)
        self.keep_inside   = keep_inside
        if self.height is not None and self.height[1] <= 0:
            raise ValueError("height must be > 0")
        if self.scale is not None and self.scale[1] <= 0:
            raise ValueError("scale must be > 0")

    def __call__(self, obj: PasteObject, canvas: Size, generator: torch.Generator | None = None) -> Box | None:
        H, W = canvas.height, canvas.width
        if self.height is not None:
            h = uniform(self.height, generator) * (H if self.relative else 1)
        else:
            h = obj.size.height * (1.0 if self.scale is None else uniform(self.scale, generator))
        w = h * obj.aspect * uniform(self.aspect_jitter, generator)
        if h <= 0 or w <= 0:
            return None
        xr = (0.0, float(W)) if self.x is None else (
            (self.x[0] * W, self.x[1] * W) if self.relative else self.x)
        yr = (0.0, float(H)) if self.y is None else (
            (self.y[0] * H, self.y[1] * H) if self.relative else self.y)
        box = _box_at(self.anchor, uniform(xr, generator), uniform(yr, generator), w, h)
        if not self.keep_inside:
            return box
        if w > W or h > H:
            return None
        dx = max(0.0, -box[0]) - max(0.0, box[2] - W)
        dy = max(0.0, -box[1]) - max(0.0, box[3] - H)
        return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy

    def __repr__(self) -> str:
        size = f"height={self.height}" if self.height is not None else f"scale={self.scale}"
        return (f"{type(self).__name__}({size}, x={self.x}, y={self.y}, anchor={self.anchor!r}, "
                f"relative={self.relative}, keep_inside={self.keep_inside})")


class OriginalPlacement:
    """Put each object where it was in its source image (scaled to this canvas), optionally jittered.

    Needs ``obj.origin``, which ``PasteObject.from_mask``, ``extract_objects``, and
    ``DatasetSource`` set. With same-size images (as after the paper's large-scale jitter and
    crop), objects land at their exact source pixels.

    Args:
        scale_jitter: Factor on the box size around its center, a number or ``(low, high)``.
        shift_jitter: Shift of the box center as a fraction of its own size, a number or
            ``(low, high)``, drawn separately for x and y (``0.1`` moves it by up to 10%).

    Raises:
        ValueError: At call time, if the object has no ``origin``.

    Examples:
        >>> obj = PasteObject(torch.ones(3, 2, 2), torch.ones(2, 2), origin=(0.5, 0.5, 1.0, 1.0))
        >>> OriginalPlacement()(obj, Size(100, 200))
        (100.0, 50.0, 200.0, 100.0)
    """

    def __init__(self, *, scale_jitter: RangeLike = 1.0, shift_jitter: RangeLike = 0.0) -> None:
        self.scale_jitter = as_range(scale_jitter, "scale_jitter", low=0)
        self.shift_jitter = as_range(shift_jitter, "shift_jitter")

    def __call__(self, obj: PasteObject, canvas: Size, generator: torch.Generator | None = None) -> Box | None:
        if obj.origin is None:
            raise ValueError("object has no origin (make it with PasteObject.from_mask or extract_objects)")
        x1, y1, x2, y2 = obj.origin
        W, H = canvas.width, canvas.height
        w, h = (x2 - x1) * W, (y2 - y1) * H
        s    = uniform(self.scale_jitter, generator)
        cx   = (x1 + x2) / 2 * W + uniform(self.shift_jitter, generator) * w
        cy   = (y1 + y2) / 2 * H + uniform(self.shift_jitter, generator) * h
        return cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2

    def __repr__(self) -> str:
        return f"{type(self).__name__}(scale_jitter={self.scale_jitter}, shift_jitter={self.shift_jitter})"


class BEVPlacement:
    """Place objects standing on the ground, in meters, through a calibrated camera.

    Draws a ground point ``(X, Y)`` (lateral offset and forward distance, meters), an elevation
    ``Z`` (``0`` for the ground; a curb is about ``0.15``), and the object's real ``height``.
    The foot point ``(X, Y, Z)`` and head point ``(X, Y, Z + height)`` are projected; the box's
    bottom-center is the foot pixel and its height is the vertical pixel distance between the
    two, so size and position follow the perspective. Width comes from the object's aspect ratio.

    The box is upright in the image, which is exact for ``roll = 0`` and a good approximation for
    small roll and pitch. Draws that land behind the camera, below ``min_pixel_height``, or
    (with ``keep_inside``) outside the image return ``None``, and ``CopyPaste`` tries again, so
    narrow the ranges to what the camera sees (``Camera.image_to_ground`` on the image corners
    tells you the visible ground) or most draws are wasted.

    Args:
        camera: The camera that took the images (``Camera.from_pose`` or ``from_matrices``).
        x: Lateral offset range, meters (negative is left).
        y: Forward distance range, meters (> 0).
        height: Real object height range, meters (e.g. ``(1.5, 1.9)`` for adults).
        z: Elevation of the foot point, meters.
        aspect_jitter: Factor on the width over height ratio.
        min_pixel_height: Reject objects smaller than this many pixels tall.
        keep_inside: Reject boxes that leave the image (never shifted, as that would break the
            geometry). With ``False``, ``CopyPaste`` pastes the visible part.

    Raises:
        ValueError: If a range is invalid; at call time, if ``camera.image_size`` is set and
            differs from the canvas (use ``camera.resized``).

    Examples:
        >>> cam   = Camera.from_pose(1000, 1000, 960, 540, height=1.5, image_size=(1080, 1920))
        >>> place = BEVPlacement(cam, x=0, y=10, height=1.8)
        >>> obj   = PasteObject(torch.ones(3, 40, 20), torch.ones(40, 20))
        >>> [round(v, 1) for v in place(obj, Size(1080, 1920))]   # 180 px tall at 10 m, feet at row 690
        [915.0, 510.0, 1005.0, 690.0]
    """

    def __init__(
        self,
        camera          : Camera,
        *,
        x               : RangeLike,
        y               : RangeLike,
        height          : RangeLike,
        z               : RangeLike = 0.0,
        aspect_jitter   : RangeLike = 1.0,
        min_pixel_height: float = 2.0,
        keep_inside     : bool = True,
    ) -> None:
        self.camera           = camera
        self.x                = as_range(x, "x")
        self.y                = as_range(y, "y")
        self.height           = as_range(height, "height", low=0)
        self.z                = as_range(z, "z")
        self.aspect_jitter    = as_range(aspect_jitter, "aspect_jitter", low=0)
        self.min_pixel_height = min_pixel_height
        self.keep_inside      = keep_inside
        if self.height[1] <= 0:
            raise ValueError("height must be > 0")

    def __call__(self, obj: PasteObject, canvas: Size, generator: torch.Generator | None = None) -> Box | None:
        size = self.camera.image_size
        if size is not None and size != canvas:
            raise ValueError(f"camera is for {size} but the image is {canvas}; use camera.resized(...)")
        X, Y, Z = uniform(self.x, generator), uniform(self.y, generator), uniform(self.z, generator)
        h       = uniform(self.height, generator)
        jitter  = uniform(self.aspect_jitter, generator)
        uv, depth = self.camera.project(torch.tensor([[X, Y, Z], [X, Y, Z + h]], dtype=torch.float64))
        if not bool((depth > 1e-6).all()):
            return None
        (u, v_foot), (_, v_head) = uv.tolist()
        ph = v_foot - v_head
        if ph < self.min_pixel_height:
            return None
        pw  = ph * obj.aspect * jitter
        box = (u - pw / 2, v_foot - ph, u + pw / 2, v_foot)
        if self.keep_inside and not _inside(box, canvas):
            return None
        return box

    def __repr__(self) -> str:
        return (f"{type(self).__name__}({self.camera!r}, x={self.x}, y={self.y}, height={self.height}, "
                f"z={self.z}, keep_inside={self.keep_inside})")
