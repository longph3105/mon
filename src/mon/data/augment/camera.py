"""Pinhole camera over a flat ground plane, for placing objects in meters (bird's-eye view).

Two frames are used:

- **World** (meters): ``X`` to the right, ``Y`` forward, ``Z`` up; the ground is the plane
  ``Z = 0``. ``Camera.from_pose`` puts the camera at ``(0, 0, height)``, so ``Y`` is the forward
  distance from the camera and ``X`` the lateral offset (the BEV plane).
- **Camera** (OpenCV): ``x`` right, ``y`` down, ``z`` along the optical axis.

A world point ``P`` maps to pixels by ``K @ (R @ P + t)`` followed by division by depth.

Build a camera from what you know:

- **Intrinsics and mounting:** ``Camera.from_pose(fx, fy, cx, cy, height=1.5, pitch=5)``,
  with the angles in degrees and ``pitch`` positive when the camera looks down.
- **Calibration matrices:** ``Camera.from_matrices(K, R, t)``, with ``R`` and ``t`` mapping
  world to camera. KITTI's ``P2`` and Cityscapes' ``camera/*.json`` give ``K``, and the
  extrinsics follow from the camera's height and pitch. Express them in the world frame
  above (ground ``Z = 0``).
- **Intrinsics only:** guess the camera height (a car's dash camera sits at about 1.2–1.6 m),
  measure the pitch from the horizon row (``pitch = atan((cy - v_horizon) / fy)``, see
  ``horizon_row``), and use ``from_pose``.

The intrinsics belong to one image size. After resizing the images, use ``resized``.

Examples:
    A level camera 1.5 m up sees a point on the ground 10 m ahead below the image center:

    >>> cam = Camera.from_pose(fx=1000, fy=1000, cx=960, cy=540, height=1.5)
    >>> uv, depth = cam.project(torch.tensor([[0.0, 10.0, 0.0]]))
    >>> uv.tolist(), depth.tolist()
    ([[960.0, 690.0]], [10.0])
    >>> cam.image_to_ground(uv).round(decimals=6).tolist()
    [[0.0, 10.0]]

References:
    - Hartley and Zisserman, "Multiple View Geometry in Computer Vision", 2nd ed., ch. 6 (camera
      models) and 8.6 (vanishing lines and the horizon).
    - OpenCV camera model: https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
"""

__all__ = [
    "Camera",
]

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Self

import torch

from mon.core.size import Size

# Level camera looking along world +Y: camera x = X, camera y = -Z, camera z = Y.
_LEVEL = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)


def _rot_x(deg: float) -> torch.Tensor:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float64)


def _rot_z(deg: float) -> torch.Tensor:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)


def _matrix(value: Any, shape: tuple[int, ...], name: str) -> torch.Tensor:
    m = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
    expected = math.prod(shape)
    if m.numel() != expected or not torch.isfinite(m).all():
        raise ValueError(f"{name} must hold {expected} finite numbers (shape {shape}), got {value!r}")
    return m.reshape(shape).clone()


@dataclass(frozen=True, eq=False)
class Camera:
    """A pinhole camera: intrinsics ``K`` and world-to-camera extrinsics ``R``, ``t`` (float64).

    Attributes:
        K: ``[3, 3]`` intrinsics ``[[fx, s, cx], [0, fy, cy], [0, 0, 1]]``.
        R: ``[3, 3]`` rotation, world to camera.
        t: ``[3]`` translation, world to camera (``-R @ center``).
        image_size: Size the intrinsics belong to, or ``None``. When set, ``BEVPlacement``
            checks that it matches the image being augmented.

    Raises:
        ValueError: If a matrix has the wrong shape, ``K`` is singular, or ``R`` is not a rotation.
    """

    K         : torch.Tensor
    R         : torch.Tensor
    t         : torch.Tensor
    image_size: Size | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "K", _matrix(self.K, (3, 3), "K"))
        object.__setattr__(self, "R", _matrix(self.R, (3, 3), "R"))
        object.__setattr__(self, "t", _matrix(self.t, (3,), "t"))
        if abs(float(torch.linalg.det(self.K))) < 1e-12:
            raise ValueError("K is singular")
        if not torch.allclose(self.R @ self.R.T, torch.eye(3, dtype=torch.float64), atol=1e-6) or float(
                torch.linalg.det(self.R)) < 0:
            raise ValueError("R must be a rotation matrix (orthonormal, det +1)")

    # --- Constructors ---

    @classmethod
    def from_matrices(
        cls,
        K         : Any,
        R         : Any,
        t         : Any,
        image_size: Size | int | Sequence[int] | None = None,
    ) -> Self:
        """A camera from calibration matrices (anything ``torch.as_tensor`` accepts).

        Args:
            K: ``3×3`` intrinsics.
            R: ``3×3`` world-to-camera rotation (world frame as in the module docstring).
            t: World-to-camera translation (3 numbers).
            image_size: ``(H, W)`` the intrinsics belong to.
        """
        return cls(K, R, t, None if image_size is None else Size.from_any(image_size))

    @classmethod
    def from_pose(
        cls,
        fx        : float,
        fy        : float,
        cx        : float,
        cy        : float,
        *,
        height    : float,
        pitch     : float = 0.0,
        roll      : float = 0.0,
        yaw       : float = 0.0,
        image_size: Size | int | Sequence[int] | None = None,
    ) -> Self:
        """A camera ``height`` meters above the ground at the world origin.

        Args:
            fx, fy: Focal lengths in pixels.
            cx, cy: Principal point in pixels (usually near the image center).
            height: Height of the optical center above the ground, meters (> 0).
            pitch: Downward tilt in degrees (positive looks down).
            roll: Rotation about the optical axis in degrees (positive makes the scene appear
                rotated clockwise in the image).
            yaw: Heading in degrees (positive turns toward ``-X``, i.e. left).
            image_size: ``(H, W)`` the intrinsics belong to.

        Examples:
            >>> cam = Camera.from_pose(800, 800, 640, 360, height=1.4, pitch=3, image_size=(720, 1280))
            >>> round(cam.horizon_row(), 1)
            318.1
        """
        if not height > 0:
            raise ValueError(f"height must be > 0, got {height}")
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float64)
        R = _rot_z(roll) @ _rot_x(pitch) @ _LEVEL @ _rot_z(yaw).T
        t = -R @ torch.tensor([0.0, 0.0, height], dtype=torch.float64)
        return cls(K, R, t, None if image_size is None else Size.from_any(image_size))

    # --- Properties ---

    @property
    def center(self) -> torch.Tensor:
        """Optical center in world coordinates, ``[3]``."""
        return -self.R.T @ self.t

    def horizon_row(self) -> float:
        """Image row of the horizon (the vanishing line of the ground) at the principal column ``cx``.

        Above this row there is no ground, so ``BEVPlacement`` can't place anything there.

        Raises:
            ValueError: If the camera looks straight down (no horizon in the image plane).
        """
        # Vanishing point of a horizontal direction d: K @ R @ d. Take the forward direction in the
        # world that the optical axis points to, projected onto the ground.
        axis = self.R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        fwd  = torch.tensor([float(axis[0]), float(axis[1]), 0.0], dtype=torch.float64)
        if float(fwd.norm()) < 1e-9:
            raise ValueError("camera looks straight down: no horizon")
        v = self.K @ (self.R @ fwd)
        # Horizon line through the vanishing points of two horizontal directions; evaluate at cx.
        side = torch.tensor([-float(fwd[1]), float(fwd[0]), 0.0], dtype=torch.float64)
        w    = self.K @ (self.R @ (fwd + side))
        line = torch.linalg.cross(v, w)
        cx   = float(self.K[0, 2])
        if abs(float(line[1])) < 1e-12:
            raise ValueError("horizon is vertical in the image")
        return float(-(line[0] * cx + line[2]) / line[1])

    # --- Mapping ---

    def project(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``[N, 3]`` world points to pixels.

        Returns:
            ``uv`` (``[N, 2]`` pixel coordinates) and ``depth`` (``[N]``, distance along the
            optical axis). Points with ``depth <= 0`` are behind the camera and their ``uv`` is
            meaningless: check ``depth``.
        """
        p   = torch.as_tensor(points, dtype=torch.float64).reshape(-1, 3)
        cam = p @ self.R.T + self.t
        pix = cam @ self.K.T
        z   = pix[:, 2]
        return pix[:, :2] / z.clamp_min(1e-12)[:, None], cam[:, 2]

    def ground_to_image(self, xy: torch.Tensor, z: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """Project ``[N, 2]`` ground points ``(X, Y)`` at elevation ``z`` to pixels; see ``project``."""
        xy = torch.as_tensor(xy, dtype=torch.float64).reshape(-1, 2)
        return self.project(torch.cat([xy, torch.full((xy.shape[0], 1), float(z), dtype=torch.float64)], dim=1))

    def image_to_ground(self, uv: torch.Tensor, z: float = 0.0) -> torch.Tensor:
        """Back-project ``[N, 2]`` pixels onto the plane ``Z = z``; returns ``[N, 2]`` ``(X, Y)``.

        Pixels whose ray misses the plane in front of the camera (above the horizon) give NaN.
        """
        uv     = torch.as_tensor(uv, dtype=torch.float64).reshape(-1, 2)
        rays   = torch.cat([uv, torch.ones(uv.shape[0], 1, dtype=torch.float64)], dim=1) @ torch.linalg.inv(self.K).T
        dirs   = rays @ self.R  # (R.T @ ray) for each row
        center = self.center
        s      = (z - center[2]) / dirs[:, 2]
        hit    = center[None, :2] + s[:, None] * dirs[:, :2]
        hit[~(s > 0)] = float("nan")
        out: torch.Tensor = hit
        return out

    def resized(self, size: Size | int | Sequence[int], original: Size | int | Sequence[int] | None = None) -> Self:
        """The same camera for images resized from ``original`` (default ``image_size``) to ``size``.

        Scales ``fx``, ``cx`` by the width ratio and ``fy``, ``cy`` by the height ratio (pixel-edge
        convention, as ``v2.Resize`` uses). Crops and pads also move ``cx``/``cy``; build a new camera
        for those.

        Raises:
            ValueError: If neither ``original`` nor ``image_size`` is known.
        """
        src = original if original is not None else self.image_size
        if src is None:
            raise ValueError("pass original= (the camera has no image_size)")
        src_s, dst = Size.from_any(src), Size.from_any(size)
        scale = torch.diag(torch.tensor([dst.width / src_s.width, dst.height / src_s.height, 1.0],
                                        dtype=torch.float64))
        return type(self)(scale @ self.K, self.R, self.t, dst)

    def __repr__(self) -> str:
        fx, fy, cx, cy = (float(v) for v in (self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]))
        c = [round(float(v), 3) for v in self.center]
        return f"Camera(fx={fx:g}, fy={fy:g}, cx={cx:g}, cy={cy:g}, center={c}, image_size={self.image_size})"
