"""Private helpers shared by ``mon.data.augment``: value ranges, random draws, dtype scaling, boxes."""

__all__: list[str] = []

import math
from collections.abc import Sequence

import torch

type Box = tuple[float, float, float, float]
"""A box as ``(x1, y1, x2, y2)`` in pixels; ``x2``/``y2`` are exclusive edges, so a box over pixel columns
``0..w-1`` is ``(0, ., w, .)`` (the ``tv_tensors.BoundingBoxes`` XYXY convention)."""

type RangeLike = float | Sequence[float]
"""A fixed number or a ``(low, high)`` pair to draw uniformly from."""


# --- Ranges and random draws ---

def as_range(
    value: RangeLike,
    name : str,
    *,
    low  : float | None = None,
    high : float | None = None,
) -> tuple[float, float]:
    """Validate ``value`` (a number or a ``(low, high)`` pair) and return it as a pair."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number or a (low, high) pair, got {value!r}")
    if isinstance(value, int | float):
        lo = hi = float(value)
    else:
        try:
            pair = tuple(float(v) for v in value)
        except TypeError:
            raise TypeError(f"{name} must be a number or a (low, high) pair, got {value!r}") from None
        if len(pair) != 2:
            raise ValueError(f"{name} must be a number or a (low, high) pair, got {value!r}")
        lo, hi = pair
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        raise ValueError(f"{name} must be finite with low <= high, got {value!r}")
    if low is not None and lo < low:
        raise ValueError(f"{name} must be >= {low}, got {value!r}")
    if high is not None and hi > high:
        raise ValueError(f"{name} must be <= {high}, got {value!r}")
    return lo, hi


def uniform(bounds: tuple[float, float], generator: torch.Generator | None) -> float:
    """A uniform draw from ``[low, high]``; a fixed range returns its value without drawing."""
    lo, hi = bounds
    if lo == hi:
        return lo
    return lo + (hi - lo) * float(torch.rand((), generator=generator))


def randint(low: int, high: int, generator: torch.Generator | None) -> int:
    """A uniform integer in ``[low, high]`` (both inclusive)."""
    if low == high:
        return low
    return int(torch.randint(low, high + 1, (), generator=generator))


def chance(p: float, generator: torch.Generator | None) -> bool:
    """``True`` with probability ``p``; ``p`` of 0 or 1 draws nothing."""
    if p >= 1:
        return True
    if p <= 0:
        return False
    return float(torch.rand((), generator=generator)) < p


# --- Value scaling ---

def to_unit(x: torch.Tensor) -> torch.Tensor:
    """A float32 copy of ``x`` with ``uint8``/``uint16`` scaled to ``[0, 1]``; floats are copied as they are."""
    if x.dtype == torch.uint8:
        return x.float().div_(255.0)
    if x.dtype == torch.uint16:
        return x.float().div_(65535.0)
    if x.dtype == torch.bool:
        return x.float()
    if x.is_floating_point():
        return x.float().clone()
    raise TypeError(f"expected uint8, uint16, bool, or float pixels, got {x.dtype}")


def from_unit(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Undo ``to_unit``: round and clamp to ``uint8``/``uint16``; floats are cast without clamping."""
    if dtype == torch.uint8:
        return x.mul(255.0).round_().clamp_(0, 255).to(torch.uint8)
    if dtype == torch.uint16:
        return x.mul(65535.0).round_().clamp_(0, 65535).to(torch.int32).to(torch.uint16)
    return x.to(dtype)


# --- Masks and boxes ---

def mask_bbox(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    """The tight ``(x1, y1, x2, y2)`` box (exclusive ``x2``/``y2``) of a ``[H, W]`` mask's nonzero pixels."""
    rows = mask.any(dim=1).nonzero()
    if rows.numel() == 0:
        return None
    cols = mask.any(dim=0).nonzero()
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def masks_to_boxes(masks: torch.Tensor) -> torch.Tensor:
    """``[N, 4]`` float XYXY boxes (exclusive ``x2``/``y2``) of ``[N, H, W]`` masks; empty masks give zeros."""
    out = torch.zeros(masks.shape[0], 4)
    for i, m in enumerate(masks):
        box = mask_bbox(m)
        if box is not None:
            out[i] = torch.tensor(box, dtype=torch.float32)
    return out


def overlap_fraction(box: Box, others: Sequence[Box]) -> float:
    """The largest fraction of ``box``'s area covered by any one of ``others`` (0 when ``others`` is empty)."""
    x1, y1, x2, y2 = box
    area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    if area <= 0:
        return 0.0
    best = 0.0
    for ox1, oy1, ox2, oy2 in others:
        iw = min(x2, ox2) - max(x1, ox1)
        ih = min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / area)
    return best
