"""How pasted pixels mix with the image: alpha, Gaussian-feathered alpha, Poisson, and histogram matching.

A *blend* is a callable ``blend(canvas, patch, alpha, top, left, generator) -> canvas`` that
writes ``patch`` (``[C, h, w]``) into ``canvas`` (``[C, H, W]``) at row ``top``, column
``left``, weighted by ``alpha`` (``[h, w]``). All values are float in ``[0, 1]``; the patch is
already resized and lies fully inside the canvas. A blend may change ``canvas`` in place and
must return it. Blends change only pixels: labels always come from the object's alpha
(``CopyPaste``, ``mask_threshold``), so feathering or Poisson never moves a box.

    ==============  =============================================================================
    Blend           Effect, and when to use it
    ==============  =============================================================================
    AlphaBlend      ``alpha * patch + (1 - alpha) * canvas``. Exact and fast; hard edges with
                    binary masks. The paper found plain pasting works as well as fancier blends
                    for large-scale training.
    GaussianBlend   Feathers the alpha with a Gaussian first, hiding the cut edge (Dwibedi et
                    al.). Good default for cutouts with jagged polygon masks.
    PoissonBlend    ``cv2.seamlessClone``: matches the patch's gradients to the surroundings so
                    colors and brightness blend in. Slow (a linear solve per object), 8-bit
                    inside the patch, and it can wash out objects on busy or very dark
                    backgrounds.
    HistogramMatch  Wraps another blend and first maps the patch's color histogram to the
                    canvas's (around the box, or the whole image). Use it when cutouts come from
                    other lighting, such as daytime objects pasted into low-light images.
    ==============  =============================================================================

Examples:
    >>> canvas = torch.zeros(3, 4, 4)
    >>> out = AlphaBlend()(canvas, torch.ones(3, 2, 2), torch.full((2, 2), 0.5), top=1, left=1)
    >>> out[0].tolist()
    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0], [0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.0, 0.0]]

References:
    - Dwibedi et al., "Cut, Paste and Learn", ICCV 2017 (blending modes, Gaussian and Poisson).
      https://arxiv.org/abs/1708.01642
    - Pérez et al., "Poisson Image Editing", SIGGRAPH 2003. https://doi.org/10.1145/1201775.882269
    - Ghiasi et al., "Simple Copy-Paste", CVPR 2021 (plain pasting suffices at scale).
      https://arxiv.org/abs/2012.07177
"""

__all__ = [
    "AlphaBlend",
    "Blend",
    "GaussianBlend",
    "HistogramMatch",
    "PoissonBlend",
    "match_histograms",
]

import math
from typing import Literal, Protocol, runtime_checkable

import cv2
import numpy as np
import torch
from torchvision.transforms.v2 import functional as F

from mon.data.augment._common import RangeLike, as_range, uniform


@runtime_checkable
class Blend(Protocol):
    """Anything that pastes a ``[C, h, w]`` patch into a ``[C, H, W]`` canvas at ``(top, left)`` with an alpha."""

    def __call__(
        self,
        canvas   : torch.Tensor,
        patch    : torch.Tensor,
        alpha    : torch.Tensor,
        top      : int,
        left     : int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor: ...


def _composite(canvas: torch.Tensor, patch: torch.Tensor, alpha: torch.Tensor, top: int, left: int) -> torch.Tensor:
    h, w   = alpha.shape
    region = canvas[:, top:top + h, left:left + w]
    region.mul_(1 - alpha).add_(patch * alpha)
    return canvas


class AlphaBlend:
    """Composite by alpha: ``alpha * patch + (1 - alpha) * canvas``.

    Args:
        hard: Threshold the alpha at ``threshold`` first (a binary paste, as in the paper's plain
            copy-paste); soft mattes are used as they are otherwise.
        threshold: Alpha threshold for ``hard``.
    """

    def __init__(self, *, hard: bool = False, threshold: float = 0.5) -> None:
        self.hard      = hard
        self.threshold = threshold

    def __call__(
        self,
        canvas   : torch.Tensor,
        patch    : torch.Tensor,
        alpha    : torch.Tensor,
        top      : int,
        left     : int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if self.hard:
            alpha = (alpha >= self.threshold).to(alpha.dtype)
        return _composite(canvas, patch, alpha, top, left)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(hard={self.hard})"


class GaussianBlend:
    """Feather the alpha with a Gaussian blur, then alpha-composite.

    The blur feathers inward: the alpha is padded with zeros, blurred, and cropped back, so
    the paste never spreads outside the object's box and the edge pixels fade out. Labels still
    come from the unblurred alpha.

    Args:
        sigma: Blur standard deviation in pixels, a number or ``(low, high)`` drawn per object
            (Dwibedi et al. used about 1–2 px; scale it with the object size via ``relative``).
        relative: Read ``sigma`` as a fraction of the object's shorter side (e.g. ``0.02``), so small
            and large objects are feathered alike.

    Examples:
        >>> canvas = torch.zeros(1, 9, 9)
        >>> out = GaussianBlend(sigma=1.0)(canvas, torch.ones(1, 5, 5), torch.ones(5, 5), top=2, left=2)
        >>> bool(out[0, 4, 4] > out[0, 2, 2] > 0), float(out[0, 0, 0])
        (True, 0.0)
    """

    def __init__(self, sigma: RangeLike = 1.0, *, relative: bool = False) -> None:
        self.sigma    = as_range(sigma, "sigma", low=0)
        self.relative = relative

    def __call__(
        self,
        canvas   : torch.Tensor,
        patch    : torch.Tensor,
        alpha    : torch.Tensor,
        top      : int,
        left     : int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        sigma = uniform(self.sigma, generator) * (min(alpha.shape) if self.relative else 1.0)
        if sigma > 0:
            radius = max(1, math.ceil(3 * sigma))
            padded = torch.nn.functional.pad(alpha[None], [radius] * 4)
            alpha  = F.gaussian_blur(padded, [2 * radius + 1] * 2, [sigma, sigma])[0, radius:-radius, radius:-radius]
            alpha  = torch.minimum(alpha, (alpha > 0).float())  # numerically exact zeros outside
        return _composite(canvas, patch, alpha, top, left)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(sigma={self.sigma}, relative={self.relative})"


class PoissonBlend:
    """Poisson (gradient-domain) blending with OpenCV's ``seamlessClone``.

    Pixels inside the object's mask get the patch's gradients with the canvas's colors at the
    boundary, so the object takes on the local brightness and tint. The region is solved in
    8-bit, so ``uint16`` and float images lose precision inside the pasted box only. OpenCV
    needs a margin around the object; objects touching the image border, or too small to solve
    (under 3 px), fall back to ``fallback``.

    Args:
        mode: ``"normal"`` (patch gradients) or ``"mixed"`` (the stronger of patch and canvas
            gradients per pixel: keeps background texture visible through thin or transparent
            objects).
        threshold: Alpha threshold for the clone mask.
        fallback: Blend for objects that can't be cloned.
    """

    def __init__(
        self,
        mode     : Literal["normal", "mixed"] = "normal",
        *,
        threshold: float = 0.5,
        fallback : Blend | None = None,
    ) -> None:
        if mode not in ("normal", "mixed"):
            raise ValueError(f"mode must be 'normal' or 'mixed', got {mode!r}")
        self.mode      = mode
        self.threshold = threshold
        self.fallback  = fallback if fallback is not None else AlphaBlend()

    def __call__(
        self,
        canvas   : torch.Tensor,
        patch    : torch.Tensor,
        alpha    : torch.Tensor,
        top      : int,
        left     : int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        C, H, W = canvas.shape
        h, w    = alpha.shape
        mask    = (alpha >= self.threshold).numpy().astype(np.uint8) * 255
        margin  = 2
        if (min(h, w) < 3 or top < margin or left < margin or top + h + margin > H or left + w + margin > W
                or not mask.any()):
            return self.fallback(canvas, patch, alpha, top, left, generator)
        y0, x0 = top - margin, left - margin
        y1, x1 = top + h + margin, left + w + margin
        dst  = _to_u8_hwc3(canvas[:, y0:y1, x0:x1])
        src  = dst.copy()
        src[margin:margin + h, margin:margin + w] = _to_u8_hwc3(patch)
        full = np.zeros(dst.shape[:2], dtype=np.uint8)
        full[margin:margin + h, margin:margin + w] = mask
        bx, by, bw, bh = cv2.boundingRect(full)
        center = (bx + bw // 2, by + bh // 2)  # identity placement: src and dst share a frame
        flag   = cv2.NORMAL_CLONE if self.mode == "normal" else cv2.MIXED_CLONE
        try:
            out = cv2.seamlessClone(src, dst, full, center, flag)
        except cv2.error:
            return self.fallback(canvas, patch, alpha, top, left, generator)
        res = torch.from_numpy(out).permute(2, 0, 1).float().div_(255.0)
        res = res[:1] if C == 1 else res
        sel = torch.from_numpy(full > 0)
        canvas[:, y0:y1, x0:x1] = torch.where(sel, res, canvas[:, y0:y1, x0:x1])
        return canvas

    def __repr__(self) -> str:
        return f"{type(self).__name__}(mode={self.mode!r}, fallback={self.fallback!r})"


def _to_u8_hwc3(x: torch.Tensor) -> np.ndarray:
    """``[C, h, w]`` float in ``[0, 1]`` → contiguous ``h × w × 3`` ``uint8`` (gray repeated)."""
    if x.shape[0] == 1:
        x = x.expand(3, -1, -1)
    arr: np.ndarray = x.mul(255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous().numpy()
    return arr


def match_histograms(
    source        : torch.Tensor,
    reference     : torch.Tensor,
    source_mask   : torch.Tensor | None = None,
    reference_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map each channel of ``source`` so its value distribution matches ``reference``'s.

    Exact quantile matching: every source pixel takes the reference value at its own quantile
    (rank), with linear interpolation between reference values. Only masked pixels count, and
    only masked source pixels change.

    Args:
        source: ``[C, h, w]`` float.
        reference: ``[C, H, W]`` float with the same ``C`` (any size).
        source_mask: ``[h, w]`` bool; the source pixels to use and change (all if ``None``).
        reference_mask: ``[H, W]`` bool; the reference pixels to match (all if ``None``).

    Returns:
        A new ``[C, h, w]`` tensor.

    Examples:
        >>> src = torch.tensor([[[0.0, 0.1, 0.2, 0.3]]])
        >>> ref = torch.tensor([[[0.5, 0.6, 0.7, 0.8]]])
        >>> [round(v, 2) for v in match_histograms(src, ref)[0, 0].tolist()]
        [0.5, 0.6, 0.7, 0.8]
    """
    if source.shape[0] != reference.shape[0]:
        raise ValueError(f"channel counts differ: {source.shape[0]} vs {reference.shape[0]}")
    out  = source.clone()
    smask = torch.ones(source.shape[1:], dtype=torch.bool) if source_mask is None else source_mask.bool()
    rmask = torch.ones(reference.shape[1:], dtype=torch.bool) if reference_mask is None else reference_mask.bool()
    n, m = int(smask.sum()), int(rmask.sum())
    if n == 0 or m == 0:
        return out
    for c in range(source.shape[0]):
        vals   = source[c][smask]
        ref    = reference[c][rmask].sort().values
        ranks  = torch.empty(n, dtype=torch.float32)
        ranks[vals.argsort()] = torch.arange(n, dtype=torch.float32)
        q      = ranks / max(n - 1, 1) * (m - 1)
        lo     = q.floor().long().clamp(0, m - 1)
        hi     = (lo + 1).clamp(max=m - 1)
        frac   = q - lo.float()
        out[c][smask] = ref[lo] * (1 - frac) + ref[hi] * frac
    return out


class HistogramMatch:
    """Match the patch's color histogram to the canvas, then paste with another blend.

    Args:
        blend: The blend that does the pasting.
        reference: ``"region"`` (the canvas around the box, ``context`` times its size; local
            lighting), or ``"image"`` (the whole canvas; global look).
        context: Size of the ``"region"`` reference window relative to the box (``>= 1``).
        strength: Mix between the original (0) and matched (1) patch, a number or
            ``(low, high)`` drawn per object; below 1 keeps some of the object's own contrast.

    Examples:
        A bright object pasted into a dark image comes out dark:

        >>> canvas = torch.full((3, 16, 16), 0.1)
        >>> out = HistogramMatch(AlphaBlend())(canvas, torch.full((3, 4, 4), 0.9), torch.ones(4, 4), top=6, left=6)
        >>> round(float(out[0, 7, 7]), 2)
        0.1
    """

    def __init__(
        self,
        blend    : Blend | None = None,
        *,
        reference: Literal["region", "image"] = "region",
        context  : float = 3.0,
        strength : RangeLike = 1.0,
    ) -> None:
        if reference not in ("region", "image"):
            raise ValueError(f"reference must be 'region' or 'image', got {reference!r}")
        if context < 1:
            raise ValueError(f"context must be >= 1, got {context}")
        self.blend     = blend if blend is not None else AlphaBlend()
        self.reference = reference
        self.context   = context
        self.strength  = as_range(strength, "strength", low=0, high=1)

    def __call__(
        self,
        canvas   : torch.Tensor,
        patch    : torch.Tensor,
        alpha    : torch.Tensor,
        top      : int,
        left     : int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        s = uniform(self.strength, generator)
        if s > 0:
            h, w = alpha.shape
            H, W = canvas.shape[1:]
            if self.reference == "image":
                ref = canvas
            else:
                cy, cx = top + h / 2, left + w / 2
                ry, rx = h * self.context / 2, w * self.context / 2
                ref    = canvas[:, max(0, int(cy - ry)):min(H, math.ceil(cy + ry)),
                                   max(0, int(cx - rx)):min(W, math.ceil(cx + rx))]
            matched = match_histograms(patch, ref, source_mask=alpha > 0)
            patch   = patch * (1 - s) + matched * s
        return self.blend(canvas, patch, alpha, top, left, generator)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}({self.blend!r}, reference={self.reference!r}, context={self.context}, "
                f"strength={self.strength})")
