"""Noise level and SNR of one image, without weights.

``estimate_sigma`` gives one sigma per image, ``noise_map`` a local sigma, and ``snr_map`` the SNR per pixel, all on
luma. The noise estimators read it through the residual of a 3 × 3 Laplacian difference, which
cancels flat areas and linear gradients and is scaled to keep the standard deviation of white noise. Two limits:

- Texture reads as noise, and noise that is correlated between pixels (JPEG, resizing) reads low.
- On RGB input the result is the noise of the luma. Noise of equal sigma, independent per channel, has a luma
  sigma of 0.67 times that.

References:
    - Immerkær, "Fast Noise Variance Estimation", CVIU 1996 (the residual and ``"mean"``).
      https://doi.org/10.1006/cviu.1996.0060
    - Donoho and Johnstone, "Ideal Spatial Adaptation by Wavelet Shrinkage", Biometrika 1994 (the median absolute
      deviation as a noise estimate, there on wavelet coefficients). https://doi.org/10.1093/biomet/81.3.425
    - Xu et al., "SNR-Aware Low-Light Image Enhancement", CVPR 2022 (the SNR map).
"""

__all__ = [
    "NoiseMap",
    "NoiseMethod",
    "SNRMap",
    "estimate_sigma",
    "noise_map",
    "snr_map",
]

import math
from typing import Literal, get_args

import torch
from torch import Tensor, nn
from torch.nn import functional as F

NoiseMethod = Literal["mad", "mean"]

_LUMA = (0.299, 0.587, 0.114)       # BT.601


# --- Helpers ---

def _luma(image: Tensor) -> Tensor:
    """``[B, 1 or 3, H, W]`` → ``[B, 1, H, W]``, in at least ``float32``."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError(f"image must be [B, 1 or 3, H, W], got shape {tuple(image.shape)}")
    if not image.is_floating_point():
        raise TypeError(f"image must be floating point, got {image.dtype}")
    x = image.to(torch.promote_types(image.dtype, torch.float32))
    if x.shape[1] == 1:
        return x
    return (x * x.new_tensor(_LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)


def _residual(image: Tensor) -> Tensor:
    """Luma filtered by ``[[1, -2, 1], [-2, 4, -2], [1, -2, 1]] / 6``, without borders: ``[B, 1, H − 2, W − 2]``."""
    luma = _luma(image)
    if min(luma.shape[-2:]) < 3:
        raise ValueError(f"image must be at least 3 × 3, got {tuple(luma.shape[-2:])}")
    return luma.diff(n=2, dim=-1).diff(n=2, dim=-2) / 6


def _check_window(window: int) -> None:
    if window < 1 or window % 2 == 0:
        raise ValueError(f"window must be odd and positive, got {window}")


def _local_mean(x: Tensor, window: int) -> Tensor:
    """Mean over ``window × window`` pixels, over the pixels inside the image at its borders."""
    return F.avg_pool2d(x, window, stride=1, padding=window // 2, count_include_pad=False)


# --- Functions ---

def estimate_sigma(image: Tensor, method: NoiseMethod = "mad") -> Tensor:
    """Standard deviation of white Gaussian noise in each image's luma, in the image's units.

    Args:
        image: ``[B, 1 or 3, H, W]`` floating point, at least 3 × 3.
        method: ``"mad"``, ``1.4826 · median|r − median(r)|`` of the residual ``r``, which ignores edges and sparse
            texture; or ``"mean"``, ``sqrt(π/2) · mean|r|``, which counts them.

    Returns:
        ``[B]``, in ``image``'s dtype. ``"mad"`` gives 0 when over half of the residuals are equal, as in dark
        8-bit images where most pixels are clipped to black; use ``"mean"`` there.

    Examples:
        >>> noise = 0.1 * torch.randn(1, 1, 256, 256, generator=torch.Generator().manual_seed(0))
        >>> round(estimate_sigma(0.5 + noise).item(), 2)
        0.1
    """
    if method not in get_args(NoiseMethod):
        raise ValueError(f"method must be one of {get_args(NoiseMethod)}, got {method!r}")
    r = _residual(image).flatten(1)
    if method == "mean":
        sigma = math.sqrt(math.pi / 2) * r.abs().mean(1)
    else:                           # Per image: the median over a dim is not deterministic on CUDA.
        sigma = 1.4826 * torch.stack([(x - x.median()).abs().median() for x in r])
    return sigma.to(image.dtype)


def noise_map(image: Tensor, window: int = 15) -> Tensor:
    """Local noise sigma of the luma: ``estimate_sigma``'s ``"mean"`` over ``window × window`` pixels.

    Args:
        image: ``[B, 1 or 3, H, W]`` floating point, at least 3 × 3.
        window: Odd side of the window. Larger is steadier but blurs changes in the noise level.

    Returns:
        ``[B, 1, H, W]``, in ``image``'s units and dtype. The outermost pixels, which have no residual, repeat
        their neighbors'.
    """
    _check_window(window)
    r = F.pad(_residual(image).abs(), (1, 1, 1, 1), mode="replicate")
    return (math.sqrt(math.pi / 2) * _local_mean(r, window)).to(image.dtype)


def snr_map(image: Tensor, window: int = 5, eps: float = 1e-4) -> Tensor:
    """Signal-to-noise ratio per pixel of the luma: ``blur / (|luma − blur| + eps)``, ``blur`` the local mean.

    Args:
        image: ``[B, 1 or 3, H, W]`` floating point.
        window: Odd side of the local mean.
        eps: Keeps flat areas finite, in the image's units; a flat area of level ``v`` gives ``v / eps``.

    Returns:
        ``[B, 1, H, W]``, in ``image``'s dtype, not normalized (SNR-Aware divides by each image's maximum).
    """
    _check_window(window)
    luma = _luma(image)
    blur = _local_mean(luma, window)
    return (blur / ((luma - blur).abs() + eps)).to(image.dtype)


# --- Modules ---

class NoiseMap(nn.Module):
    """``noise_map`` as a module."""

    def __init__(self, window: int = 15) -> None:
        super().__init__()
        _check_window(window)
        self.window = window

    def forward(self, image: Tensor) -> Tensor:
        return noise_map(image, self.window)


class SNRMap(nn.Module):
    """``snr_map`` as a module."""

    def __init__(self, window: int = 5, eps: float = 1e-4) -> None:
        super().__init__()
        _check_window(window)
        self.window = window
        self.eps    = eps

    def forward(self, image: Tensor) -> Tensor:
        return snr_map(image, self.window, self.eps)
