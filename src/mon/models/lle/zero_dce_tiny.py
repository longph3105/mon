"""Zero-DCE Tiny: Zero-DCE++'s curves from a CSP network of Ghost modules (2,731 parameters).

DCE-Net Tiny keeps Zero-DCE++'s single curve map, shared by 8 iterations and estimated on a downsampled copy, and
shrinks its estimator: the first layer's 32 maps are split in two (CSPNet); one half skips to the output layer,
the other runs a 16-channel DCE-Net path. Every layer but the last is a Ghost module (a bias-free 1×1 convolution
to half the outputs, a bias-free 3×3 depthwise convolution of those for the other half, ReLU after each); the last
is Zero-DCE++'s depthwise-separable convolution with Tanh. Training adds a channel consistency loss to Zero-DCE++'s
losses (``ZeroDCETinyLoss``).

No code or weights are released; this follows the paper. Choices it leaves open:

- Layer widths come from its Figure 2 and are fixed by its parameter counts: this layout gives 2,731 (Zero-DCE
  Tiny), and the same reading gives its ablations' 5,331 (Ghost modules only) and 5,153 (CSP only). The last Ghost
  module maps the 32 joined maps to 32; with the skipped half, the output layer sees 48. Concatenation order
  (skip first, as in DCE-Net) and which half skips (the first) are not visible in the figure.
- The channel consistency loss ``KL(R − B ‖ R' − B') + …`` does not say how a channel difference becomes a
  distribution: here it is a softmax over each image's pixels (``ChannelConsistencyLoss``).
- Initialization: N(0, 0.02) for every convolution weight (the paper's "Gaussian function"), biases at PyTorch's
  default, as Zero-DCE's ``weights_init``. Training runs at full resolution (``scale_factor=1``), as Zero-DCE++'s
  official script; the paper's default test downsampling is 12.

Results (owner's run of ``ZERO_DCE_TINY_RECIPE``, best epoch 93; 2026-12-04; PSNR / SSIM of 8-bit outputs at native
size, ``scale_factor=12``): ``sice_under`` 16.20 / 0.594 and ``lol_v1`` 17.24 / 0.688. The released Zero-DCE++ under
the same protocol: 17.51 / 0.601 and 15.35 / 0.672. The paper (its own 2,300-image SICE Part 2 set at 1200×900):
Zero-DCE Tiny 16.50 / 0.61, Zero-DCE++ 16.42 / 0.58. So the paper's SICE result is not reproduced (1.3 dB below
Zero-DCE++ here, 0.08 above in the paper), likely from the guessed optimizer settings or channel loss; on LOL-v1 the
run is 1.9 dB above Zero-DCE++.

Examples:
    >>> import torch
    >>> model = ZeroDCETiny(scale_factor=12).eval()
    >>> sum(p.numel() for p in model.parameters())
    2731
    >>> model(torch.rand(1, 3, 120, 180))["enhanced"].shape
    torch.Size([1, 3, 120, 180])

References:
    - Mu et al., "A More Effective Zero-DCE Variant: Zero-DCE Tiny", Electronics 11(17), 2750, 2022.
      https://doi.org/10.3390/electronics11172750
    - Han et al., "GhostNet: More Features from Cheap Operations", CVPR 2020. https://arxiv.org/abs/1911.11907
"""

__all__ = [
    "ZERO_DCE_TINY_RECIPE",
    "ChannelConsistencyLoss",
    "ZeroDCETiny",
    "ZeroDCETinyLoss",
    "ZeroDCETiny_Weights",
]

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.models.lle.zero_dce import ZeroDCELoss, _conv_weights_init, _DSConv, apply_curves
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.training import StepOutput, TrainRecipe


# --- Weights ---

class ZeroDCETiny_Weights(WeightsEnum):
    """Zero-DCE Tiny weights (none are released; the owner's own run)."""

    SICE_ME = Weights(
        path   = "lle/zero_dce_tiny/zero_dce_tiny_sice_me.pt",
        name   = "Zero-DCE Tiny, own run of ZERO_DCE_TINY_RECIPE (SICE-ME at 512, 100 epochs), best epoch 93",
        sha256 = "6b1caff25aa66d476e9fc03c25c283cb787e80d3275f9ab360b865bcb2dc6a97",
        meta   = {"source": "runs/train/zero_dce_tiny/sice_me_train/2026-12-04_013550_paper/best.pt (mon a83d575)",
                  "train": "sice_me", "test_scale_factor": 12,
                  "eval": {"sice_under": {"psnr": 16.20, "ssim": 0.594}, "lol_v1": {"psnr": 17.24, "ssim": 0.688}}},
    )
    DEFAULT = SICE_ME


# --- Model ---

class GhostModule(nn.Module):
    """Ghost module without batch norm or bias: ``cat(p, dw(p))`` with ``p = relu(1×1 conv(x))``, ``dw`` a ReLU'd
    3×3 depthwise convolution. ``out_channels`` must be even.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if out_channels % 2:
            raise ValueError(f"GhostModule needs an even out_channels, got {out_channels}")
        half = out_channels // 2
        self.primary = nn.Conv2d(in_channels, half, 1, 1, 0, bias=False)
        self.cheap   = nn.Conv2d(half, half, 3, 1, 1, groups=half, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        p = F.relu(self.primary(x))
        return torch.cat([p, F.relu(self.cheap(p))], dim=1)


class ZeroDCETiny(nn.Module):
    """Zero-DCE Tiny: DCE-Net Tiny (CSP split, Ghost modules) estimating one curve map shared by all iterations.

    Args:
        channels: Image channels.
        hidden_dim: Base feature maps (32); the DCE-Net path runs at half of them.
        num_iters: Curve iterations (8).
        scale_factor: Estimate the curve on the input downsampled by this factor (bilinear), then upsample it to the
            input size, as ``ZeroDCEPP``; the paper's default is 12, training uses 1.

    Shapes:
        ``forward(image [B, C, H, W] in [0, 1])`` → ``{"enhanced": [B, C, H, W], "curve": [B, C, H, W]}``;
        any ``H, W >= scale_factor``.
    """

    weights_enum: ClassVar[type[WeightsEnum]] = ZeroDCETiny_Weights

    def __init__(self, channels: int = 3, hidden_dim: int = 32, num_iters: int = 8, scale_factor: float = 1.0) -> None:
        super().__init__()
        if scale_factor < 1:
            raise ValueError(f"scale_factor must be >= 1, got {scale_factor}")
        if hidden_dim % 4:
            raise ValueError(f"hidden_dim must be a multiple of 4, got {hidden_dim}")
        self.channels     = channels
        self.num_iters    = num_iters
        self.scale_factor = scale_factor
        half = hidden_dim // 2
        self.split   = half
        self.e_conv1 = GhostModule(channels,   hidden_dim)
        self.e_conv2 = GhostModule(half,       half)
        self.e_conv3 = GhostModule(half,       half)
        self.e_conv4 = GhostModule(half,       half)
        self.e_conv5 = GhostModule(half * 2,   half)
        self.e_conv6 = GhostModule(half * 2,   half)
        self.e_conv7 = GhostModule(half * 2,   hidden_dim)
        self.e_conv8 = _DSConv(hidden_dim + half, channels)
        self.apply(_conv_weights_init)

    def extra_repr(self) -> str:
        return f"scale_factor={self.scale_factor}"

    def estimate(self, image: Tensor) -> Tensor:
        """DCE-Net Tiny alone: the curve map ``[B, C, H', W']`` in ``[-1, 1]`` for ``image`` (no resizing)."""
        x1 = self.e_conv1(image)
        skip, x1 = x1[:, :self.split], x1[:, self.split:]
        x2 = self.e_conv2(x1)
        x3 = self.e_conv3(x2)
        x4 = self.e_conv4(x3)
        x5 = self.e_conv5(torch.cat([x3, x4], 1))
        x6 = self.e_conv6(torch.cat([x2, x5], 1))
        x7 = self.e_conv7(torch.cat([x1, x6], 1))
        curve: Tensor = torch.tanh(self.e_conv8(torch.cat([skip, x7], 1)))
        return curve

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        if self.scale_factor == 1:
            x = image
        else:
            h, w = image.shape[-2:]
            if min(h, w) < self.scale_factor:
                raise ValueError(f"input {h}×{w} is smaller than scale_factor={self.scale_factor}")
            x = F.interpolate(image, scale_factor=1 / self.scale_factor, mode="bilinear")
        curve = self.estimate(x)
        if self.scale_factor != 1:
            curve = F.interpolate(curve, size=image.shape[-2:], mode="bilinear", align_corners=True)
        return {"enhanced": apply_curves(image, [curve] * self.num_iters), "curve": curve}


# --- Losses ---

_PAIRS = ((0, 2), (0, 1), (1, 2))  # R − B, R − G, G − B


class ChannelConsistencyLoss(nn.Module):
    """``KL(R − B ‖ R' − B') + KL(R − G ‖ R' − G') + KL(G − B ‖ G' − B')`` between ``image`` and ``enhanced``.

    Each channel difference becomes a distribution over the image's pixels by a softmax (the paper does not say
    how); ``KL(P ‖ Q) = Σ P (log P − log Q)`` with ``P`` from the input. One value per sample, then ``reduction``.
    """

    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()
        check_reduction(reduction)
        self.reduction = reduction

    def forward(self, image: Tensor, enhanced: Tensor) -> Tensor:
        total = image.new_zeros(image.shape[0])
        for a, b in _PAIRS:
            log_p = F.log_softmax((image[:, a] - image[:, b]).flatten(1), dim=1)
            log_q = F.log_softmax((enhanced[:, a] - enhanced[:, b]).flatten(1), dim=1)
            total = total + (log_p.exp() * (log_p - log_q)).sum(dim=1)
        return reduce_loss(total, self.reduction)


class ZeroDCETinyLoss(ZeroDCELoss):
    """Zero-DCE++'s loss (smoothness weight 1600) plus ``kl_weight`` (5) × ``ChannelConsistencyLoss``.

    The paper's weights "1, 10, 5, 1600, and 5": spatial, exposure, color, smoothness, channel consistency.
    """

    def __init__(
        self,
        spatial_weight : float = 1.0,
        exposure_weight: float = 10.0,
        color_weight   : float = 5.0,
        tv_weight      : float = 1600.0,
        kl_weight      : float = 5.0,
        patch_size     : int   = 16,
        exposure       : float = 0.6,
        reduction      : Reduction = "mean",
    ) -> None:
        super().__init__(spatial_weight, exposure_weight, color_weight, tv_weight, patch_size, exposure, reduction)
        self.weights["channel"] = kl_weight
        self.channel = ChannelConsistencyLoss(reduction="none")

    def terms(self, enhanced: Tensor, curve: Tensor, image: Tensor) -> dict[str, Tensor]:
        out = super().terms(enhanced, curve, image)
        out["channel"] = reduce_loss(self.weights["channel"] * self.channel(image, enhanced), self.reduction)
        return out


# --- Training recipe ---

def _train_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    assert isinstance(loss, ZeroDCETinyLoss)
    image = batch["image"]
    out   = model(image)
    terms = loss.terms(out["enhanced"], out["curve"], image)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


ZERO_DCE_TINY_RECIPE = TrainRecipe(
    loss     = ZeroDCETinyLoss,
    step     = _train_step,
    defaults = {
        "data": "sice_me", "split": "train", "resize": [512, 512], "batch_size": 8, "epochs": 100,
        "model_args": {"scale_factor": 1.0}, "optimizer": {"name": "adam", "lr": 1e-3},
    },
    source   = "Zero-DCE Tiny paper (Electronics 2022) §4: SICE Part 1 (2,422 train / 600 val) at 512×512, batch 8, "
               "N(0, 0.02) init, Adam with default parameters at a constant rate, 100 epochs; loss weights 1, 10, 5, "
               "1600, 5",
    notes    = ("no official code: Adam's default rate (1e-3) is taken literally, with no weight decay or gradient "
                "clipping (Zero-DCE++'s script uses 1e-4, weight decay 1e-4, clip 0.1); the channel consistency loss's "
                "softmax is a guess. Resizing is torchvision bicubic + antialias. This recipe (2026-12-04, best epoch "
                "93, test scale_factor 12): sice_under PSNR 16.20 / SSIM 0.594, lol_v1 17.24 / 0.688; released "
                "Zero-DCE++ 17.51 / 0.601 and 15.35 / 0.672; paper SICE Part 2: Tiny 16.50 / 0.61, Zero-DCE++ "
                "16.42 / 0.58"),
)
"""Zero-DCE Tiny training from the paper: Adam (defaults, constant rate), batch 8, 100 epochs on SICE-ME at 512."""
