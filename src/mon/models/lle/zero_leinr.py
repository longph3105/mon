"""Zero-LEINR: zero-reference low-light enhancement with intrinsic noise reduction.

Two Zero-DCE branches (``enh_b1``, ``enh_b2``; ``mon.models.lle.zero_dce.ZeroDCE``, same layers) enhance the
input; the output takes its per-pixel brightness (RGB norm) from branch 1 and its color direction from branch 2
(``fuse``). A Neighbor2Neighbor U-Net (``denoiser``) then removes the noise the curves amplified. Branch 1 trains
on Zero-DCE's losses, branch 2 on the same losses with a color angle loss to the input in place of the gray-world
color loss, and the denoiser on Neighbor2Neighbor's subsampled pairs of the fused image (``ZeroLEINRLoss``,
``ZERO_LEINR_RECIPE``: three optimizers updated in turn on each batch).

Parameter names inside each part match the official code (``enhance_net_nopool``, ``arch_unet.UNet``);
``merge_official`` turns its three per-part checkpoints into one state dict. No weights are released; the default
weights are an own run of ``ZERO_LEINR_RECIPE`` (``ZeroLEINR_Weights``).

Differences from the official code:

- The branches return the image after all 8 curves and the curve maps; the official also returns the image after
  4, which nothing uses. Its ``mode`` argument has no effect on ``enhance_net_nopool`` and is dropped.
- ``forward`` runs the official ``test()``: fuse, clamp to ``[0, 1]``, round to 8-bit levels, reflect-pad to a
  square whose side is ``max(H, W)`` rounded up to 32 (``np.pad``'s ``reflect``, which also works when a pad is
  longer than the image), denoise, crop. ``quantize=False`` skips the rounding.
- Training noise (Poisson, ``λ`` uniform in ``[5, 50]`` per image, the script's ``poisson5_50``) and the
  Neighbor2Neighbor masks use PyTorch's global generator; the official seeds a fresh CUDA generator from a call
  counter for each draw. ``subsample`` drops an odd last row or column; the official mask indexing
  (``n * h // 2 * w // 2``) is only right for even sizes (training uses 256×256).
- The denoiser's regularizer weight ``epoch / epochs · increase_ratio`` reads the epoch from the trainer's batch.

Results (owner's run of ``ZERO_LEINR_RECIPE``, epoch 100; 2026-12-04; PSNR / SSIM of 8-bit outputs at native size):
``lol_v1`` 18.10 / 0.801, against the paper's 18.02 / 0.78 (reproduced; the paper also trains on LOL). ``sice_under``
(tiled 2048/64; full-size images don't fit in 24 GB) 14.47 / 0.565, against the paper's 17.48 / 0.61 on its 1200×900
set; the released Zero-DCE gives 17.56 here (paper 16.57), so SICE is not reproduced: 3.1 dB below Zero-DCE here,
0.9 above in the paper. Suspects: the training data (no FiveK or LOL), the script's rate 6e-4 (paper 6e-5), and
full-resolution curves and denoising. The run's lowest-loss checkpoint (epoch 74) scores lower (LOL-v1 17.03): the
total loss grows with the epoch through the denoiser's regularizer, so it does not pick the best model.

Examples:
    >>> import torch
    >>> model = ZeroLEINR().eval()
    >>> with torch.no_grad():
    ...     out = model(torch.rand(1, 3, 37, 53))
    >>> out["enhanced"].shape, out["fused"].shape
    (torch.Size([1, 3, 37, 53]), torch.Size([1, 3, 37, 53]))

References:
    - Tang et al., "Zero-LEINR: Zero-Reference Low-light Image Enhancement with Intrinsic Noise Reduction",
      ISCAS 2023. https://doi.org/10.1109/ISCAS46773.2023.10181743, https://github.com/nycu-acm/Zero-LEINR
    - Huang et al., "Neighbor2Neighbor: Self-Supervised Denoising from Single Noisy Images", CVPR 2021.
      https://arxiv.org/abs/2101.02824
"""

__all__ = [
    "ZERO_LEINR_RECIPE",
    "ColorAngleLoss",
    "ZeroLEINR",
    "ZeroLEINRLoss",
    "ZeroLEINR_Weights",
    "add_poisson_noise",
    "fuse",
    "merge_official",
    "pair_indices",
    "subsample",
]

import math
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.models.lle.zero_dce import ZeroDCE, ZeroDCELoss
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.losses.zero_reference import ExposureControlLoss, IlluminationSmoothnessLoss, SpatialConsistencyLoss
from mon.nn.training import StepOutput, TrainRecipe


# --- Weights ---

class ZeroLEINR_Weights(WeightsEnum):
    """Zero-LEINR weights (none are released; the owner's own run)."""

    SICE_ME = Weights(
        path   = "lle/zero_leinr/zero_leinr_sice_me.pt",
        name   = "Zero-LEINR, own run of ZERO_LEINR_RECIPE (SICE-ME at 256, 100 epochs), epoch 100",
        sha256 = "2ed69507af4cd2072ef85def5aefb752eebbb904d47ee2fe7ed5f57cf4f18b12",
        meta   = {"source": "runs/train/zero_leinr/sice_me_train/2026-12-04_032733_paper/last.ckpt, model "
                            "(mon 0c8fadc)",
                  "train": "sice_me",
                  "eval": {"lol_v1": {"psnr": 18.10, "ssim": 0.801}, "sice_under": {"psnr": 14.47, "ssim": 0.565}}},
    )
    DEFAULT = SICE_ME


# --- Fusion ---

def fuse(bright: Tensor, color: Tensor) -> Tensor:
    """Per pixel, ``bright``'s RGB norm along ``color``'s RGB direction (``F.normalize``, eps 1e-12)."""
    out: Tensor = torch.norm(bright, dim=1, keepdim=True) * F.normalize(color, dim=1)
    return out


# --- Denoiser ---

def _official_init(module: nn.Module, scale: float = 0.1) -> None:
    """``arch_unet.initialize_weights``: Kaiming normal (fan in) times ``scale``, zero bias."""
    assert isinstance(module, nn.Conv2d | nn.ConvTranspose2d)
    nn.init.kaiming_normal_(module.weight, a=0, mode="fan_in")
    with torch.no_grad():
        module.weight.mul_(scale)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class _UpsampleCat(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, 2, 2, 0)
        _official_init(self.deconv)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        return torch.cat([self.deconv(x), skip], dim=1)


class N2NUNet(nn.Module):
    """Neighbor2Neighbor's U-Net (``arch_unet.UNet`` without its blind-spot mode): five 2× poolings.

    Args:
        channels: Image channels (in and out).
        features: Encoder feature channels (48).
        zero_last: Leave the last layer at PyTorch's default initialization (the official ``zero_last``).

    Shapes:
        ``[B, C, H, W] → [B, C, H, W]``; ``H, W`` multiples of 32.
    """

    def __init__(self, channels: int = 3, features: int = 48, zero_last: bool = False) -> None:
        super().__init__()
        f = features
        self.enc_conv0 = nn.Conv2d(channels, f, 3, 1, 1)
        self.enc_conv1 = nn.Conv2d(f, f, 3, 1, 1)
        self.enc_conv2 = nn.Conv2d(f, f, 3, 1, 1)
        self.enc_conv3 = nn.Conv2d(f, f, 3, 1, 1)
        self.enc_conv4 = nn.Conv2d(f, f, 3, 1, 1)
        self.enc_conv5 = nn.Conv2d(f, f, 3, 1, 1)
        self.enc_conv6 = nn.Conv2d(f, f, 3, 1, 1)
        self.up5        = _UpsampleCat(f, f)
        self.dec_conv5a = nn.Conv2d(f * 2, f * 2, 3, 1, 1)
        self.dec_conv5b = nn.Conv2d(f * 2, f * 2, 3, 1, 1)
        self.up4        = _UpsampleCat(f * 2, f * 2)
        self.dec_conv4a = nn.Conv2d(f * 3, f * 2, 3, 1, 1)
        self.dec_conv4b = nn.Conv2d(f * 2, f * 2, 3, 1, 1)
        self.up3        = _UpsampleCat(f * 2, f * 2)
        self.dec_conv3a = nn.Conv2d(f * 3, f * 2, 3, 1, 1)
        self.dec_conv3b = nn.Conv2d(f * 2, f * 2, 3, 1, 1)
        self.up2        = _UpsampleCat(f * 2, f * 2)
        self.dec_conv2a = nn.Conv2d(f * 3, f * 2, 3, 1, 1)
        self.dec_conv2b = nn.Conv2d(f * 2, f * 2, 3, 1, 1)
        self.up1        = _UpsampleCat(f * 2, f * 2)
        self.dec_conv1a = nn.Conv2d(f * 2 + channels, 96, 3, 1, 1)
        self.dec_conv1b = nn.Conv2d(96, 96, 3, 1, 1)
        self.nin_a      = nn.Conv2d(96, 96, 1, 1, 0)
        self.nin_b      = nn.Conv2d(96, 96, 1, 1, 0)
        self.nin_c      = nn.Conv2d(96, channels, 1, 1, 0)
        for name, m in self.named_children():
            if isinstance(m, nn.Conv2d) and not (zero_last and name == "nin_c"):
                _official_init(m)

    def forward(self, x: Tensor) -> Tensor:
        skip0 = x
        x = _act(self.enc_conv1(_act(self.enc_conv0(x))))
        skip1 = x = F.max_pool2d(x, 2)
        skip2 = x = F.max_pool2d(_act(self.enc_conv2(x)), 2)
        skip3 = x = F.max_pool2d(_act(self.enc_conv3(x)), 2)
        skip4 = x = F.max_pool2d(_act(self.enc_conv4(x)), 2)
        x = F.max_pool2d(_act(self.enc_conv5(x)), 2)
        x = _act(self.enc_conv6(x))
        x = _act(self.dec_conv5b(_act(self.dec_conv5a(self.up5(x, skip4)))))
        x = _act(self.dec_conv4b(_act(self.dec_conv4a(self.up4(x, skip3)))))
        x = _act(self.dec_conv3b(_act(self.dec_conv3a(self.up3(x, skip2)))))
        x = _act(self.dec_conv2b(_act(self.dec_conv2a(self.up2(x, skip1)))))
        x = _act(self.dec_conv1b(_act(self.dec_conv1a(self.up1(x, skip0)))))
        out: Tensor = self.nin_c(_act(self.nin_b(_act(self.nin_a(x)))))
        return out


def _act(x: Tensor) -> Tensor:
    return F.leaky_relu(x, 0.2)


def _reflect_index(n: int, size: int, device: torch.device) -> Tensor:
    """Indices of ``np.pad(…, (0, size - n), "reflect")`` along one axis (any pad length)."""
    idx = torch.arange(size, device=device)
    if n == 1:
        return torch.zeros_like(idx)
    m = idx % (2 * (n - 1))
    return torch.where(m < n, m, 2 * (n - 1) - m)


def _pad_square(x: Tensor, multiple: int) -> Tensor:
    h, w = x.shape[-2:]
    side = (max(h, w) + multiple - 1) // multiple * multiple
    x = x.index_select(-2, _reflect_index(h, side, x.device))
    return x.index_select(-1, _reflect_index(w, side, x.device))


# --- Model ---

class ZeroLEINR(nn.Module):
    """Zero-LEINR: two Zero-DCE branches fused by brightness and color, then a Neighbor2Neighbor denoiser.

    Args:
        hidden_dim: Branch feature channels (32).
        num_iters: Curve iterations per branch (8).
        features: Denoiser feature channels (48).
        quantize: Round the fused image to 8-bit levels before denoising, as the official test does.

    Shapes:
        ``forward(image [B, 3, H, W] in [0, 1])`` → ``{"enhanced": denoised [B, 3, H, W], "fused": [B, 3, H, W]}``;
        any ``H, W`` (the denoiser pads internally).
    """

    weights_enum: ClassVar[type[WeightsEnum]] = ZeroLEINR_Weights

    pad_multiple = 32

    def __init__(self, hidden_dim: int = 32, num_iters: int = 8, features: int = 48, quantize: bool = True) -> None:
        super().__init__()
        self.quantize = quantize
        self.enh_b1   = ZeroDCE(3, hidden_dim, num_iters)
        self.enh_b2   = ZeroDCE(3, hidden_dim, num_iters)
        self.denoiser = N2NUNet(3, features)

    def extra_repr(self) -> str:
        return f"quantize={self.quantize}"

    def enhance(self, image: Tensor) -> Tensor:
        """Stage 1: the fused (not clamped) enhancement of ``image``."""
        return fuse(self.enh_b1(image)["enhanced"], self.enh_b2(image)["enhanced"])

    def denoise(self, fused: Tensor) -> Tensor:
        """Stage 2 as the official test: clamp, optional 8-bit rounding, square reflect pad, U-Net, crop."""
        x = fused.clamp(0, 1)
        if self.quantize:
            x = torch.floor(x * 255.0 + 0.5) / 255.0
        h, w = x.shape[-2:]
        out: Tensor = self.denoiser(_pad_square(x, self.pad_multiple))[..., :h, :w]
        return out

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        fused = self.enhance(image)
        return {"enhanced": self.denoise(fused), "fused": fused}


def merge_official(
    b1: Mapping[str, Tensor], b2: Mapping[str, Tensor], denoiser: Mapping[str, Tensor],
) -> dict[str, Tensor]:
    """One ``ZeroLEINR`` state dict from the official ``Model_enh_b1``, ``Model_enh_b2`` and ``Model_denoise``
    checkpoints (a ``DataParallel`` ``module.`` prefix is removed)."""
    out: dict[str, Tensor] = {}
    for prefix, sd in (("enh_b1", b1), ("enh_b2", b2), ("denoiser", denoiser)):
        out |= {f"{prefix}.{k.removeprefix('module.')}": v for k, v in sd.items()}
    return out


# --- Training helpers ---

def add_poisson_noise(image: Tensor, lam: tuple[float, float] = (5.0, 50.0)) -> Tensor:
    """``poisson(λ·x) / λ`` with ``λ`` uniform in ``lam`` per image (the official ``poisson5_50``)."""
    lo, hi = lam
    scale = torch.rand(image.shape[0], 1, 1, 1, device=image.device) * (hi - lo) + lo
    return torch.poisson(scale * image) / scale


_PAIRS = ((0, 1), (0, 2), (1, 3), (2, 3), (1, 0), (2, 0), (3, 1), (3, 2))
"""Neighbor pairs within a 2×2 cell (positions 0 1 / 2 3), the official ``idx_pair``."""


def pair_indices(batch: int, height: int, width: int, device: torch.device | None = None) -> Tensor:
    """A random pair id in ``[0, 8)`` per 2×2 cell: ``[B, H // 2, W // 2]`` (``generate_mask_pair``'s draw)."""
    return torch.randint(0, len(_PAIRS), (batch, height // 2, width // 2), device=device)


def subsample(image: Tensor, pairs: Tensor) -> tuple[Tensor, Tensor]:
    """Neighbor2Neighbor's two sub-images: per 2×2 cell, the pixels of the cell's pair (``generate_subimages``).

    Args:
        image: ``[B, C, H, W]``; an odd last row or column is dropped.
        pairs: ``[B, H // 2, W // 2]`` pair ids from ``pair_indices``.

    Returns:
        Two ``[B, C, H // 2, W // 2]`` images.
    """
    b, c, h, w = image.shape
    h2, w2 = h // 2, w // 2
    cells = image[..., :h2 * 2, :w2 * 2].reshape(b, c, h2, 2, w2, 2).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h2, w2, 4)
    table = torch.tensor(_PAIRS, device=image.device)[pairs]  # [B, h2, w2, 2]
    out = []
    for k in (0, 1):
        idx = table[..., k].unsqueeze(1).unsqueeze(-1).expand(b, c, h2, w2, 1)
        out.append(cells.gather(-1, idx).squeeze(-1))
    return out[0], out[1]


# --- Losses ---

class ColorAngleLoss(nn.Module):
    """Mean angle in degrees between each pixel's RGB vector in ``enhanced`` and in ``image`` (``L_color_angle``).

    Vectors are normalized with ``F.normalize`` (eps 1e-12); the cosine is clamped to ``±0.999999`` before
    ``acos``, as in the official code. One value per sample, then ``reduction``.
    """

    clip = 0.999999

    def __init__(self, reduction: Reduction = "mean") -> None:
        super().__init__()
        check_reduction(reduction)
        self.reduction = reduction

    def forward(self, image: Tensor, enhanced: Tensor) -> Tensor:
        dot   = (F.normalize(image, dim=1) * F.normalize(enhanced, dim=1)).sum(dim=1)
        angle = torch.acos(dot.clamp(-self.clip, self.clip)) * (180 / math.pi)
        return reduce_loss(angle.flatten(1).mean(dim=1), self.reduction)


class ZeroLEINRLoss(nn.Module):
    """The three Zero-LEINR objectives (official ``train.py``): one per optimizer.

    - Branch 1 (``branch_1``): Zero-DCE's loss, ``200·tv + spatial + 5·color + 10·exposure``.
    - Branch 2 (``branch_2``): ``200·tv + spatial + 10·exposure + 0.5·angle`` (``ColorAngleLoss`` to the input).
    - Denoiser (``denoise``): ``rec_weight·mean((f(s₁) − s₂)²) + reg_weight·λ·mean((f(s₁) − s₂ − (g₁ − g₂))²)``,
      with sub-images ``s₁, s₂`` of the fused image, ``g₁, g₂`` the same sub-images of its denoised copy (no
      gradient) and ``λ = epoch / epochs · increase_ratio``.

    ``noise`` is the training-noise ``λ`` range (``add_poisson_noise``); ``None`` trains on clean inputs.

    Args:
        tv_weight, exposure_weight, color_weight, angle_weight: Stage-1 weights (200, 10, 5, 0.5).
        patch_size, exposure: Exposure loss patch and target (16, 0.6).
        increase_ratio: Final regularizer weight (2).
        rec_weight, reg_weight: ``Lambda1``, ``Lambda2`` (1, 1).
        noise: ``λ`` range of the Poisson noise added to training inputs.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` (per-sample ``[B]``).
    """

    def __init__(
        self,
        tv_weight      : float = 200.0,
        exposure_weight: float = 10.0,
        color_weight   : float = 5.0,
        angle_weight   : float = 0.5,
        patch_size     : int   = 16,
        exposure       : float = 0.6,
        increase_ratio : float = 2.0,
        rec_weight     : float = 1.0,
        reg_weight     : float = 1.0,
        noise          : tuple[float, float] | None = (5.0, 50.0),
        reduction      : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        self.reduction = reduction
        self.weights   = {"spatial": 1.0, "exposure": exposure_weight, "angle": angle_weight, "smoothness": tv_weight}
        self.increase_ratio, self.rec_weight, self.reg_weight = increase_ratio, rec_weight, reg_weight
        self.noise      = (float(noise[0]), float(noise[1])) if noise is not None else None
        self.branch_1   = ZeroDCELoss(1.0, exposure_weight, color_weight, tv_weight, patch_size, exposure, reduction)
        self.spatial    = SpatialConsistencyLoss(reduction="none")
        self.exposure   = ExposureControlLoss(patch_size, exposure, reduction="none")
        self.angle      = ColorAngleLoss(reduction="none")
        self.smoothness = IlluminationSmoothnessLoss(reduction="none")

    def branch_2(self, enhanced: Tensor, curve: Tensor, image: Tensor) -> dict[str, Tensor]:
        """Branch 2's weighted terms (reduced); they sum to its loss."""
        raw = {
            "spatial"   : self.spatial(enhanced, image),
            "exposure"  : self.exposure(enhanced),
            "angle"     : self.angle(image, enhanced),
            "smoothness": self.smoothness(curve),
        }
        return {k: reduce_loss(self.weights[k] * v, self.reduction) for k, v in raw.items()}

    def denoise(self, output: Tensor, target: Tensor, exp_diff: Tensor, progress: float) -> dict[str, Tensor]:
        """Denoiser terms: ``rec`` and ``reg`` (weighted, reduced), for ``progress = epoch / epochs``."""
        diff = output - target
        rec  = (diff ** 2).flatten(1).mean(dim=1)
        reg  = ((diff - exp_diff) ** 2).flatten(1).mean(dim=1)
        lam  = progress * self.increase_ratio
        return {
            "rec": reduce_loss(self.rec_weight * rec, self.reduction),
            "reg": reduce_loss(self.reg_weight * lam * reg, self.reduction),
        }

    def forward(self, *args: Any) -> Tensor:
        raise TypeError("ZeroLEINRLoss has one objective per optimizer: use branch_1, branch_2 or denoise")


# --- Training recipe ---

def _noisy(loss: ZeroLEINRLoss, batch: dict[str, Any]) -> Tensor:
    """The batch's noisy input, drawn once and shared by the step's three updates (the batch dict is shared)."""
    if "noisy" not in batch:
        image = batch["image"]
        batch["noisy"] = add_poisson_noise(image, loss.noise) if loss.noise is not None else image
    noisy: Tensor = batch["noisy"]
    return noisy


def _step_b1(model: nn.Module, loss: nn.Module, batch: dict[str, Any]) -> StepOutput:
    assert isinstance(model, ZeroLEINR) and isinstance(loss, ZeroLEINRLoss)
    noisy = _noisy(loss, batch)
    out   = model.enh_b1(noisy)
    terms = loss.branch_1.terms(out["enhanced"], out["curve"], noisy)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


def _step_b2(model: nn.Module, loss: nn.Module, batch: dict[str, Any]) -> StepOutput:
    assert isinstance(model, ZeroLEINR) and isinstance(loss, ZeroLEINRLoss)
    noisy = _noisy(loss, batch)
    out   = model.enh_b2(noisy)
    terms = loss.branch_2(out["enhanced"], out["curve"], noisy)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


def _step_denoise(model: nn.Module, loss: nn.Module, batch: dict[str, Any]) -> StepOutput:
    assert isinstance(model, ZeroLEINR) and isinstance(loss, ZeroLEINRLoss)
    noisy = _noisy(loss, batch)
    if any(s % (2 * model.pad_multiple) for s in noisy.shape[-2:]):
        raise ValueError(f"Zero-LEINR's denoiser trains on half-size sub-images: training images need sides that "
                         f"are multiples of {2 * model.pad_multiple}, got {tuple(noisy.shape[-2:])}")
    with torch.no_grad():
        fused    = model.enhance(noisy)  # the branches as just updated
        denoised = model.denoiser(fused)
    b, _, h, w = fused.shape
    pairs      = pair_indices(b, h, w, device=fused.device)
    sub1, sub2 = subsample(fused, pairs)
    den1, den2 = subsample(denoised, pairs)
    progress   = batch.get("epoch", 0) / batch.get("epochs", 1)
    terms      = loss.denoise(model.denoiser(sub1), sub2, den1 - den2, progress)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


ZERO_LEINR_RECIPE = TrainRecipe(
    loss       = ZeroLEINRLoss,
    step       = {"enh_b1": _step_b1, "enh_b2": _step_b2, "denoiser": _step_denoise},
    optimizers = {"enh_b1": ("enh_b1",), "enh_b2": ("enh_b2",), "denoiser": ("denoiser",)},
    schedule   = lambda step: ("enh_b1", "enh_b2", "denoiser"),
    defaults   = {
        "data": "sice_me", "split": "train", "resize": [256, 256], "batch_size": 16, "epochs": 100,
        "optimizer": {"name": "adam", "lr": 6e-4, "weight_decay": 1e-5}, "grad_clip": 0.1,
        "per_optimizer": {"denoiser": {
            "optimizer": {"lr": 1e-4, "weight_decay": 0.0},
            "scheduler": {"name": "multistep", "milestones": [19, 39, 59, 79], "gamma": 0.5},
            "grad_clip": None,
        }},
    },
    source     = "nycu-acm/Zero-LEINR train.py (22756bf): per batch, Poisson noise (poisson5_50), then branch 1, "
                 "branch 2 (Adam 6e-4, weight decay 1e-5, clip 0.1) and the denoiser on the updated branches' fused "
                 "output (Adam 1e-4, MultiStepLR 0.5 at epochs 20, 40, 60, 80 of 100); batch 16, 256×256 resize",
    notes      = ("the paper trains on 4,737 images of MIT-Adobe FiveK, LOL and SICE Part 1 (the script's "
                  "fivek_zerodce_lol folder, not released); mon has no FiveK, so the default is SICE-ME (Part 1). "
                  "The paper gives Adam 6e-5; the script's 6e-4 is kept. Resizing is torchvision bicubic + antialias "
                  "(official: PIL bilinear). The denoiser's milestones follow epochs=100 (official: scaled with "
                  "num_epochs). This recipe (2026-12-04, epoch 100): lol_v1 PSNR 18.10 / SSIM 0.801 (paper 18.02 / "
                  "0.78); sice_under, tiled, 14.47 / 0.565 (paper 17.48 / 0.61; released Zero-DCE 17.56 here). Its "
                  "lowest total loss (epoch 74) is not the best model: the denoiser's regularizer grows with the "
                  "epoch"),
)
"""Official Zero-LEINR training: three Adam optimizers updated in turn on each batch, 100 epochs, batch 16, 256×256."""
