"""SCE: sparse dual control curves, turned into lookup tables and applied by color-spatial interpolation.

A small network (29.5k parameters) sees a 128 × 128 copy of the image and outputs 16 × 16 groups of
curve parameters, ``n = 4`` pairs per group. Each pair drives the dual control curve

    ``T(x) = x·Q(x; a_b) + (1 − x)·Q(x; a_d)``,  ``Q(x; a) = x + a·x(1 − x)``,

applied ``n`` times: ``a_d`` acts mostly on dark values, ``a_b`` on bright ones (the paper's ``α1`` and
``α2``). Each group's curve is tabulated for the 256 input levels (a LUT), and each full-resolution pixel
mixes the four surrounding LUTs with bilinear weights refined by color similarity to each LUT's cell
(color-spatial interpolation, CSI), so the per-pixel cost is a few lookups.

Training (as the official ``train.py``) applies the curves densely instead: the parameters are upsampled
bilinearly to the image and the curve is iterated per pixel, which makes the output differentiable. Eval
mode uses the LUTs with ``interpolation="csi"`` (the paper's), ``"bilinear"`` (its ablation), or
``"dense"`` (the training path).

Official code: ``inference.ipynb`` (network as its ``Model``, LUTs as its ``gen_lut``, CSI as its Triton
``multi_lut_kernel``) and a ``train.py`` that "differs from our original training code" (its network has
another layout and outputs 32 × 32 groups). No weights are released; the default weights are an own run of
``SCE_RECIPE`` (``SCE_Weights``).

Differences from the official code:

- CSI runs in PyTorch (gathers), not Triton. The notebook's own call goes through an unreleased
  ``my_interpolation``; it also has two Triton versions of the kernel. The last one (color term with ``log2``)
  multiplies its 1-D ``u`` and ``v`` without broadcasting them, so its spatial weights are wrong away from a
  block's diagonal; both overwrite their spatial weights inside the batch loop, so only the first image of a
  batch is right. ``csi`` does the intended computation, with the last kernel's ``log2``; with ``log=torch.log``
  and one image per call it gives the earlier kernel's values (``tests/models/lle/sce_reference.py``, CUDA
  only). The kernels weight each corner by ``log(|Δr·Δg·Δb| + 2)`` of the three *other* corners (the paper's
  equation writes ``log(|…| + 1)`` of the corner itself, which would favor dissimilar colors).
- The image is quantized to 8 bits as ``round(255·x)`` (the notebook reads 8-bit files); the output is
  ``CSI / 255`` without the notebook's truncation to ``uint8`` when saving.
- ``global_curve`` (the paper's SCEglobal, "with global pooling") averages the last convolution's output
  over space before ``tanh``: the paper doesn't say where it pools.

Training follows the paper where ``train.py`` disagrees (see ``SCE_RECIPE``); the loss forms the paper
leaves open come from ``train.py``: the histogram smoothness term ``1/T'(y)`` on the channel mean ``y`` of
each iterate, and the LUT smoothness as squared differences between neighboring cells' LUTs.

Published numbers (its Table I, NIQE / UNIQUE over NPE, LIME, MEF, DICM, VV): 3.48 / 0.93; Table II
(PSNR / SSIM): UHD-LOL 19.531 / 0.883, UHD-LL 18.546 / 0.677 (SCEglobal 21.304 / 0.934, 20.244 / 0.715).

Results (2026-12-07, ``SCE_Weights.SICE``: ``SCE_RECIPE``, 27 epochs, the last kept): on UHD-LL test (150, native
4K, 8-bit outputs) PSNR / RGB SSIM 18.81 / 0.570 (luma SSIM 0.594) against the paper's 18.546 / 0.677. PSNR
reproduces, SSIM doesn't; the paper doesn't say how it computes SSIM. The outputs are slightly brighter than the
targets. UHD-LOL is not in mon.

Examples:
    >>> import torch
    >>> model = SCE().eval()
    >>> out = model(torch.rand(1, 3, 96, 160))
    >>> out["enhanced"].shape, out["params"].shape, out["lut"].shape
    (torch.Size([1, 3, 96, 160]), torch.Size([1, 8, 16, 16]), torch.Size([1, 256, 16, 16]))

References:
    - Wu et al., "Sparse Curve Estimation for Real-Time Low-Light Ultra-High-Definition Image Enhancement",
      TCSVT 2026. https://doi.org/10.1109/TCSVT.2026.3671800
    - https://github.com/cgwu1999/SCE (no license file; ``inference.ipynb``, ``train.py``, 273df11)
"""

__all__ = [
    "SCE",
    "SCELoss",
    "SCE_RECIPE",
    "SCE_Weights",
    "csi",
    "dense_curve",
    "dual_curve",
    "make_luts",
]

from collections.abc import Callable
from typing import ClassVar, Literal, get_args

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.losses.zero_reference import ExposureControlLoss
from mon.nn.training import StepOutput, TrainRecipe

Interpolation = Literal["csi", "bilinear", "dense"]


# --- Curves ---

def dual_curve(x: Tensor, a_bright: Tensor, a_dark: Tensor) -> Tensor:
    """One dual control step: ``x·Q(x; a_b) + (1 − x)·Q(x; a_d)``, ``Q(x; a) = x + a·x(1 − x)``."""
    return x * (x + a_bright * x * (1 - x)) + (1 - x) * (x + a_dark * x * (1 - x))


def _slope(y: Tensor, a_bright: Tensor, a_dark: Tensor) -> Tensor:
    """``T'(y)`` of ``dual_curve``."""
    return 1 + 2 * a_bright * y - 3 * a_bright * y * y + a_dark - 4 * a_dark * y + 3 * a_dark * y * y


def _pairs(params: Tensor) -> list[tuple[Tensor, Tensor]]:
    """``[B, 2n, …]`` → ``n`` pairs ``(a_bright, a_dark)``: channels ``2t`` and ``2t + 1``."""
    return [(params[:, 2 * t:2 * t + 1], params[:, 2 * t + 1:2 * t + 2]) for t in range(params.shape[1] // 2)]


def dense_curve(image: Tensor, params: Tensor, with_his: bool = False) -> tuple[Tensor, Tensor | None]:
    """Iterate the curves per pixel (the training path): ``params`` ``[B, 2n, h, w]`` are upsampled bilinearly
    (``align_corners``) to the image. With ``with_his``, also the histogram smoothness term per sample: the sum
    over steps of the mean ``1/T'(y)``, ``y`` the channel mean of the step's input."""
    maps = F.interpolate(params, size=image.shape[-2:], mode="bilinear", align_corners=True)
    x, his = image.clamp(0, 1), image.new_zeros(image.shape[0]) if with_his else None
    for a_b, a_d in _pairs(maps):
        if his is not None:
            y = x.mean(1, keepdim=True)
            his = his + (1 / _slope(y, a_b, a_d)).flatten(1).mean(1)
        x = dual_curve(x, a_b, a_d)
    return x, his


def make_luts(params: Tensor) -> Tensor:
    """LUTs ``[B, 256, h, w]``: the curves of ``params`` ``[B, 2n, h, w]`` at ``v/255``, ``v = 0…255``."""
    lut = torch.arange(256, device=params.device, dtype=params.dtype).view(1, 256, 1, 1) / 255
    for a_b, a_d in _pairs(params):
        lut = dual_curve(lut, a_b, a_d)
    return lut


def csi(lut: Tensor, image: Tensor, color: Tensor | None, log: Callable[[Tensor], Tensor] = torch.log2) -> Tensor:
    """Color-spatial interpolation (the official ``multi_lut_kernel``); bilinear without ``color``.

    Args:
        lut: ``[B, 256, h, w]`` tables, in the scale of the output (the official: ``0…255``).
        image: ``[B, 3, H, W]`` 8-bit levels (integer-valued, any dtype).
        color: ``[B, 3, h, w]`` color of each LUT's cell (8-bit levels), or ``None``.
        log: The color term's logarithm: ``torch.log2`` (the last kernel) or ``torch.log`` (the earlier one).

    Pixel ``(y, x)`` sits at ``(y·(h − 1)/H, x·(w − 1)/W)`` on the LUT grid; its corner weights are bilinear.
    With ``color`` each corner's weight is multiplied by ``log2(|Δr·Δg·Δb| + 2)`` of the three *other* corners
    (``Δ``: pixel minus cell color), plus ``1e-3``, then normalized.
    """
    b, _, h, w = lut.shape
    H, W = image.shape[-2:]
    dev = lut.device
    xs, ys = torch.arange(W, device=dev) * (w - 1), torch.arange(H, device=dev) * (h - 1)
    lx, ly = xs // W, ys // H
    u = ((xs % W).to(lut.dtype) / W).view(1, 1, 1, W)
    v = ((ys % H).to(lut.dtype) / H).view(1, 1, H, 1)
    spatial = {(0, 0): (1 - u) * (1 - v), (0, 1): u * (1 - v), (1, 0): (1 - u) * v, (1, 1): u * v}
    level = image.long().clamp(0, 255)                                  # [B, 3, H, W]
    flat_lut = lut.reshape(b, -1)
    pix = image.to(lut.dtype)
    values, dist = {}, {}
    for (dy, dx) in spatial:
        cell = ((ly + dy).view(H, 1) * w + (lx + dx).view(1, W)).view(1, 1, H, W)      # [1, 1, H, W]
        index = (level * (h * w) + cell).flatten(1)
        values[dy, dx] = flat_lut.gather(1, index).view(b, 3, H, W)
        if color is not None:
            c = color.to(lut.dtype).reshape(b, 3, -1).gather(2, cell.flatten().expand(b, 3, -1)).view(b, 3, H, W)
            dist[dy, dx] = log((pix - c).abs().prod(1, keepdim=True) + 2)
    if color is None:
        return sum(spatial[k] * values[k] for k in spatial)  # type: ignore[return-value]
    keys = list(spatial)
    weights = {}
    for k in keys:
        others = [dist[o] for o in keys if o != k]
        weights[k] = spatial[k] * others[0] * others[1] * others[2] + 1e-3
    total = sum(weights.values())
    return sum(weights[k] / total * values[k] for k in keys)  # type: ignore[return-value]


# --- Model ---

class _CA(nn.Module):
    """Simplified channel attention: ``x · σ(conv1x1(avgpool(x)))``."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.p     = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(self.conv1(self.p(x)))


class SCE_Weights(WeightsEnum):
    """SCE weights (none are released; the owner's own run)."""

    SICE = Weights(
        path   = "lle/sce/sce_sice_epoch27.pt",
        name   = "SCE, own run of SCE_RECIPE (SICE Part 1, 256 crops, 27 epochs), epoch 27",
        sha256 = "926c15d3d710ff59b062bc5394785f10e8e3ee5b54775e04518d8c46db2e8ad9",
        meta   = {"source": "runs/train/sce/sice_train/2026-12-07_040328_paper/last.ckpt, model (mon 0d50ed8)",
                  "train": "sice",
                  "eval": {"uhd_ll": {"psnr": 18.81, "ssim": 0.570}}},
    )
    DEFAULT = SICE


class SCE(nn.Module):
    """SCE network, LUTs and interpolation.

    Args:
        num_iters: Curve steps ``n`` (4); the network outputs ``2n`` channels.
        size: Side the input is resized to for the network (128, nearest); the parameter grid is ``size / 8``.
        interpolation: Eval-mode path: ``"csi"``, ``"bilinear"`` (LUTs without color), or ``"dense"`` (per-pixel
            curves as in training). Training mode is always dense.
        quantize: Store the LUTs as 8-bit values (the notebook's ``(lut * 255).to(uint8)``, truncating).
        global_curve: SCEglobal: one parameter group for the whole image (pooled before ``tanh``).

    Shapes:
        ``forward(image [B, 3, H, W] in [0, 1])`` → ``{"enhanced": [B, 3, H, W], "params": [B, 2n, h, w]}`` with
        ``h = w = size/8`` (``1`` with ``global_curve``), plus ``"lut": [B, 256, h, w]`` (in ``[0, 1]``) in eval
        mode outside ``"dense"``.
    """

    weights_enum: ClassVar[type[WeightsEnum]] = SCE_Weights

    def __init__(
        self,
        num_iters    : int           = 4,
        size         : int           = 128,
        interpolation: Interpolation = "csi",
        quantize     : bool          = True,
        global_curve : bool          = False,
    ) -> None:
        super().__init__()
        if interpolation not in get_args(Interpolation):
            raise ValueError(f"interpolation must be one of {get_args(Interpolation)}, got {interpolation!r}")
        if num_iters < 1 or size < 8 or size % 8:
            raise ValueError(f"need num_iters >= 1 and size a multiple of 8, got {num_iters}, {size}")
        self.num_iters, self.size, self.interpolation = num_iters, size, interpolation
        self.quantize, self.global_curve = quantize, global_curve
        pad = {"padding_mode": "reflect"}
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1, **pad), nn.ReLU(True), _CA(16),             # type: ignore[arg-type]
            nn.Conv2d(16, 32, 3, 2, 1, **pad), nn.ReLU(True), _CA(32),            # type: ignore[arg-type]
            nn.Conv2d(32, 64, 3, 2, 1, **pad), nn.ReLU(True),                     # type: ignore[arg-type]
            nn.Conv2d(64, 2 * num_iters, 3, 1, 1, **pad),                         # type: ignore[arg-type]
        )

    def extra_repr(self) -> str:
        return (f"num_iters={self.num_iters}, size={self.size}, interpolation={self.interpolation!r}, "
                f"quantize={self.quantize}, global_curve={self.global_curve}")

    def estimate(self, image: Tensor) -> Tensor:
        """Curve parameters ``[B, 2n, size/8, size/8]`` (``[B, 2n, 1, 1]`` with ``global_curve``) in ``[−1, 1]``."""
        x = self.net(F.interpolate(image, size=(self.size, self.size)))
        if self.global_curve:
            x = x.mean((2, 3), keepdim=True)
        return torch.tanh(x)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        params = self.estimate(image)
        if self.training or self.interpolation == "dense":
            return {"enhanced": dense_curve(image, params)[0], "params": params}
        lut = make_luts(params)
        if self.quantize:
            lut = (lut * 255).to(torch.uint8).to(lut.dtype) / 255
        level = (image.clamp(0, 1) * 255).round()
        color = F.interpolate(level, size=lut.shape[-2:]) if self.interpolation == "csi" else None
        return {"enhanced": csi(lut * 255, level, color) / 255, "params": params, "lut": lut}


# --- Loss ---

class SCELoss(nn.Module):
    """``λ_exp·L_exp + λ_tv·L_tv + λ_his·L_his`` (paper Eq. 9).

    - ``L_exp``: Zero-DCE's exposure control (``exposure_patch`` patches of the channel mean, squared distance to
      ``exposure_target``).
    - ``L_tv``: LUT smoothness: mean squared difference between horizontally neighboring cells' LUTs, plus
      vertically (``train.py``).
    - ``L_his``: histogram smoothness: per step, the mean ``1/T'(y)`` over pixels (``train.py``; paper Eq. 12).

    Args:
        exposure_weight, tv_weight, his_weight: ``λ`` (paper: 3, 300, 1).
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` (``[B]``).
    """

    def __init__(
        self,
        exposure_weight: float = 3.0,
        tv_weight      : float = 300.0,
        his_weight     : float = 1.0,
        exposure_patch : int   = 16,
        exposure_target: float = 0.6,
        reduction      : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        self.weights  = {"exposure": exposure_weight, "lut_tv": tv_weight, "his": his_weight}
        self.exposure = ExposureControlLoss(exposure_patch, exposure_target, reduction="none")
        self.reduction = reduction

    def terms(self, image: Tensor, params: Tensor) -> dict[str, Tensor]:
        """Weighted terms, reduced; recomputes the dense curves from ``image`` and ``params``."""
        enhanced, his = dense_curve(image, params, with_his=True)
        assert his is not None
        lut = make_luts(params)
        tv_w = lut.diff(dim=-1).pow(2).flatten(1).mean(1) if lut.shape[-1] > 1 else lut.new_zeros(lut.shape[0])
        tv_h = lut.diff(dim=-2).pow(2).flatten(1).mean(1) if lut.shape[-2] > 1 else lut.new_zeros(lut.shape[0])
        raw = {"exposure": self.exposure(enhanced), "lut_tv": tv_w + tv_h, "his": his}
        return {k: reduce_loss(self.weights[k] * v, self.reduction) for k, v in raw.items()}

    def forward(self, image: Tensor, params: Tensor) -> Tensor:
        return sum(self.terms(image, params).values())  # type: ignore[return-value]


# --- Training recipe ---

def _step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    assert isinstance(model, SCE) and isinstance(loss, SCELoss)
    image = batch["image"]
    terms = loss.terms(image, model.estimate(image))
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


SCE_RECIPE = TrainRecipe(
    loss     = SCELoss,
    step     = _step,
    defaults = {
        "data": "sice", "split": "train", "resize": None, "crop": 256, "batch_size": 16, "epochs": 27,
        "optimizer": {"name": "adam", "lr": 1e-4},
        "scheduler": {"name": "cosine", "eta_min": 1e-6},
    },
    source   = "the paper (Sec. IV-A); loss forms from cgwu1999/SCE train.py (273df11)",
    notes    = ("the paper: 360 SICE Part 1 sequences, 256 crops, Adam, batch 16, cosine 1e-4 → 1e-6 over 5000 "
                "iterations, loss weights 3/300/1; here 27 epochs of the 3,021 images (5,103 updates), annealed "
                "per epoch. train.py instead: RandomResizedCrop 512, brightness jitter and flips, AdamW, 20 epochs, "
                "an exposure term on the variance of 32×32 means, weights 5/200/1, another network layout. Own run "
                "(2026-12-07, ~285 s per epoch, RTX 3090): UHD-LL 18.81 / 0.570 at epoch 27 (paper 18.546 / 0.677), "
                "epoch 22 (lowest loss) 18.78 / 0.569"),
)
"""The paper's settings: Adam 1e-4 cosine to 1e-6, batch 16, 256 crops of SICE Part 1, about 5000 updates."""
