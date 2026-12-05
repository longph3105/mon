"""Self-DACE: low-light enhancement by adaptive adjustment curves, then a denoiser (two stages).

Stage I, ``light`` (Luminance-Net): a 7-layer CNN whose ``i``-th layer gives the parameters ``α_i``
(``tanh``, ``[-1, 1]``) and ``β_i`` (``0.5 + 0.5·sigmoid``, ``[0.5, 1]``) of the ``i``-th adaptive
adjustment curve ``x ← x + α·σ(10·(β − x − 0.1))·x·(β − x)/β`` (``adaptive_curve``), applied in turn to
the input; ``β`` bounds the range the curve lifts and the sigmoid suppresses values above it. Stage II,
``denoise``: a DnCNN-style network (19 convolutions, 64 features) adds ``tanh`` of its output to the
stage-I image. Both stages train without references (``SelfDACELoss``, ``SelfDACEDenoiseLoss``):
stage II freezes stage I, adds synthetic noise ``(1 − I)·N(0, σ)`` to the input and learns to map the
enhanced noisy image to the clean input enhanced by the same curves.

``SelfDACE`` holds both networks; ``denoise=False`` returns the stage-I image as ``enhanced`` (the
paper's "Ours*"). Training has two recipes, one per stage: ``stage1`` (the default, ``SELF_DACE_RECIPE``),
then ``stage2`` (``SELF_DACE_STAGE2_RECIPE``) from stage-I weights; the stage not trained stays fixed::

    mon train model=self_dace
    mon train model=self_dace recipe=stage2 weights=<stage-I run>/best.pt

Follows the official ``old_version`` code (the newer code in the same repository is Self-DACE++).
Differences from it:

- The released weights are two files (stage I, and stage II under ``"net"``); mon's is one file with
  the two state dicts under ``light.`` and ``denoise.`` (same tensors).
- The official ``light_net`` computes ``β_1`` with ``e_conv1_a`` (the ``α_1`` layer): ``e_conv1_b`` is
  never used. Kept, so the release and new training behave alike; its parameters stay in the state dict
  (they count in the paper's 0.068 M) and get no gradient.
- The curve's sigmoid is ``torch.sigmoid``; the official ``1 / (1 + exp(−…))`` matches it to float
  rounding.
- Stage II's synthetic noise comes from torch's seeded generator, not NumPy's; as in the official
  script, one ``σ`` and one noise image are drawn per batch and shared by its images.
- The SSIM term reproduces ``pytorch_msssim.ssim`` with its default ``data_range=255`` on ``[0, 1]``
  images, as the official script calls it: the constants are then 255² times too large for the data and
  the term is nearly constant. Kept for parity.

Differences between the paper and the official code (the code is followed): the paper trains at
512×512 with a constant learning rate of 1e-4 and draws ``σ ∈ [0.005, 0.01]``, and writes the curve's
sigmoid without the factor 10; the code trains at 256×256, stage I at 1e-5, with ``StepLR`` every
250 updates (``γ = 0.99``, both stages), and draws ``σ ∈ [0.001, 0.01]``.

``SelfDACE_Weights.SICE_PP_STANDARD`` is what the Self-DACE++ release ships as its Standard model
(``new_version/stage_2_denoising``): this architecture, with the Luminance-Net fine-tuned through the frozen
denoiser (``litEpoch10.pth``) and Self-DACE's denoiser file, run without the ``tanh`` (that code's
``denoise_net``; set by the weights). On LOL-v1 ``eval15`` it gives PSNR 19.42 / RGB SSIM 0.781 (the
Self-DACE++ paper's Standard: 19.69 / 0.78, with Self-DACE++ curves, which the release doesn't include).
The curve methods of Self-DACE++ itself are ``mon.models.lle.self_dace_pp``.

Published numbers (its Table 3, LOL test): PSNR 19.15 / SSIM 0.78 (both stages), 18.50 / 0.58 (stage I);
cost for 1200×900: 0.699 M parameters and 754.272 GFLOPs (stage I: 0.068 M, 73.716 G). The release reproduces
them on LOL-v1 ``eval15`` (8-bit outputs, 2026-12-03): PSNR 19.15 / RGB SSIM 0.778, and 18.50 / 0.582 with
``denoise=False`` (luma SSIM, mon's default: 0.838 / 0.697).

Results of a retrain with both official recipes on mon's ``sice`` train (2026-12-04, ``SICE_RETRAIN``), on
LOL-v1 ``eval15`` (8-bit outputs, luma SSIM): stage I 16.90 / 0.714 (release 18.50 / 0.697; its outputs are
darker, mean 87 against 99 of 255), both stages 16.90 / 0.714 (release 19.15 / 0.838). Not reproduced. Stage II
learned a near-identity denoiser: it changes the stage-I image by 0.05 of 255 on average, the release's by 6.8.
Likely why: with ``σ ≤ 0.01`` and the near-constant SSIM term (above), the official stage II leaves the
denoiser little to learn, so the release was probably trained otherwise; not checked.

Examples:
    >>> import torch
    >>> model = SelfDACE().eval()
    >>> out = model(torch.rand(1, 3, 32, 48))
    >>> sorted(out), out["alpha"].shape
    (['alpha', 'beta', 'enhanced', 'light'], torch.Size([1, 21, 32, 48]))
    >>> from mon.models.registry import load
    >>> model = load("self_dace", denoise=False)  # stage I only; needs DATA_DIR  # doctest: +SKIP

References:
    - Wen et al., "Self-Reference Deep Adaptive Curve Estimation for Low-Light Image Enhancement",
      2023. https://arxiv.org/abs/2308.08197
    - https://github.com/John-Wendell/Self-DACE (MIT; ``codes_SelfDACE/old_version``: ``stage1/model.py``,
      ``stage1/Myloss.py``, ``stage1/train_1stage.py``, ``stage2/model.py``, ``stage2/Myloss.py``,
      ``stage2/train_2stage.py``)
"""

__all__ = [
    "SELF_DACE_RECIPE",
    "SELF_DACE_STAGE2_RECIPE",
    "SelfDACE",
    "SelfDACEDenoiseLoss",
    "SelfDACELoss",
    "SelfDACE_Weights",
    "adaptive_curve",
    "add_training_noise",
]

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.training import StepOutput, TrainRecipe

_REPO    = "https://github.com/John-Wendell/Self-DACE/blob/ec0c033/codes_SelfDACE/old_version/"
_REPO_PP = "https://github.com/John-Wendell/Self-DACE/blob/ec0c033/codes_SelfDACE/new_version/"
_EPS  = 1e-4  # the official code's 0.0001 in every chromaticity


# --- Weights ---

class SelfDACE_Weights(WeightsEnum):
    """Released Self-DACE weights (both stages)."""

    SICE = Weights(
        path   = "lle/self_dace/self_dace_sice.pt",
        name   = "Self-DACE, official release (SICE Part 1)",
        sha256 = "c8b1b0f84437fb96b1b0208a9f5a23c56ced6f99d5818e59053744288427aa50",
        meta   = {"source": f"official stage1/snapshots_light/pre_train_1.pth (light.) and "
                            f"stage2/snapshots_denoise/pre_train_2.pth ['net'] (denoise.), {_REPO}; same tensors",
                  "source_sha256": {
                      "pre_train_1.pth": "a8d80d25ac3e0793c79e599f73dc3aa110b43a47a88757cdc66ccf2b6d012488",
                      "pre_train_2.pth": "960c4802ff055e6adce9c33351cd4d78571c53535bdb79a62480e3d873af0ae6",
                  },
                  "train": "sice"},
    )
    SICE_PP_STANDARD = Weights(
        path   = "lle/self_dace/self_dace_pp_standard_sice.pt",
        name   = "Self-DACE++ Standard as released: Self-DACE's Luminance-Net fine-tuned, Self-DACE's denoiser",
        sha256 = "769d53d1c12da11451d8085808abd6003f8a59806884d62b9d1dc463661eb7f1",
        meta   = {"source": f"official new_version/stage_2_denoising/snapshots_denoise/litEpoch10.pth ['net'] "
                            f"(light.) and pre_train_2.pth ['net'] (denoise.; the same file as SICE's), "
                            f"{_REPO_PP}; same tensors",
                  "source_sha256": {
                      "litEpoch10.pth" : "b28c7456b7b889df7d59f2e697063a7295e6751c67dc2679d32ff06de4fcd190",
                      "pre_train_2.pth": "960c4802ff055e6adce9c33351cd4d78571c53535bdb79a62480e3d873af0ae6",
                  },
                  "model_args": {"denoise_tanh": False}, "train": "sice"},
    )
    SICE_RETRAIN = Weights(
        path   = "lle/self_dace/self_dace_sice_retrain.pt",
        name   = "Self-DACE, retrained in mon with the official recipes (SICE Part 1)",
        sha256 = "c596f7fd6048520c32d442c4d4c6f841412ae6c7c858ca6f09919e4c8d6dd9b2",
        meta   = {"source": "mon stage1 (500 epochs, best 468) then stage2 (1000 epochs, best 707), 2026-12-04",
                  "train": "sice",
                  "eval": {"lol_v1_test": {"psnr": 16.90, "ssim": 0.714}}},
    )
    DEFAULT = SICE


# --- Curves ---

def adaptive_curve(image: Tensor, alpha: Tensor, beta: Tensor, channels: int = 3) -> Tensor:
    """Apply the adaptive adjustment curves ``x ← x + α·σ(10·(β − x − 0.1))·x·(β − x)/β`` in order.

    Args:
        image: ``[B, C, H, W]``.
        alpha: ``[B, C·n, H, W]``, curve ``i`` in channels ``C·i … C·i + C − 1``; values in ``[-1, 1]``.
        beta: Same shape as ``alpha``; values in ``[0.5, 1]``.
        channels: ``C``.

    Returns:
        The image after the ``n`` curves.
    """
    x = image
    for a, b in zip(torch.split(alpha, channels, 1), torch.split(beta, channels, 1), strict=True):
        x = x + a * torch.sigmoid(10 * (b - x - 0.1)) * x * (b - x) / b
    return x


# --- Networks ---

class _LightNet(nn.Module):
    """Luminance-Net (official ``light_net``): layer ``i`` gives ``α_i`` and ``β_i``."""

    def __init__(self, channels: int = 3, hidden_dim: int = 32, num_layers: int = 7) -> None:
        super().__init__()
        self.channels   = channels
        self.num_layers = num_layers
        for i in range(1, num_layers + 1):
            setattr(self, f"e_conv{i}", nn.Conv2d(channels if i == 1 else hidden_dim, hidden_dim, 3, 1, 1))
            setattr(self, f"e_conv{i}_a", nn.Conv2d(hidden_dim, channels, 3, 1, 1))
            setattr(self, f"e_conv{i}_b", nn.Conv2d(hidden_dim, channels, 3, 1, 1))
        for m in self.modules():  # official _initialize_weights; biases keep PyTorch's default
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        alphas, betas, x = [], [], image
        for i in range(1, self.num_layers + 1):
            x = F.relu(getattr(self, f"e_conv{i}")(x))
            alphas.append(torch.tanh(getattr(self, f"e_conv{i}_a")(x)))
            b_layer = getattr(self, "e_conv1_a" if i == 1 else f"e_conv{i}_b")  # official: β_1 from e_conv1_a
            betas.append(torch.sigmoid(b_layer(x)) * 0.5 + 0.5)
        alpha, beta = torch.cat(alphas, 1), torch.cat(betas, 1)
        return adaptive_curve(image, alpha, beta, self.channels), alpha, beta


class _DenoiseNet(nn.Module):
    """Denoising-Net (official stage-2 ``denoise_net``): DnCNN body, ``x + tanh(body(x))`` (``x + body(x)`` without
    ``tanh``, as Self-DACE++'s copy); PyTorch's default init."""

    def __init__(self, channels: int = 3, features: int = 64, num_layers: int = 19, tanh: bool = True) -> None:
        super().__init__()
        self.tanh = tanh
        layers: list[nn.Module] = [nn.Sequential(nn.Conv2d(channels, features, 3, 1, 1), nn.ReLU(inplace=True))]
        layers += [nn.Sequential(nn.Conv2d(features, features, 3, 1, 1), nn.ReLU(inplace=True))
                   for _ in range(num_layers - 2)]
        layers.append(nn.Conv2d(features, channels, 3, 1, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.layers(x)
        return x + (torch.tanh(residual) if self.tanh else residual)


class SelfDACE(nn.Module):
    """Self-DACE: Luminance-Net curves (stage I), then Denoising-Net (stage II).

    Args:
        channels: Image channels.
        hidden_dim: Luminance-Net features (32 in the paper).
        num_curves: Luminance-Net layers, one curve each (7 in the paper).
        denoise_features: Denoising-Net features (64).
        denoise_layers: Denoising-Net convolutions (19).
        denoise: Run stage II; ``False`` returns the stage-I image as ``enhanced``.
        denoise_tanh: ``tanh`` on the denoiser's residual (Self-DACE); Self-DACE++'s code drops it
            (``SICE_PP_STANDARD`` sets ``False``).

    Shapes:
        ``forward(image [B, C, H, W] in [0, 1])`` → ``{"enhanced": [B, C, H, W], "light": [B, C, H, W],
        "alpha": [B, C·num_curves, H, W], "beta": [B, C·num_curves, H, W]}``; any ``H, W``. ``light`` is
        the stage-I image, ``alpha``/``beta`` its curve parameters. Not clamped (as the official code).
    """

    weights_enum: ClassVar[type[WeightsEnum]] = SelfDACE_Weights

    def __init__(
        self,
        channels        : int  = 3,
        hidden_dim      : int  = 32,
        num_curves      : int  = 7,
        denoise_features: int  = 64,
        denoise_layers  : int  = 19,
        denoise         : bool = True,
        denoise_tanh    : bool = True,
    ) -> None:
        super().__init__()
        self.channels   = channels
        self.use_denoise = denoise
        self.light   = _LightNet(channels, hidden_dim, num_curves)
        self.denoise = _DenoiseNet(channels, denoise_features, denoise_layers, denoise_tanh)

    def extra_repr(self) -> str:
        return f"denoise={self.use_denoise}, denoise_tanh={self.denoise.tanh}"

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        light, alpha, beta = self.light(image)
        enhanced = self.denoise(light) if self.use_denoise else light
        return {"enhanced": enhanced, "light": light, "alpha": alpha, "beta": beta}


# --- Losses ---

def _chromaticity(rgb: Tensor, eps: float = _EPS) -> Tensor:
    """``c / (r + g + b + eps)`` per channel (the paper's estimation factor)."""
    return rgb / (rgb.sum(1, keepdim=True) + eps)


def _tv(x: Tensor) -> Tensor:
    """Official ``L_SMO`` per sample: ``2·(Σ(∂_h x)²/count_h + Σ(∂_w x)²/count_w)`` (channels summed)."""
    h, w = x.shape[-2:]
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).flatten(1).sum(1)
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).flatten(1).sum(1)
    return 2 * (dh / ((h - 1) * w) + dw / (h * (w - 1)))


def _tv_mean(x: Tensor) -> Tensor:
    """Self-DACE++'s ``L_SMO`` per sample: ``mean((∂_h x)²) + mean((∂_w x)²)`` over channels and pixels."""
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).flatten(1).mean(1)
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).flatten(1).mean(1)
    return dh + dw


class SelfDACELoss(nn.Module):
    """Stage-I objective (official ``train_1stage.py``): exposure, curve smoothness, local and global color.

    ``loss = exposure_weight·exposure + alpha_tv_weight·TV(α) + beta_tv_weight·TV(β)
    + local_color_weight·local_color + global_color_weight·global_color``, where

    - exposure: ``(Σ_c mean_c(out) − E·3·(1 − ‖chroma(mean(in)) − ⅓‖))²`` over ``patch_size`` patches: the
      expected brightness is highest for gray input patches;
    - local color: ``‖chroma(pool₄(out)) − chroma(pool₄(in))‖²``, so each 4×4 region keeps its chromaticity;
    - global color: ``‖chroma(mean(out)) − ⅓‖²`` (gray world);
    - TV: the official ``L_SMO`` (``_tv``).

    Args:
        exposure_weight, alpha_tv_weight, beta_tv_weight, local_color_weight, global_color_weight: Weights.
        patch_size: Exposure patch size (4).
        exposure: Peak expected brightness ``E`` per channel (0.8).
        gray_eps, global_eps: ``ε`` in the chromaticity of the exposure target and of the global color term
            (``1e-4``; Self-DACE++'s code: ``1e-10``). The local color term keeps ``1e-4`` in both codes.
        tv: ``"sum"``: Self-DACE's ``L_SMO`` (channels summed); ``"mean"``: Self-DACE++'s, the mean of the
            squared differences over channels and pixels, per direction.
        reduction: ``"mean"`` (the official value), ``"sum"``, or ``"none"`` (``[B]``).
    """

    def __init__(
        self,
        exposure_weight    : float = 5.0,
        alpha_tv_weight    : float = 1000.0,
        beta_tv_weight     : float = 5000.0,
        local_color_weight : float = 1000.0,
        global_color_weight: float = 1500.0,
        patch_size         : int   = 4,
        exposure           : float = 0.8,
        gray_eps           : float = _EPS,
        global_eps         : float = _EPS,
        tv                 : str   = "sum",
        reduction          : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        if tv not in ("sum", "mean"):
            raise ValueError(f"tv must be 'sum' or 'mean', got {tv!r}")
        self.weights = {"exposure": exposure_weight, "alpha_tv": alpha_tv_weight, "beta_tv": beta_tv_weight,
                        "local_color": local_color_weight, "global_color": global_color_weight}
        self.gray_eps, self.global_eps, self.tv = gray_eps, global_eps, tv
        self.patch_size = patch_size
        self.exposure   = exposure
        self.reduction  = reduction

    def terms(self, enhanced: Tensor, alpha: Tensor, beta: Tensor, image: Tensor) -> dict[str, Tensor]:
        """Weighted per-term values (reduced by ``reduction``); they sum to ``forward``."""
        mean_in, mean_out = F.avg_pool2d(image, self.patch_size), F.avg_pool2d(enhanced, self.patch_size)
        gray = 3 * (1 - (_chromaticity(mean_in, self.gray_eps) - 1 / 3).pow(2).sum(1, keepdim=True).pow(0.5))
        exposure = (mean_out.sum(1, keepdim=True) - self.exposure * gray).pow(2).flatten(1).mean(1)
        local = (_chromaticity(F.avg_pool2d(enhanced, 4)) - _chromaticity(F.avg_pool2d(image, 4)))
        local_color  = local.pow(2).sum(1).flatten(1).mean(1)
        global_color = (_chromaticity(enhanced.mean((2, 3)), self.global_eps) - 1 / 3).pow(2).sum(1)
        tv = _tv if self.tv == "sum" else _tv_mean
        raw = {"exposure": exposure, "alpha_tv": tv(alpha), "beta_tv": tv(beta),
               "local_color": local_color, "global_color": global_color}
        return {k: reduce_loss(self.weights[k] * v, self.reduction) for k, v in raw.items()}

    def forward(self, enhanced: Tensor, alpha: Tensor, beta: Tensor, image: Tensor) -> Tensor:
        """Args: the stage-I image, its curve parameters, and the low-light input."""
        total: Tensor = sum(self.terms(enhanced, alpha, beta, image).values())  # type: ignore[assignment]
        return total


def _gaussian_1d(size: int, sigma: float) -> Tensor:
    r = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(r**2) / (2 * sigma**2))
    return g / g.sum()


def _ssim_msssim(x: Tensor, y: Tensor, data_range: float = 255.0, size: int = 11, sigma: float = 1.5) -> Tensor:
    """Per-image SSIM as ``pytorch_msssim.ssim`` (separable Gaussian, valid convolution, channel mean); ``[B]``."""
    c = x.shape[1]
    g = _gaussian_1d(size, sigma).to(x)

    def blur(t: Tensor) -> Tensor:
        t = F.conv2d(t, g.view(1, 1, size, 1).expand(c, 1, size, 1), groups=c)
        return F.conv2d(t, g.view(1, 1, 1, size).expand(c, 1, 1, size), groups=c)

    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mu_x, mu_y = blur(x), blur(y)
    var_x  = blur(x * x) - mu_x**2
    var_y  = blur(y * y) - mu_y**2
    cov_xy = blur(x * y) - mu_x * mu_y
    cs  = (2 * cov_xy + c2) / (var_x + var_y + c2)
    lum = (2 * mu_x * mu_y + c1) / (mu_x**2 + mu_y**2 + c1)
    return (lum * cs).flatten(2).mean(-1).mean(1)


class SelfDACEDenoiseLoss(nn.Module):
    """Stage-II objective (official ``train_2stage.py``).

    ``loss = ssim_weight·(1 − SSIM(out, ref)) + gradient_weight·TV(out − ref) + tv_weight·TV(out)``, with
    ``ref`` the clean input enhanced by the stage-I curves and ``TV`` the official ``L_SMO`` (``_tv``); the
    gradient term is the official ``L_gradient`` (``TV`` of the difference). SSIM: see the module docstring.

    Args:
        ssim_weight, gradient_weight, tv_weight: Weights (10, 40, 1).
        ssim_data_range: ``pytorch_msssim``'s ``data_range`` (official: its default, 255).
        reduction: ``"mean"`` (the official value), ``"sum"``, or ``"none"`` (``[B]``).
    """

    def __init__(
        self,
        ssim_weight    : float = 10.0,
        gradient_weight: float = 40.0,
        tv_weight      : float = 1.0,
        ssim_data_range: float = 255.0,
        reduction      : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        self.weights    = {"ssim": ssim_weight, "gradient": gradient_weight, "tv": tv_weight}
        self.data_range = ssim_data_range
        self.reduction  = reduction

    def terms(self, denoised: Tensor, reference: Tensor) -> dict[str, Tensor]:
        """Weighted per-term values (reduced by ``reduction``); they sum to ``forward``."""
        raw = {"ssim": 1 - _ssim_msssim(denoised, reference, self.data_range),
               "gradient": _tv(denoised - reference), "tv": _tv(denoised)}
        return {k: reduce_loss(self.weights[k] * v, self.reduction) for k, v in raw.items()}

    def forward(self, denoised: Tensor, reference: Tensor) -> Tensor:
        total: Tensor = sum(self.terms(denoised, reference).values())  # type: ignore[assignment]
        return total


# --- Training recipes ---

def add_training_noise(image: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Official stage-II noise: ``clip(I + (1 − I)·n, 0, 1)``, ``n ~ N(0, [σ, σ/2, σ])``, ``σ ~ U(0.001, 0.01)``.

    One ``σ`` and one noise image ``[C, H, W]`` per call, shared by every image of the batch (as the official
    script draws them). Stronger where the image is dark, weaker in green.
    """
    _, c, h, w = image.shape
    sigma = 0.009 * torch.rand((), generator=generator, device=image.device) + 0.001
    scale = torch.full((c, 1, 1), 1.0, device=image.device)
    scale[1] = 0.5
    noise = torch.randn((c, h, w), generator=generator, device=image.device) * sigma * scale
    return (image + (1 - image) * noise).clamp(0, 1)


def _stage1_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    assert isinstance(model, SelfDACE) and isinstance(loss, SelfDACELoss)
    image = batch["image"]
    light, alpha, beta = model.light(image)
    terms = loss.terms(light, alpha, beta, image)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss_light": total, **terms}


def _stage2_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    assert isinstance(model, SelfDACE) and isinstance(loss, SelfDACEDenoiseLoss)
    image = batch["image"]
    with torch.no_grad():  # stage I is fixed
        noisy, alpha, beta = model.light(add_training_noise(image))
        reference = adaptive_curve(image, alpha, beta, model.channels)  # the clean input, same curves
    terms = loss.terms(model.denoise(noisy), reference)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss_denoise": total, **terms}


def _needs_stage1_weights(model: nn.Module) -> None:
    raise ValueError("self_dace recipe=stage2 trains stage II on a trained stage I: pass weights=<stage-I best.pt> "
                     "(or weights=default for the release)")


_DEFAULTS = {"data": "sice", "split": "train", "resize": [256, 256], "batch_size": 8, "grad_clip": 0.1}
_NOTES = ("inputs are resized with torchvision bicubic + antialias; the official loader uses PIL ANTIALIAS "
          "(Lanczos). The official README asks for SICE Part 1 resized to 256 (the loader resizes anyway); mon's "
          "sice train is Part 1, all 3,021 exposures. The paper's settings differ (512×512, lr 1e-4, 200 / 50 "
          "epochs): see the module docstring")

SELF_DACE_RECIPE = TrainRecipe(
    loss       = SelfDACELoss,
    step       = _stage1_step,
    defaults   = _DEFAULTS | {
        "epochs": 500, "optimizer": {"name": "adam", "lr": 1e-5, "weight_decay": 1e-4},
        "scheduler": {"name": "step", "step_size": 250, "gamma": 0.99, "interval": "step"},
    },
    source     = "John-Wendell/Self-DACE codes_SelfDACE/old_version/stage1/train_1stage.py (ec0c033)",
    notes      = _NOTES + ". Retrain (2026-12-04): LOL-v1 16.90 / 0.714 (release stage I 18.50 / 0.697)",
    optimizers = {"light": ("light",)},
    schedule   = lambda step: "light",
)
"""Stage I: Adam 1e-5 (weight decay 1e-4), StepLR 0.99 every 250 updates, clip 0.1, batch 8, 500 epochs, 256×256."""

SELF_DACE_STAGE2_RECIPE = TrainRecipe(
    loss       = SelfDACEDenoiseLoss,
    step       = _stage2_step,
    init       = _needs_stage1_weights,
    defaults   = _DEFAULTS | {
        "epochs": 1000, "optimizer": {"name": "adam", "lr": 1e-4, "weight_decay": 1e-4},
        "scheduler": {"name": "step", "step_size": 250, "gamma": 0.99, "interval": "step"},
    },
    source     = "John-Wendell/Self-DACE codes_SelfDACE/old_version/stage2/train_2stage.py (ec0c033)",
    notes      = _NOTES + (". Noise from torch's generator instead of NumPy's. Retrain (2026-12-04): the denoiser "
                           "stays near identity, LOL-v1 16.90 / 0.714 as stage I alone (release 19.15 / 0.838)"),
    optimizers = {"denoise": ("denoise",)},
    schedule   = lambda step: "denoise",
)
"""Stage II on fixed stage-I weights: Adam 1e-4 (weight decay 1e-4), StepLR 0.99 every 250 updates, clip 0.1,
batch 8, 1000 epochs, 256×256."""
