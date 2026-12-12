"""UEC: unsupervised exposure correction toward the exposure of a reference image.

An exposure feature encoder (two strided convolutions, then the channel-wise standard deviation, mean, and
maximum: 96 values) describes the input and a reference image, both resized to height 256 with the input's
aspect ratio. A parameter predictor maps the two features (``tanh(fc3(·))``, 8 values each) to one scalar
``α`` per image, and the exposure corrector blends the input with a per-pixel nonlinear map ``h`` of it
(three 1×1 convolutions, LeakyReLU): ``x ← clamp(α·h(x) + (1 − α)·x, 0, 1)``. The model applies this three
times, recomputing ``α`` from the current image each time (``forward``; ``correct`` is one step).

Training needs no retouched targets: two exposures of one scene (``msec_pairs``), the restoration loss asks
the corrected first to equal the second (L2), and the monopoly loss asks that correcting the first toward the
darker of two exposures of another scene gives, pixel by pixel, no brighter an image than toward the brighter
one (``UECLoss``). At test time every input is corrected toward one fixed, well-exposed reference image:
upstream uses MSEC's training target ``a0001-jmac_DSC1459`` (Expert C), recorded in each weights' ``meta`` as
``reference`` and passed by ``mon predict`` (``reference=`` overrides it)::

    mon predict model=uec data=msec split=test
    mon train model=uec                 # UEC_RECIPE: the code as released (no TV loss, native size)
    mon train model=uec recipe=paper    # UEC_PAPER_RECIPE: the paper's code (TV loss, 448×448)

``forward(image)`` without a reference corrects the image toward itself (the cost is the same; for
benchmarks). Follows the official code (BeyondHeaven/uec_code). Differences from it:

- ``α`` is reshaped to ``[B, 1, 1, 1]`` before the blend; the official ``[B, 1]`` broadcasts against
  ``[B, C, H, W]`` only for batch size 1, the only size its scripts use.
- Training data: upstream reads ``INPUT_IMAGES`` and draws, per scene, two exposure indices ``i < j`` as
  ``i ~ U{0..3}, j ~ U{i+1..4}``, in random order, and another scene's pair the same way, darker first, with
  Python's ``random``; ``msec_pairs`` draws the same way with torch's generator.
- The paper recipe resizes with torchvision bicubic + antialias; the official loader uses PIL's bilinear
  ``Resize((448, 448))``.

The releases: the code at ``9578ef1`` (the paper's, with the TV loss) ships one file under both names
``exposure-errors`` and ``radiometry`` (``TV_MSEC``); from ``ee28a2f`` the TV loss is removed and the two
names hold two new files (``MSEC``, ``RADIOMETRY``). Upstream's README gives PSNR per EV on the Radiometry
Correction Dataset for both: removing TV is better from −2 to +1 EV, worse at +2 and +3.

With each released file, ``forward`` matches the official ``UECNetwork`` applied three times (outputs and every
``α``), and ``UECLoss``'s terms match ``UECModel.backward`` and ``TVLoss`` (``tests/models/lle/uec_reference.py``).

Published numbers (MSEC test, five experts averaged, 256×256, its Table 1a): PSNR 18.756 / SSIM 0.812;
LOL (485 training pairs, its Table 1b): 18.571 / 0.728. 19,388 parameters.

Measured (2026-12-08, MSEC test, 5,905 inputs, five experts averaged). Upstream's protocol (inputs and
reference resized to 256×256, outputs truncated to 8 bits, targets bicubic 256×256), PSNR / SSIM on luma / on
RGB: ``MSEC`` 18.82 / 0.870 / 0.840, ``TV_MSEC`` 19.30 / 0.881 / 0.849, ``RADIOMETRY`` 18.80 / 0.869 / 0.838.
At native size (``mon predict`` and ``mon evaluate``), PSNR / RGB SSIM: 18.65 / 0.808, 19.09 / 0.813,
18.65 / 0.807. The PSNR reproduces; the SSIM at 256×256 is well above the paper's under either definition, and
the paper doesn't say how it computes SSIM. All three do best against Expert B (~20.2 dB at 256×256); ``MSEC``
and ``RADIOMETRY`` do worst against Expert E (17.4–17.6 dB).

Retrained with ``UEC_RECIPE`` (2026-12-08, seed 0, 200 epochs, ~191 s each on an RTX 3090; final training loss
8.4e-4), epoch 200 with the same reference: 18.33 / 0.857 / 0.827 at 256×256, 18.29 / 0.800 at native size, so
0.5 dB below ``MSEC`` at 256×256 and 0.36 dB at native size, lower against every expert and at every EV. Its
outputs are slightly darker than the release's (mean 90.8 of 255 against 93.2; Expert C's targets 105.0).
The run's other checkpoints, PSNR at 256×256 / native: epoch 50 18.45 / 18.34, 100 18.22 / 18.18, 150 18.52 /
18.37, lowest training loss (epoch 197) 18.58 / 18.48. They vary by ±0.2 dB without a trend after epoch 50, and
all are below the release, by 0.25–0.6 dB at 256×256: the release is not reproduced (one seed).

Retrained with ``UEC_PAPER_RECIPE`` (2026-12-10, seed 0, 200 epochs, ~124 s each on an RTX 3090; final training
loss 1.75e-3), same reference and protocol, PSNR / SSIM on luma / on RGB at 256×256, then PSNR / RGB SSIM at
native size: epoch 50 18.72 / 0.868 / 0.836, 18.59 / 0.806; 100 18.04 / 0.850 / 0.821, 17.90 / 0.794; 150
18.20 / 0.853 / 0.824, 18.14 / 0.797; lowest training loss (epoch 197) 18.40 / 0.859 / 0.829, 18.23 / 0.799;
200 18.66 / 0.866 / 0.836, 18.47 / 0.805. They vary by ±0.35 dB without a trend; the best, epoch 50, is 0.1 dB
below ``MSEC`` and 0.6 dB below ``TV_MSEC`` (the paper commit's) at 256×256, so neither release is reproduced
(one seed per recipe).

Examples:
    >>> import torch
    >>> model = UEC().eval()
    >>> out = model(torch.rand(1, 3, 64, 96), torch.rand(1, 3, 80, 80))
    >>> sorted(out), out["enhanced"].shape, out["alpha"].shape
    (['alpha', 'enhanced'], torch.Size([1, 3, 64, 96]), torch.Size([1, 3]))
    >>> sum(p.numel() for p in model.parameters())
    19388

References:
    - Cui, Niu, Hu, "Unsupervised Exposure Correction", ECCV 2024. https://arxiv.org/abs/2507.17252
    - https://github.com/BeyondHeaven/uec_code (non-commercial research use): ``models/uec/networks.py``,
      ``models/uec/loss.py``, ``models/uec_model.py``, ``data/exposure_dataset.py``,
      ``data/fivektest_dataset.py`` at ``b90ac63``, and ``models/uec_model.py`` at ``9578ef1`` (TV loss)
"""

__all__ = [
    "UEC",
    "UEC_PAPER_RECIPE",
    "UEC_RECIPE",
    "UECLoss",
    "UEC_Weights",
    "uec_init",
]

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.training import StepOutput, TrainRecipe

_RAW = "https://raw.githubusercontent.com/BeyondHeaven/uec_code"
_NOW = "b90ac6357ced96a355c5b3422ce36d63be51fb12"
_TV  = "9578ef19c250b349d2a247913af8e5e902e7f707"
_REFERENCE = "msec/train/targets/a0001-jmac_DSC1459.jpg"  # upstream's --ref_image_paths, under datasets_dir()
_FEATURE_HEIGHT = 256


# --- Weights ---

class UEC_Weights(WeightsEnum):
    """Released UEC weights. ``meta["reference"]``: upstream's test reference, relative to ``datasets_dir()``."""

    MSEC = Weights(
        path   = "lle/uec/uec_msec.pt",
        name   = "UEC, official release without the TV loss (MSEC train)",
        url    = f"{_RAW}/{_NOW}/checkpoints/exposure-errors/latest_net_G.pth",
        sha256 = "579d1e853cfe15147d6f8dd1f6da2546b066b1de07d5734149bdc1d710346895",
        meta   = {"train": "msec", "reference": _REFERENCE},
    )
    RADIOMETRY = Weights(
        path   = "lle/uec/uec_radiometry.pt",
        name   = "UEC, official release without the TV loss (Radiometry Correction Dataset)",
        url    = f"{_RAW}/{_NOW}/checkpoints/radiometry/latest_net_G.pth",
        sha256 = "a887372ad9584b370e57543f530dbcabe2ad20eaf0c5084862d80ac5a3e24c6b",
        meta   = {"train": "radiometry", "reference": _REFERENCE},
    )
    TV_MSEC = Weights(
        path   = "lle/uec/uec_tv_msec.pt",
        name   = "UEC, official release of the paper's code, with the TV loss",
        url    = f"{_RAW}/{_TV}/checkpoints/exposure-errors/latest_net_G.pth",
        sha256 = "90b1af41ff4519149eea93c0d57abb48f07bc722419ed2ad40a42e2570ef32ce",
        meta   = {"train": "msec", "reference": _REFERENCE,
                  "note": "the same file as that commit's checkpoints/radiometry/latest_net_G.pth"},
    )
    DEFAULT = MSEC


# --- Networks ---

class _Encoder(nn.Module):
    """Exposure feature encoder (official ``Encoder``): ``[B, 3, H, W]`` → ``[B, 3·features]``."""

    def __init__(self, channels: int = 3, features: int = 32) -> None:
        super().__init__()
        self.pad   = nn.ZeroPad2d(1)
        self.conv1 = nn.Conv2d(channels, features, 7, 2, 0)
        self.conv2 = nn.Conv2d(features, features, 3, 2, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.conv1(self.pad(x)))
        x = F.relu(self.conv2(self.pad(x)))
        std, mean = torch.std_mean(x, dim=(2, 3))  # unbiased std, as the official code
        return torch.cat([std, mean, x.amax(dim=(2, 3))], dim=1)


class _Predictor(nn.Module):
    """Parameter predictor (official ``DiffPredictor``): two features → ``α`` ``[B, 1]``."""

    def __init__(self, in_dim: int = 96, hidden_dim: int = 8) -> None:
        super().__init__()
        self.fc3 = nn.Linear(in_dim, hidden_dim)
        self.fc4 = nn.Linear(2 * hidden_dim, 1)

    def forward(self, feature: Tensor, reference: Tensor) -> Tensor:
        out: Tensor = self.fc4(torch.cat([torch.tanh(self.fc3(feature)), torch.tanh(self.fc3(reference))], dim=1))
        return out


class _NonlinearOp(nn.Module):
    """Exposure corrector (official ``ExNonlinearOp``): ``α·h(x) + (1 − α)·x``, ``h`` three 1×1 convolutions."""

    def __init__(self, channels: int = 3, features: int = 64) -> None:
        super().__init__()
        self.encoder  = nn.Conv2d(channels, features, 1)
        self.mid_conv = nn.Conv2d(features, features, 1)
        self.decoder  = nn.Conv2d(features, channels, 1)

    def forward(self, x: Tensor, alpha: Tensor) -> Tensor:
        y: Tensor = self.decoder(F.leaky_relu(self.mid_conv(F.leaky_relu(self.encoder(x)))))
        a = alpha.view(-1, 1, 1, 1)
        out: Tensor = a * y + (1 - a) * x
        return out


class _Corrector(nn.Module):
    """Official ``ExCorrector`` (kept for the state-dict keys ``mExCorrector.ex_block.*``)."""

    def __init__(self, channels: int = 3, features: int = 64) -> None:
        super().__init__()
        self.ex_block = _NonlinearOp(channels, features)

    def forward(self, x: Tensor, alpha: Tensor) -> Tensor:
        out: Tensor = self.ex_block(x, alpha)
        return out


class UEC(nn.Module):
    """UEC: exposure correction toward a reference image's exposure.

    Args:
        channels: Image channels.
        features: Corrector width (64).
        encode_features: Encoder width (32; the feature has three times as many values).
        hidden_dim: Predictor width per image (8).
        num_iterations: Correction steps in ``forward`` (3, as the official test and restoration loss).

    Shapes:
        ``forward(image [B, C, H, W] in [0, 1], reference [B or 1, C, H', W'] | None)`` →
        ``{"enhanced": [B, C, H, W], "alpha": [B, num_iterations]}``; any sizes. The reference is resized
        to the input's aspect ratio for its feature, so its own size doesn't matter. Outputs are clamped
        to ``[0, 1]`` after every step (as the official code).

    State-dict keys follow the official ``UECNetwork`` (``image_encoder``, ``mExCorrector``,
    ``mDiffPredictor``), so the released files load as they are.
    """

    weights_enum   : ClassVar[type[WeightsEnum]] = UEC_Weights
    needs_reference: ClassVar[bool] = True

    def __init__(
        self,
        channels       : int = 3,
        features       : int = 64,
        encode_features: int = 32,
        hidden_dim     : int = 8,
        num_iterations : int = 3,
    ) -> None:
        super().__init__()
        self.num_iterations = num_iterations
        self.image_encoder  = _Encoder(channels, encode_features)
        self.mExCorrector   = _Corrector(channels, features)
        self.mDiffPredictor = _Predictor(3 * encode_features, hidden_dim)

    def extra_repr(self) -> str:
        return f"num_iterations={self.num_iterations}"

    def _feature(self, x: Tensor, h: int, w: int) -> Tensor:
        size = (_FEATURE_HEIGHT, int(_FEATURE_HEIGHT * w / h))  # the input's aspect, for both images
        out: Tensor = self.image_encoder(F.interpolate(x, size=size, mode="bilinear", align_corners=False))
        return out

    def correct(self, image: Tensor, reference: Tensor) -> tuple[Tensor, Tensor]:
        """One step (official ``UECNetwork.forward``): ``(clamped image, α [B, 1])``."""
        h, w = image.shape[-2:]
        feature, ref = self._feature(image, h, w), self._feature(reference, h, w)
        if ref.shape[0] != feature.shape[0]:
            ref = ref.expand(feature.shape[0], -1)
        alpha = self.mDiffPredictor(feature, ref)
        return self.mExCorrector(image, alpha).clamp(0, 1), alpha

    def forward(self, image: Tensor, reference: Tensor | None = None) -> dict[str, Tensor]:
        reference = image if reference is None else reference
        x, alphas = image, []
        for _ in range(self.num_iterations):
            x, alpha = self.correct(x, reference)
            alphas.append(alpha)
        return {"enhanced": x, "alpha": torch.cat(alphas, dim=1)}


def uec_init(model: nn.Module) -> None:
    """Official ``init_net(init_type="normal", init_gain=0.02)``: convolution and linear weights ``N(0, 0.02)``,
    biases 0."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# --- Loss ---

def _tv(x: Tensor) -> Tensor:
    """Official ``TVLoss`` per sample: ``2·(Σ(∂_h x)²/(C·(H−1)·W) + Σ(∂_w x)²/(C·H·(W−1)))``."""
    c, h, w = x.shape[-3:]
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).flatten(1).sum(1)
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).flatten(1).sum(1)
    return 2 * (dh / (c * (h - 1) * w) + dw / (c * h * (w - 1)))


class UECLoss(nn.Module):
    """UEC objective (official ``UECModel.backward``).

    ``loss = restoration_weight·MSE(enhanced, target) + monopoly_weight·mean(relu(dark − bright))
    + tv_weight·TV(enhanced)``, where ``enhanced`` is the input corrected toward ``target`` (another exposure
    of its scene), and ``dark``/``bright`` are the input corrected (one step) toward the darker and the brighter
    exposure of another scene. TV is the official ``TVLoss``; the released code sets ``tv_weight`` 0, the
    paper's code 0.1.

    Args:
        restoration_weight, monopoly_weight, tv_weight: Weights (1, 1, 0).
        reduction: ``"mean"`` (the official value; batch size 1), ``"sum"``, or ``"none"`` (``[B]``).
    """

    def __init__(
        self,
        restoration_weight: float = 1.0,
        monopoly_weight   : float = 1.0,
        tv_weight         : float = 0.0,
        reduction         : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        self.weights   = {"restoration": restoration_weight, "monopoly": monopoly_weight, "tv": tv_weight}
        self.reduction = reduction

    def terms(self, enhanced: Tensor, target: Tensor, dark: Tensor, bright: Tensor) -> dict[str, Tensor]:
        """Weighted per-term values (reduced by ``reduction``); they sum to ``forward``. TV is left out at
        weight 0."""
        raw = {"restoration": (enhanced - target).pow(2).flatten(1).mean(1),
               "monopoly"   : F.relu(dark - bright).flatten(1).mean(1)}
        if self.weights["tv"]:
            raw["tv"] = _tv(enhanced)
        return {k: reduce_loss(self.weights[k] * v, self.reduction) for k, v in raw.items()}

    def forward(self, enhanced: Tensor, target: Tensor, dark: Tensor, bright: Tensor) -> Tensor:
        total: Tensor = sum(self.terms(enhanced, target, dark, bright).values())  # type: ignore[assignment]
        return total


# --- Training recipes ---

def _step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    assert isinstance(model, UEC) and isinstance(loss, UECLoss)
    image, target = batch["image"], batch["target"]
    enhanced = model(image, target)["enhanced"]
    dark, _   = model.correct(image, batch["ref_dark"])
    bright, _ = model.correct(image, batch["ref_bright"])
    terms = loss.terms(enhanced, target, dark, bright)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    with torch.no_grad():
        mse = (enhanced - target).pow(2).mean()
    return {"loss": total, **terms, "psnr": 10 * torch.log10(1 / mse)}


_DEFAULTS = {
    "data": "msec_pairs", "split": "train", "batch_size": 1, "epochs": 200,
    "optimizer": {"name": "adam", "lr": 1e-4, "betas": [0.9, 0.999]},
    "scheduler": {"name": "none"},
}
_SOURCE = "BeyondHeaven/uec_code train.py, models/uec_model.py"
_NOTES  = ("upstream's command sets lr_policy step with lr_decay_iters 6574200, stepped per epoch over the default "
           "200 epochs (niter 100 + niter_decay 100), so the rate stays at 1e-4 (here: no scheduler). One scene per "
           "update (3,535 per epoch); the pair sampling is msec_pairs'")

UEC_RECIPE = TrainRecipe(
    loss     = UECLoss,
    step     = _step,
    init     = uec_init,
    defaults = _DEFAULTS | {"resize": None},
    source   = f"{_SOURCE} at b90ac63 (no TV loss, images at native size)",
    notes    = _NOTES,
)
"""The released code: restoration + monopoly, native-size images, batch 1, Adam 1e-4, 200 epochs."""

UEC_PAPER_RECIPE = TrainRecipe(
    loss     = lambda: UECLoss(tv_weight=0.1),
    step     = _step,
    init     = uec_init,
    defaults = _DEFAULTS | {"resize": [448, 448]},
    source   = f"{_SOURCE} at 9578ef1 (the paper's: TV loss 0.1, images resized to 448×448)",
    notes    = _NOTES + "; resized with bicubic + antialias (upstream: PIL bilinear)",
)
"""The paper's code: adds the TV loss (0.1) and resizes every image to 448×448."""
