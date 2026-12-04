"""Zero-DiDCE: an adaptive light-enhancement curve that pulls the image toward a target level.

The ALE-curve generalizes Zero-DCE's quadratic step:

    ``x ← x + A·(x² − x)·(α − m)/(β − m)``,

``m`` the image's current mean, ``α = 0.63`` the target light level and ``β`` an amplitude. Once ``m``
reaches ``α`` the step vanishes, so iterating can brighten, darken or keep an image. ``β`` and the number of
iterations ``n`` come from fixed curves of the input mean ``x̄`` (the amplitude controller and the iterator):

- ``β = −0.79·x̄² + 0.81·x̄ + 1.4``;
- ``n = ⌊−25·x̄ + 10⌋`` for ``x̄ < 0.1``, ``⌊17.14·x̄² − 15.14·x̄ + 10⌋`` for ``x̄ < 0.45``, else
  ``⌊5.66·x̄² − 2.93·x̄ + 7.2⌋``.

DiDCE-Net estimates the curve map ``A`` from the image and from its inverse ``1 − I`` with the same four
convolutions (Zero-DCE's first three and last, without the middle skips), and averages the two maps.

Official code (Wenhui-Luo/Zero-DiDCE, ``DiDCE/DiDCE_code``): ``model.py``, ``lowlight_test.py`` and the
snapshots; the training script and ``Myloss.py`` are not released, but ``__pycache__`` keeps ``Myloss``'s
bytecode (Python 3.10), from which ``ZeroDiDCELoss`` is rebuilt.

Differences from the official code:

- The means (``x̄`` and each step's ``m``) are per image; the official code takes them over the whole batch
  (the same for one image, as in its test script). They are constants for the gradient there too (``.item()``).
- The loss chooses its branch from the *input*'s mean, as the paper says (Eq. 5: ``Y_i``, the input's light
  quality); the bytecode's ``L_exp`` takes one image, so which one the training script passed is unknown.
  Like the bytecode, the branch uses the image's mean, not the paper's per-region one.

The released snapshots (``Epoch61``–``Epoch100``) all give curve maps at ``−1`` almost everywhere (tanh
saturated on 99% of LOL pixels): their network output is nearly constant, so the iterator and amplitude curves
do the work. On LOL-v1 ``eval15`` (8-bit outputs) ``Epoch99``, the test script's, gives PSNR 17.94; the paper's
Table 4: 18.23.

Results (owner's run of ``ZERO_DIDCE_RECIPE``; 2026-12-04): training saturates the same way. By epoch 57 the
loss settles (0.977) and the curve map is ``−1`` on every LOL-v1 test pixel, so epoch 57 and epoch 200 both give
PSNR 17.9407 / SSIM 0.6939, the release's score: the retrain reproduces the release, not the paper's 18.23. The
exposure-only loss rebuilt from the bytecode drives the network into saturation; the unreleased training script
may use more.

Examples:
    >>> import torch
    >>> model = ZeroDiDCE().eval()
    >>> out = model(torch.rand(2, 3, 32, 48) * 0.3)
    >>> out["enhanced"].shape, out["curve"].shape, out["iterations"].tolist()
    (torch.Size([2, 3, 32, 48]), torch.Size([2, 3, 32, 48]), [8, 8])

References:
    - Mi et al., "Rethinking Zero-DCE for Low-Light Image Enhancement", Neural Processing Letters 56, 93, 2024.
      https://doi.org/10.1007/s11063-024-11566-z
    - https://github.com/Wenhui-Luo/Zero-DiDCE (no license file; 6018687)
"""

__all__ = [
    "ZERO_DIDCE_RECIPE",
    "ZeroDiDCE",
    "ZeroDiDCELoss",
    "ZeroDiDCE_Weights",
    "amplitude",
    "iterations",
]

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mon.core.weights import Weights, WeightsEnum
from mon.nn.losses.reduction import Reduction, check_reduction, reduce_loss
from mon.nn.training import StepOutput, TrainRecipe

_REPO = "https://github.com/Wenhui-Luo/Zero-DiDCE/blob/6018687/DiDCE/DiDCE_code/"


# --- Weights ---

class ZeroDiDCE_Weights(WeightsEnum):
    """Released Zero-DiDCE weights."""

    LOL = Weights(
        path   = "lle/zero_didce/zero_didce_lol.pt",
        name   = "Zero-DiDCE, official snapshot Epoch99 (the test script's; LOL low-light images)",
        sha256 = "b6f3cd76b2b94ae1c6dec4de79d5ca26e71fc84657583154dd009eb70400e8c9",
        meta   = {"source": f"official snapshots/Epoch99.pth, {_REPO}; same tensors",
                  "source_sha256": "9a33dadad416f9766b60d880e1aca54e2ded2d6cf5bd0c8b5f8ab6ea3b0561f5",
                  "train": "lol_v1"},
    )
    DEFAULT = LOL


# --- Controllers ---

def amplitude(mean: float) -> float:
    """``β`` of the amplitude controller for an input mean."""
    return -0.79 * mean * mean + 0.81 * mean + 1.4


def iterations(mean: float) -> int:
    """``n`` of the iterator for an input mean (truncated, as the official ``int``)."""
    if mean < 0.1:
        n = -25 * mean + 10
    elif mean < 0.45:
        n = 17.14 * mean * mean - 15.14 * mean + 10
    else:
        n = 5.66 * mean * mean - 2.93 * mean + 7.2
    return int(n)


# --- Model ---

class ZeroDiDCE(nn.Module):
    """DiDCE-Net and the ALE-curve.

    Args:
        hidden_dim: Features of each convolution (32).
        target: The target light level ``α`` (0.63).

    Shapes:
        ``forward(image [B, 3, H, W] in [0, 1])`` → ``{"enhanced": [B, 3, H, W], "curve": [B, 3, H, W],
        "iterations": [B]}``; any ``H, W``. Not clamped.
    """

    weights_enum: ClassVar[type[WeightsEnum]] = ZeroDiDCE_Weights

    def __init__(self, hidden_dim: int = 32, target: float = 0.63) -> None:
        super().__init__()
        self.target  = target
        self.e_conv1 = nn.Conv2d(3, hidden_dim, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(hidden_dim * 2, 3, 3, 1, 1)

    def extra_repr(self) -> str:
        return f"target={self.target}"

    def _stream(self, x: Tensor) -> Tensor:
        x1 = F.relu(self.e_conv1(x))
        x3 = F.relu(self.e_conv3(F.relu(self.e_conv2(x1))))
        return torch.tanh(self.e_conv7(torch.cat([x1, x3], 1)))

    def estimate(self, image: Tensor) -> Tensor:
        """Curve map ``A`` ``[B, 3, H, W]``: the mean of the image's and the inverse image's maps."""
        return (self._stream(image) + self._stream(1 - image)) / 2

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        curve = self.estimate(image)
        out, steps = [], []
        for x, a in zip(image, curve, strict=True):
            mean = float(x.detach().mean())
            beta, n = amplitude(mean), iterations(mean)
            for _ in range(n):
                m = float(x.detach().mean())
                x = x + a * (x * x - x) * ((self.target - m) / (beta - m))
            out.append(x)
            steps.append(n)
        return {"enhanced": torch.stack(out), "curve": curve,
                "iterations": torch.tensor(steps, device=image.device)}


# --- Loss ---

class ZeroDiDCELoss(nn.Module):
    """Piecewise exposure loss (paper Eqs. 5–7, constants from the released ``Myloss`` bytecode).

    ``L = mean over 16×16 patches of (Y_e − E)²`` (``Y_e``: the output's patch means of the channel mean), weighted
    ``w_extreme`` (12) when the input's mean ``Y_i`` is at most ``low`` (0.2) or at least ``high`` (0.8), else
    ``w_normal / (1 + m·Y_i)`` (10 and 25).

    Args:
        patch_size, target: Patch side and the well-exposedness level ``E`` (16, 0.6; the bytecode takes them
            from the unreleased training script: Zero-DCE's values).
        low, high, w_extreme, w_normal, m: As above.
        reduction: ``"mean"``, ``"sum"``, or ``"none"`` (``[B]``).
    """

    def __init__(
        self,
        patch_size: int   = 16,
        target    : float = 0.6,
        low       : float = 0.2,
        high      : float = 0.8,
        w_extreme : float = 12.0,
        w_normal  : float = 10.0,
        m         : float = 25.0,
        reduction : Reduction = "mean",
    ) -> None:
        super().__init__()
        check_reduction(reduction)
        self.patch_size, self.target, self.low, self.high = patch_size, target, low, high
        self.w_extreme, self.w_normal, self.m, self.reduction = w_extreme, w_normal, m, reduction

    def forward(self, enhanced: Tensor, image: Tensor) -> Tensor:
        means = F.avg_pool2d(enhanced.mean(1, keepdim=True), self.patch_size)
        error = (means - self.target).pow(2).flatten(1).mean(1)
        y = F.avg_pool2d(image.mean(1, keepdim=True), self.patch_size).flatten(1).mean(1).detach()
        extreme = (y <= self.low) | (y >= self.high)
        weight = torch.where(extreme, torch.full_like(y, self.w_extreme), self.w_normal / (1 + self.m * y))
        return reduce_loss(weight * error, self.reduction)


# --- Training recipe ---

def _step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    image = batch["image"]
    total = loss(model(image)["enhanced"], image)
    return {"loss": total, "exposure": total.detach()}


ZERO_DIDCE_RECIPE = TrainRecipe(
    loss     = ZeroDiDCELoss,
    step     = _step,
    defaults = {"data": "lol_v1", "split": "train", "resize": [256, 256], "batch_size": 8, "epochs": 200,
                "optimizer": {"name": "adam", "lr": 1e-4}},
    source   = "the paper (Sec. 4.1); data loader dataloader.py and loss from Myloss bytecode, "
               "Wenhui-Luo/Zero-DiDCE (6018687)",
    notes    = ("no training script is released. The paper trains 100 epochs on its 485 LOL low-light images used "
                "twice (Lack-Exposure), batch 8, Adam 1e-4: here 200 epochs of the 485. The released loader resizes "
                "to 256×256 (the paper: 400×600 images). Weight decay and clipping are not stated: none. This recipe "
                "(2026-12-04): the curve map is -1 on every pixel at epochs 57 and 200, both giving LOL-v1 PSNR "
                "17.94 / SSIM 0.694, as the release (paper 18.23)"),
)
"""The paper's Lack-Exposure setting: LOL-v1's 485 low-light images, 256×256, batch 8, Adam 1e-4, 200 epochs."""
