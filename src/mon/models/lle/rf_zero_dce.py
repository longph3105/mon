"""RF Zero-DCE: a trained Zero-DCE that also darkens, by reversed and fused curves.

Zero-DCE's trained curve parameters are positive in the paper's form ``I + A·I(1 − I)`` (negative in
``apply_curves``' form ``x + r·(x² − x)``, the official code's: ``r = −A``), so every iteration brightens. Run on the
inverted image, ``1 − I``, with the output inverted again ("backward reasoning"), the same network
darkens instead; per iteration ``1 − LE(1 − x; a) = LE(x; −a)``, so this equals applying the
negated backward maps to ``I`` itself. "Fused reasoning" applies both in series: after each forward
curve, the matching negated backward curve (the paper's Fig. 5), so the result brightens dark
regions and darkens bright ones. There is no new network or loss: the model is ``ZeroDCE`` with a
``mode``, it loads Zero-DCE's weights, and training (``RF_ZERO_DCE_RECIPE``) is Zero-DCE's,
since the paper only changes inference.

Choices where the paper is silent or unclear:

- Fused order: interleaved per iteration (``A_1, −B_1, A_2, −B_2, …``), as Fig. 5 draws the first
  two steps (``LE_1(I, A_I)``, then ``LE_2(LE_1, −A_R)``); the text only says "in series".
- Both sets of maps come from the input image (``DCE-Net(I)`` and ``DCE-Net(1 − I)``), as Fig. 5
  feeds ``A_I`` and ``−A_R`` in beside ``I``.
- Weights: the paper doesn't say which trained Zero-DCE it used; the default is the official
  release (``ZeroDCE_Weights.SICE_ME``).

``forward`` returns ``{"enhanced", "curve"}``, where ``curve`` holds the maps in the order they are
applied (``C·num_iters`` channels, ``2·C·num_iters`` for ``"fused"``), so
``apply_curves(image, curve.split(C, 1))`` gives ``enhanced``.

Results on all of ``lcdp`` (train, val and test: 1733 pairs, as the paper; 2026-12-05), with the default
weights at full size (about 1620×1080), 8-bit outputs, split by the mean gray (PIL ``L``) of the input
against its reference: 409 brighter ("high-light"), 1324 darker ("low-light"; the paper gives no counts).
PSNR / RGB SSIM, the paper's Tables 1 and 2 in brackets:

=========  ==============================  ==============================
Mode       High-light                      Low-light
=========  ==============================  ==============================
forward    14.28 / 0.750 (13.95 / 0.739)   19.08 / 0.733 (18.26 / 0.676)
backward   16.49 / 0.675 (15.79 / 0.655)   13.72 / 0.452 (12.85 / 0.387)
fused      18.30 / 0.749 (17.32 / 0.744)   18.99 / 0.697 (17.45 / 0.627)
=========  ==============================  ==============================

The ranking matches the paper in every cell (fused best on the high-light set, close to forward on the
low-light set); ours is 0.3–1.5 dB higher, likely from other weights or a smaller test size (the paper gives
neither).

Examples:
    >>> import torch
    >>> model = RFZeroDCE(mode="fused").eval()
    >>> out = model(torch.rand(1, 3, 32, 48))
    >>> out["enhanced"].shape, out["curve"].shape
    (torch.Size([1, 3, 32, 48]), torch.Size([1, 48, 32, 48]))
    >>> from mon.models.registry import load
    >>> model = load("rf_zero_dce", mode="backward")  # Zero-DCE's SICE_ME weights  # doctest: +SKIP

References:
    - Jie, Liu, "Reversed and Fused Zero-DCE", CVIDL 2024, pp. 887–891.
      https://doi.org/10.1109/CVIDL62147.2024.10604009 (no code released)
    - Zero-DCE: ``mon.models.lle.zero_dce``.
"""

__all__ = [
    "RF_ZERO_DCE_RECIPE",
    "RFMode",
    "RFZeroDCE",
]

from dataclasses import replace
from typing import ClassVar, Literal, get_args

import torch
from torch import Tensor, nn

from mon.core.weights import WeightsEnum
from mon.models.lle.zero_dce import ZERO_DCE_RECIPE, ZeroDCE, ZeroDCE_Weights, ZeroDCELoss, apply_curves
from mon.nn.training import StepOutput, TrainRecipe

RFMode = Literal["forward", "backward", "fused"]
"""``forward``: plain Zero-DCE; ``backward``: on the inverted image (darkens); ``fused``: both, interleaved."""


# --- Model ---

class RFZeroDCE(ZeroDCE):
    """Zero-DCE run forward, backward (on ``1 − I``), or fused; arguments as ``ZeroDCE`` plus ``mode``.

    Args:
        channels: Image channels.
        hidden_dim: Feature channels (32 in the paper).
        num_iters: Curve iterations per direction (8 in the paper).
        mode: ``"forward"``, ``"backward"``, or ``"fused"`` (the paper's method).

    Shapes:
        ``forward(image [B, C, H, W] in [0, 1])`` → ``{"enhanced": [B, C, H, W],
        "curve": [B, k·C·num_iters, H, W]}`` with ``k = 2`` for ``"fused"``, else 1; any ``H, W``.
    """

    weights_enum: ClassVar[type[WeightsEnum]] = ZeroDCE_Weights

    def __init__(self, channels: int = 3, hidden_dim: int = 32, num_iters: int = 8, mode: RFMode = "fused") -> None:
        if mode not in get_args(RFMode):
            raise ValueError(f"mode must be one of {get_args(RFMode)}, got {mode!r}")
        super().__init__(channels, hidden_dim, num_iters)
        self.mode = mode

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}"

    def curves(self, image: Tensor) -> Tensor:
        """The curve maps to apply to ``image``, in order (see the module docstring)."""
        if self.mode == "forward":
            return self.estimate(image)
        backward = -self.estimate(1 - image)
        if self.mode == "backward":
            return backward
        forward = self.estimate(image)
        pairs = zip(torch.split(forward, self.channels, 1), torch.split(backward, self.channels, 1), strict=True)
        return torch.cat([m for pair in pairs for m in pair], 1)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        curve    = self.curves(image)
        enhanced = apply_curves(image, torch.split(curve, self.channels, dim=1))
        return {"enhanced": enhanced, "curve": curve}


# --- Training recipe ---

def _train_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    """Zero-DCE's step on the forward pass only, whatever ``mode`` the model was built with."""
    assert isinstance(model, ZeroDCE) and isinstance(loss, ZeroDCELoss)
    image    = batch["image"]
    curve    = model.estimate(image)
    enhanced = apply_curves(image, torch.split(curve, model.channels, dim=1))
    terms    = loss.terms(enhanced, curve, image)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


RF_ZERO_DCE_RECIPE: TrainRecipe = replace(
    ZERO_DCE_RECIPE,
    step  = _train_step,
    notes = ("RF Zero-DCE has no training of its own: the paper reuses a trained Zero-DCE. This trains DCE-Net "
             "with Zero-DCE's recipe on the forward pass (the backward and fused modes are inference-only), so "
             "a checkpoint loads into either model. " + ZERO_DCE_RECIPE.notes),
)
"""Zero-DCE's training (``ZERO_DCE_RECIPE``) on the forward pass; ``mode`` applies at inference only."""
