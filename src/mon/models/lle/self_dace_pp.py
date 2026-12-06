"""Self-DACE++: lifting and suppressing adaptive curves from disordered modules, fused into a loop.

Two curves per color channel, each with a magnitude ``α`` and a range ``β`` per pixel:

- lifting (Low-light Area Enhancement): ``x ← x + α·σ(15·(β − x − 0.1))·x·(β − x)/β``, ``α ∈ [0, 1]``,
  ``β ∈ [0.3, 1]``: brightens values below ``β``;
- suppressing (High-light Area Suppression): ``x ← x + α·σ(15·(x − (1 − β) − 0.1))·(1 − x)·(x − (1 − β))/β``,
  ``α ∈ [−1, 0]``, ``β ∈ [0.1, 0.3]``: darkens values above ``1 − β``.

Training uses several "disordered modules" per curve type, each applied once per batch in a random order, so
each learns to act at any depth. For inference their weights are averaged into one module per type, which is
then applied in a loop (``lift_loops`` and ``suppress_loops`` times). ``SelfDACEPP`` does both: in training mode
it runs its modules in a random order; in eval mode it averages them on the fly and loops. A checkpoint of a
training run therefore keeps every module, and the released (already fused) weights load as one module each
(``lift_modules = suppress_modules = 1``, set by the weights).

Variants (official ``new_version`` code):

- ``"small"`` (``stage_1_lit``, the paper's Small, 0.023 M parameters): an input convolution to 32 features,
  then per module a 32→32 convolution carried from module to module and two heads for ``α`` and ``β``;
  11 lifting and 1 suppressing modules (``layers=12``);
- ``"tiny"`` (``stage_1_small_lit``, the paper's Tiny, 336 parameters): per module one 3×3 convolution of the
  current image to ``α`` and ``β``; 9 lifting and 3 suppressing modules.

The paper's Standard model adds a denoiser. The release ships it with Self-DACE's Luminance-Net instead of
these curves: ``mon.models.lle.self_dace``, weights ``SICE_PP_STANDARD``.

Differences from the official code:

- The module order is drawn with torch's seeded generator, not NumPy's.
- The fused module is the mean of the modules' weights, computed in each eval forward; the official code
  writes it into a separate test-mode network at each snapshot (the same values, up to float rounding).
- Tiny: the official training network builds 9 suppressing modules and uses the first 3 (the rest never get
  a gradient); here it builds 3.
- Small's augmentation (vertical flip, rotation by a random angle in ``[−90°, 90°]``, ``x^γ`` with
  ``γ ~ U(1, 2)`` half the time) runs in the training step on each image of the batch; the horizontal flip
  and the 512×512 random crop are the trainer's (``hflip``, ``crop``).
- The curves use ``torch.sigmoid``; the official ``1 / (1 + exp(…))`` matches it to float rounding.

Published numbers (its Table I, LOL test): Small PSNR 18.91 / SSIM 0.59, Tiny 17.65 / 0.61. On LOL-v1 ``eval15``
(8-bit outputs, RGB SSIM, 2026-12-04) the released Tiny gives 17.65 / 0.605, as the paper; the released Small
(``Epoch70.pth``, run as its test script does, 11 + 1 loops) gives 16.55 / 0.553, and at most 17.98 dB over
loop counts (9 lifting loops): it is not the paper's Small.

Results of retrains with the official recipes on mon's ``sice`` train, stopped at the release snapshots' epochs
(2026-12-05/06; ``SICE_TINY_RETRAIN``, ``SICE_SMALL_RETRAIN``), same protocol: Tiny epoch 100 17.42 / 0.604
(lowest-loss epoch 94: 17.43 / 0.605; release 17.65 / 0.605): reproduced within 0.25 dB. Small epoch 70
15.13 / 0.565 (lowest-loss epoch 68: 14.54 / 0.539; release 16.55 / 0.553, paper 18.91): not reproduced; its
outputs are darker (mean 109 of 255 against the release's 118 and the references' 115), and nearby snapshots
differ by 0.6 dB.

Examples:
    >>> import torch
    >>> model = SelfDACEPP().eval()
    >>> out = model(torch.rand(1, 3, 32, 48))
    >>> out["enhanced"].shape, out["alpha"].shape  # 11 + 1 curves of 3 channels
    (torch.Size([1, 3, 32, 48]), torch.Size([1, 36, 32, 48]))
    >>> from mon.models.registry import load
    >>> model = load("self_dace++", "sice_tiny")  # fused release; needs DATA_DIR  # doctest: +SKIP

References:
    - Wen et al., "Self-DACE++: Robust Low-Light Enhancement via Efficient Adaptive Curve Estimation", 2026.
      https://arxiv.org/abs/2604.25367
    - https://github.com/John-Wendell/Self-DACE (MIT; ``codes_SelfDACE/new_version``: ``stage_1_lit`` and
      ``stage_1_small_lit``: ``model.py``, ``Myloss.py``, ``train_1stage.py``, ``dataloader.py``)
"""

__all__ = [
    "SELF_DACE_PP_SMALL_RECIPE",
    "SELF_DACE_PP_TINY_RECIPE",
    "SelfDACEPP",
    "SelfDACEPP_Weights",
    "lift_curve",
    "suppress_curve",
]

from typing import ClassVar, Literal, get_args

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as TF

from mon.core.weights import Weights, WeightsEnum
from mon.models.lle.self_dace import SelfDACELoss
from mon.nn.training import StepOutput, TrainRecipe

Variant = Literal["small", "tiny"]

_REPO = "https://github.com/John-Wendell/Self-DACE/blob/ec0c033/codes_SelfDACE/new_version/"
_LAYOUT = {"small": (11, 1), "tiny": (9, 3)}  # (lifting, suppressing) modules, official layers=12


# --- Weights ---

class SelfDACEPP_Weights(WeightsEnum):
    """Released Self-DACE++ weights (fused: one module per curve type)."""

    SICE_SMALL = Weights(
        path   = "lle/self_dace++/self_dace++_small_sice.pt",
        name   = "Self-DACE++ Small, official release (SICE Part 1); not the paper's Small",
        sha256 = "e1a01ae825f36f4dbb280752ec2c46b547f70715c1bc8d50120f62f50f6fb864",
        meta   = {"source": f"official stage_1_lit/snapshots_light/Epoch70.pth ['net_decay'], {_REPO}; "
                            "same tensors, renamed to the training layout (module 0)",
                  "source_sha256": "f6dc9bd62d6faa75f0a3c0306409a87e7b163dd69ea8dc67c17cd8cb18b9519d",
                  "model_args": {"variant": "small", "lift_modules": 1, "suppress_modules": 1,
                                 "lift_loops": 11, "suppress_loops": 1},
                  "train": "sice"},
    )
    SICE_TINY = Weights(
        path   = "lle/self_dace++/self_dace++_tiny_sice.pt",
        name   = "Self-DACE++ Tiny, official release (SICE Part 1)",
        sha256 = "9714f30754485320c066bd5595cd2f98fd408ab5fd75ac9ab97f52409598608d",
        meta   = {"source": f"official stage_1_small_lit/snapshots_light/Epoch100.pth ['net_decay'], {_REPO}; "
                            "same tensors, renamed to the training layout (module 0)",
                  "source_sha256": "a579d1a008bb7b220a25b7da4d50ba5972031432acea2d43ad7ef5eb9b60e9a4",
                  "model_args": {"variant": "tiny", "lift_modules": 1, "suppress_modules": 1,
                                 "lift_loops": 9, "suppress_loops": 3},
                  "train": "sice"},
    )
    SICE_SMALL_RETRAIN = Weights(
        path   = "lle/self_dace++/self_dace++_small_sice_epoch70_retrain.pt",
        name   = "Self-DACE++ Small, retrained in mon with the official recipe (SICE Part 1), epoch 70",
        sha256 = "dee93c5a48ed242a756af014675c1182765db410c3bd77a5474c744b8864e8fc",
        meta   = {"source": "mon recipe=small epochs=70 (the release's snapshot epoch), 2026-12-06; every "
                            "module kept (training layout)",
                  "model_args": {"variant": "small"}, "train": "sice",
                  "eval": {"lol_v1_test": {"psnr": 15.13, "ssim_rgb": 0.565}}},
    )
    SICE_TINY_RETRAIN = Weights(
        path   = "lle/self_dace++/self_dace++_tiny_sice_epoch100_retrain.pt",
        name   = "Self-DACE++ Tiny, retrained in mon with the official recipe (SICE Part 1), epoch 100",
        sha256 = "6fa5e39ee94fa649d1fb0a06c1168745071e1af61d367a4cf8a946a48cd56854",
        meta   = {"source": "mon recipe=tiny epochs=100 (the release's snapshot epoch), 2026-12-05; every "
                            "module kept (training layout)",
                  "model_args": {"variant": "tiny"}, "train": "sice",
                  "eval": {"lol_v1_test": {"psnr": 17.42, "ssim_rgb": 0.604}}},
    )
    DEFAULT = SICE_SMALL


# --- Curves ---

def lift_curve(x: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """Low-light area enhancement: ``x + α·σ(15·(β − x − 0.1))·x·(β − x)/β``."""
    return x + alpha * torch.sigmoid(15 * (beta - x - 0.1)) * x * (beta - x) / beta


def suppress_curve(x: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """High-light area suppression: ``x + α·σ(15·(x − (1 − β) − 0.1))·(1 − x)·(x − (1 − β))/β``."""
    return x + alpha * torch.sigmoid(15 * (x - (1 - beta) - 0.1)) * (1 - x) * (x - (1 - beta)) / beta


# --- Model ---

def _convs(n: int, cin: int, cout: int) -> nn.ModuleList:
    return nn.ModuleList(nn.Conv2d(cin, cout, 3, 1, 1) for _ in range(n))


def _wb(conv: nn.Module) -> tuple[Tensor, Tensor]:
    assert isinstance(conv, nn.Conv2d) and conv.bias is not None
    return conv.weight, conv.bias


def _fused(convs: nn.ModuleList) -> tuple[Tensor, Tensor]:
    """The modules' mean weight and bias (the official fusion)."""
    pairs = [_wb(c) for c in convs]
    return torch.stack([w for w, _ in pairs]).mean(0), torch.stack([b for _, b in pairs]).mean(0)


class SelfDACEPP(nn.Module):
    """Self-DACE++ (Small or Tiny): disordered curve modules in training, their fused average looped in eval.

    Args:
        variant: ``"small"`` or ``"tiny"``.
        lift_modules, suppress_modules: Modules per curve type (training); ``None``: the official layout
            (11 and 1 for Small, 9 and 3 for Tiny). The released weights are fused: 1 and 1.
        lift_loops, suppress_loops: Times the fused modules are applied in eval mode; ``None``: the module
            counts (the official test scripts loop as many times as there were modules).
        channels: Image channels.
        hidden_dim: Small's features (32).

    Shapes:
        ``forward(image [B, C, H, W] in [0, 1])`` → ``{"enhanced": [B, C, H, W], "alpha": [B, C·n, H, W],
        "beta": [B, C·n, H, W]}`` with ``n`` the curves applied (lifting first); any ``H, W``. Not clamped.
    """

    weights_enum: ClassVar[type[WeightsEnum]] = SelfDACEPP_Weights

    def __init__(
        self,
        variant         : Variant    = "small",
        lift_modules    : int | None = None,
        suppress_modules: int | None = None,
        lift_loops      : int | None = None,
        suppress_loops  : int | None = None,
        channels        : int        = 3,
        hidden_dim      : int        = 32,
    ) -> None:
        super().__init__()
        if variant not in get_args(Variant):
            raise ValueError(f"variant must be one of {get_args(Variant)}, got {variant!r}")
        n_lift, n_supp = _LAYOUT[variant]
        self.variant          = variant
        self.channels         = channels
        self.lift_modules     = lift_modules if lift_modules is not None else n_lift
        self.suppress_modules = suppress_modules if suppress_modules is not None else n_supp
        self.lift_loops       = lift_loops if lift_loops is not None else self.lift_modules
        self.suppress_loops   = suppress_loops if suppress_loops is not None else self.suppress_modules
        if min(self.lift_modules, self.suppress_modules) < 1 or min(self.lift_loops, self.suppress_loops) < 0:
            raise ValueError("module counts must be >= 1 and loop counts >= 0")
        c, f = channels, hidden_dim
        if variant == "small":
            self.input      = nn.Conv2d(c, f, 3, 1, 1)
            self.backbone   = _convs(self.lift_modules, f, f)
            self.conv_a     = _convs(self.lift_modules, f, c)
            self.conv_b     = _convs(self.lift_modules, f, c)
            self.backbone_1 = _convs(self.suppress_modules, f, f)
            self.conv_a_1   = _convs(self.suppress_modules, f, c)
            self.conv_b_1   = _convs(self.suppress_modules, f, c)
        else:
            self.conv_curve   = _convs(self.lift_modules, c, 2 * c)
            self.conv_curve_1 = _convs(self.suppress_modules, c, 2 * c)
        for m in self.modules():  # official _initialize_weights; biases keep PyTorch's default
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)

    def extra_repr(self) -> str:
        return (f"variant={self.variant!r}, modules=({self.lift_modules}, {self.suppress_modules}), "
                f"loops=({self.lift_loops}, {self.suppress_loops})")

    def _plan(self, convs: nn.ModuleList, loops: int) -> list[tuple[Tensor, Tensor]]:
        """(weight, bias) per step: each module once in random order (training), else the fused one ``loops`` times."""
        if self.training:
            return [_wb(convs[i]) for i in torch.randperm(len(convs)).tolist()]
        return [_fused(convs)] * loops

    def _heads(self, names: tuple[str, ...], loops: int) -> list[list[tuple[Tensor, Tensor]]]:
        """Plans for several module lists that share one random order (one disordered module spans them)."""
        lists = [getattr(self, n) for n in names]
        if self.training:
            order = torch.randperm(len(lists[0])).tolist()
            return [[_wb(m[i]) for m in lists] for i in order]
        fused = [_fused(m) for m in lists]
        return [fused] * loops

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        x, alphas, betas = image, [], []

        def conv(t: Tensor, wb: tuple[Tensor, Tensor]) -> Tensor:
            return F.conv2d(t, wb[0], wb[1], padding=1)

        if self.variant == "small":
            feat = F.relu(self.input(image - 0.5))
            for bb, ca, cb in self._heads(("backbone", "conv_a", "conv_b"), self.lift_loops):
                feat = F.relu(conv(feat, bb))
                a, b = torch.sigmoid(conv(feat, ca)), torch.sigmoid(conv(feat, cb)) * 0.7 + 0.3
                x = lift_curve(x, a, b)
                alphas.append(a)
                betas.append(b)
            for bb, ca, cb in self._heads(("backbone_1", "conv_a_1", "conv_b_1"), self.suppress_loops):
                feat = F.relu(conv(feat, bb))
                a, b = -torch.sigmoid(conv(feat, ca)), torch.sigmoid(conv(feat, cb)) * 0.2 + 0.1
                x = suppress_curve(x, a, b)
                alphas.append(a)
                betas.append(b)
        else:
            c = self.channels
            for wb in self._plan(self.conv_curve, self.lift_loops):
                p = conv(x, wb)
                a, b = torch.sigmoid(p[:, :c]), torch.sigmoid(p[:, c:]) * 0.7 + 0.3
                x = lift_curve(x, a, b)
                alphas.append(a)
                betas.append(b)
            for wb in self._plan(self.conv_curve_1, self.suppress_loops):
                p = conv(x, wb)
                a, b = -torch.sigmoid(p[:, :c]), torch.sigmoid(p[:, c:]) * 0.2 + 0.1
                x = suppress_curve(x, a, b)
                alphas.append(a)
                betas.append(b)
        empty = image.new_zeros(image.shape[0], 0, *image.shape[-2:])
        return {"enhanced": x, "alpha": torch.cat(alphas, 1) if alphas else empty,
                "beta": torch.cat(betas, 1) if betas else empty}


# --- Training recipes ---

def _augment(image: Tensor) -> Tensor:
    """Small's per-image augmentation after the trainer's crop and horizontal flip (official ``dataloader.py``):
    vertical flip (p = 0.5), rotation by ``U(−90°, 90°)`` (nearest, zero fill), then ``x^γ``, ``γ ~ U(1, 2)``
    (p = 0.5)."""
    out = []
    for x in image:
        if torch.rand(()) < 0.5:
            x = TF.vertical_flip(x)
        angle = float(torch.empty(()).uniform_(-90.0, 90.0))
        x = TF.rotate(x, angle, interpolation=InterpolationMode.NEAREST, fill=0.0)
        if float(torch.rand(())) > 0.5:
            x = x ** float(torch.empty(()).uniform_(1.0, 2.0))
        out.append(x)
    return torch.stack(out)


def _step(model: nn.Module, loss: nn.Module, image: Tensor) -> StepOutput:
    assert isinstance(model, SelfDACEPP) and isinstance(loss, SelfDACELoss)
    out   = model(image)
    terms = loss.terms(out["enhanced"], out["alpha"], out["beta"], image)
    total: Tensor = sum(terms.values())  # type: ignore[assignment]
    return {"loss": total, **terms}


def _small_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    return _step(model, loss, _augment(batch["image"]))


def _tiny_step(model: nn.Module, loss: nn.Module, batch: dict[str, Tensor]) -> StepOutput:
    return _step(model, loss, batch["image"])


_PP_LOSS = {"gray_eps": 1e-10, "global_eps": 1e-10, "tv": "mean"}  # new_version Myloss.py
_DEFAULTS = {"data": "sice", "split": "train", "resize": None, "batch_size": 8, "epochs": 1000, "grad_clip": 0.1,
             "optimizer": {"name": "adam", "lr": 1e-4, "weight_decay": 1e-4}}
_NOTES = ("the official StepLR has gamma=1 (a constant learning rate): no scheduler here. The release snapshots are "
          "Epoch70 (Small) and Epoch100 (Tiny) of the script's 1000 epochs. SICE Part 1 at full resolution, randomly "
          "cropped, as the official loader (which never resizes)")

SELF_DACE_PP_SMALL_RECIPE = TrainRecipe(
    loss     = lambda: SelfDACELoss(exposure_weight=5.0, alpha_tv_weight=5000.0, beta_tv_weight=5000.0,
                                    local_color_weight=20000.0, global_color_weight=50.0, **_PP_LOSS),  # type: ignore[arg-type]
    step     = _small_step,
    defaults = _DEFAULTS | {"crop": 512, "hflip": True, "model_args": {"variant": "small"}},
    source   = "John-Wendell/Self-DACE codes_SelfDACE/new_version/stage_1_lit/train_1stage.py, dataloader.py (ec0c033)",
    notes    = _NOTES + ("; vertical flip, rotation and gamma run in the training step. Retrain to epoch 70 "
                         "(2026-12-06): LOL-v1 15.13 / 0.565 RGB SSIM (release 16.55 / 0.553), darker; about "
                         "300 s per epoch on full-size SICE (JPEG decoding bound, no cache)"),
)
"""Small: Adam 1e-4 (weight decay 1e-4), clip 0.1, batch 8, 1000 epochs, 512 crops with flips, rotation and gamma."""

SELF_DACE_PP_TINY_RECIPE = TrainRecipe(
    loss     = lambda: SelfDACELoss(exposure_weight=5.0, alpha_tv_weight=1e5, beta_tv_weight=1e5,
                                    local_color_weight=1000.0, global_color_weight=10.0, **_PP_LOSS),  # type: ignore[arg-type]
    step     = _tiny_step,
    defaults = _DEFAULTS | {"crop": 256, "model_args": {"variant": "tiny"}},
    source   = "John-Wendell/Self-DACE codes_SelfDACE/new_version/stage_1_small_lit/train_1stage.py, dataloader.py "
               "(ec0c033)",
    notes    = _NOTES + ("; no other augmentation. Retrain to epoch 100 (2026-12-05): LOL-v1 17.42 / 0.604 RGB "
                         "SSIM (release 17.65 / 0.605); about 290 s per epoch on full-size SICE (no cache)"),
)
"""Tiny: as Small but 256 crops without augmentation, and its own loss weights."""
