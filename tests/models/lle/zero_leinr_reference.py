"""Reference values for the Zero-LEINR parity tests, from the official code (no ``mon`` imports). Needs CUDA.

Run as a script to regenerate ``OFFICIAL`` in ``test_zero_leinr.py``:

Packages the used code never calls are stubbed when missing (``torchinfo``, ``skimage``, ``cv2``).

- ``arch_enhance_net.enhance_net_nopool`` (both branches) and ``arch_unet.UNet`` with ``fixed_params``, on
  ``reference_input``: the official ``test()`` pipeline (fuse, clamp, 8-bit rounding, square reflect pad,
  denoise, crop), as tensors;
- ``train.py``'s loss terms on the same input (no noise): branch 1 (``L_TV``, ``L_spa``, ``L_color``, ``L_exp``),
  branch 2 (``L_color_angle`` in place of ``L_color``), and the denoiser's ``loss_rec`` and ``loss_reg`` at epoch 3
  of 10 on a 64 × 64 input, with the masks of ``utils.generate_mask_pair`` (recorded as pair ids, one digit
  string per row of 2 × 2 cells).

    uv run python -I tests/models/lle/zero_leinr_reference.py <Zero-LEINR checkout>
"""

import importlib.util
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch

_here = Path(__file__).parent


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_fmt = _load(_here.parents[1] / "reference_format.py", "reference_format")
_sd  = _load(_here / "self_dace_reference.py", "self_dace_reference")
format_literal, reference_input, stats = _fmt.format_literal, _sd.reference_input, _sd.stats

PAIRS = [[0, 1], [0, 2], [1, 3], [2, 3], [1, 0], [2, 0], [3, 1], [3, 2]]
EPOCH, EPOCHS = 3, 10
DENOISE_SIZE = 64


def fixed_params(module: torch.nn.Module, offset: int = 0) -> None:
    """Deterministic parameters by name order (``offset`` shifts the waves): weights ``sin`` waves scaled by
    ``1/sqrt(fan_in)``, biases ±0.05."""
    with torch.no_grad():
        for k, (_, p) in enumerate(sorted(module.named_parameters())):
            i = torch.arange(p.numel(), dtype=torch.float64)
            wave = torch.sin(0.7 * i + 1.3 * k + 0.9 * offset) * torch.cos(0.11 * i - 0.5 * k + 0.4 * offset)
            scale = 0.05 if p.ndim == 1 else 1.0 / math.sqrt(p[0].numel())
            p.copy_((scale * wave).view(p.shape).float())


def pair_ids(mask1: torch.Tensor, mask2: torch.Tensor, n: int, h: int, w: int) -> torch.Tensor:
    """The pair id per 2×2 cell of ``generate_mask_pair``'s masks: ``[n, h // 2, w // 2]``."""
    a = mask1.view(n, h // 2, w // 2, 4).int().argmax(-1)
    b = mask2.view(n, h // 2, w // 2, 4).int().argmax(-1)
    table = torch.full((4, 4), -1, dtype=torch.long, device=a.device)
    for k, (i, j) in enumerate(PAIRS):
        table[i, j] = k
    return table[a, b]


def _denoise_official(denoiser: Any, fused: torch.Tensor) -> torch.Tensor:
    """``train.test()`` from ``fused`` on: clamp, round to uint8, ``np.pad`` reflect to a square, U-Net, crop."""
    outs = []
    for f in fused:
        im = f.permute(1, 2, 0).cpu().clamp(0, 1).numpy()
        im = np.clip(im * 255.0 + 0.5, 0, 255).astype(np.uint8)
        h, w = im.shape[:2]
        side = (max(h, w) + 31) // 32 * 32
        im = np.pad(im, [[0, side - h], [0, side - w], [0, 0]], "reflect")
        x = torch.from_numpy(im).permute(2, 0, 1).float().div(255).unsqueeze(0).to(fused.device)  # ToTensor
        outs.append(denoiser(x)[:, :, :h, :w])
    return torch.cat(outs)


def _stub_missing() -> None:
    """Stub imports the used code never calls (``torchinfo.summary``, ``skimage``'s ``slic``, ``cv2``)."""
    for name, attrs in (("torchinfo", ["summary"]), ("skimage", []), ("skimage.segmentation", ["slic"]),
                        ("cv2", [])):
        try:
            importlib.import_module(name)
        except ImportError:
            mod = types.ModuleType(name)
            for a in attrs:
                setattr(mod, a, None)
            sys.modules[name] = mod


def main(code_dir: str) -> dict[str, Any]:
    root, dev = Path(code_dir), torch.device("cuda")
    sys.path.insert(0, str(root))
    _stub_missing()
    arch, unet = _load(root / "arch_enhance_net.py", "arch_enhance_net"), _load(root / "arch_unet.py", "arch_unet")
    myloss, utils = _load(root / "Myloss.py", "Myloss"), _load(root / "utils.py", "zl_utils")
    b1, b2, den = arch.enhance_net_nopool().to(dev), arch.enhance_net_nopool().to(dev), unet.UNet().to(dev)
    for offset, m in enumerate((b1, b2, den)):
        fixed_params(m, offset)
    x = reference_input().to(dev)
    result: dict[str, Any] = {}
    with torch.no_grad():
        _, e1, a1 = b1(x, "val")
        _, e2, a2 = b2(x, "val")
        fused = torch.nn.functional.normalize(e2, dim=1) * torch.norm(e1, dim=1).unsqueeze(1)
        result["fused"]    = stats(fused)
        result["enhanced"] = stats(_denoise_official(den, fused))
        l_spa, l_exp, l_tv = myloss.L_spa(), myloss.L_exp(16, 0.6), myloss.L_TV()
        l_col, l_angle     = myloss.L_color(), myloss.L_color_angle()
        result["branch_1"] = {
            "smoothness": (200 * l_tv(a1)).item(), "spatial": torch.mean(l_spa(e1, x)).item(),
            "color": (5 * torch.mean(l_col(e1))).item(), "exposure": (10 * torch.mean(l_exp(e1))).item(),
        }
        result["branch_2"] = {
            "smoothness": (200 * l_tv(a2)).item(), "spatial": torch.mean(l_spa(e2, x)).item(),
            "exposure": (10 * torch.mean(l_exp(e2))).item(), "angle": (0.5 * l_angle(x, e2)).item(),
        }
        x64 = reference_input(2, DENOISE_SIZE, DENOISE_SIZE).to(dev)  # the U-Net needs multiples of 32
        e1, e2 = b1(x64, "val")[1], b2(x64, "val")[1]
        fused = torch.nn.functional.normalize(e2, dim=1) * torch.norm(e1, dim=1).unsqueeze(1)
        mask1, mask2 = utils.generate_mask_pair(fused)
        sub1, sub2   = utils.generate_subimages(fused, mask1), utils.generate_subimages(fused, mask2)
        denoised     = den(fused)
        d1, d2       = utils.generate_subimages(denoised, mask1), utils.generate_subimages(denoised, mask2)
        out, lam     = den(sub1), EPOCH / EPOCHS * 2.0
        diff         = out - sub2
        n, _, h, w   = fused.shape
        result["denoise"] = {
            "pairs": ["".join(map(str, row)) for row in pair_ids(mask1, mask2, n, h, w).flatten(0, 1).tolist()],
            "sub1": stats(sub1),
            "rec": torch.mean(diff**2).item(),
            "reg": (lam * torch.mean((diff - (d1 - d2)) ** 2)).item(),
        }
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"# Generated from the official code (nycu-acm/Zero-LEINR) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1])))
