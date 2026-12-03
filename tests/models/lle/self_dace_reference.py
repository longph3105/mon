"""Reference values for the Self-DACE parity tests, from the official code (no ``mon`` imports).

Run as a script to regenerate ``OFFICIAL`` in ``test_self_dace.py``: the released weights through the
official ``light_net`` and ``denoise_net``, and the official loss terms (weighted as in
``train_1stage.py`` and ``train_2stage.py``) on fixed tensors. Needs ``pytorch_msssim`` (the stage-II
SSIM), e.g. with uv:

    uv run --with pytorch-msssim python -I tests/models/lle/self_dace_reference.py \\
        <Self-DACE>/codes_SelfDACE/old_version
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch

_fmt_spec = importlib.util.spec_from_file_location(
    "reference_format", Path(__file__).parents[2] / "reference_format.py",
)
assert _fmt_spec is not None and _fmt_spec.loader is not None
_fmt = importlib.util.module_from_spec(_fmt_spec)
_fmt_spec.loader.exec_module(_fmt)
format_literal = _fmt.format_literal

STATS_INDICES = (0, 7, 101, 523, 1000, 2047, -1)


def reference_input(batch: int = 2, h: int = 24, w: int = 36) -> torch.Tensor:
    """Deterministic low-light-like images in ``[0.02, 0.5]`` (no RNG: identical on every machine)."""
    i = torch.arange(h, dtype=torch.float64)[:, None]
    j = torch.arange(w, dtype=torch.float64)[None, :]
    out = torch.empty(batch, 3, h, w, dtype=torch.float64)
    for b in range(batch):
        for c in range(3):
            wave = torch.sin(0.37 * (c + 1) * i + 0.23 * (b + 1) * j + 1.1 * c) * torch.cos(0.11 * j - 0.29 * i)
            out[b, c] = 0.02 + 0.24 * (1 + wave) * (0.6 + 0.2 * c)
    return out.float().clamp(0.02, 0.5)


def loss_inputs() -> dict[str, torch.Tensor]:
    """Fixed tensors for the loss terms: an image, an "output", curve parameters, a denoised/reference pair."""
    x = reference_input()
    i = torch.arange(21 * 24 * 36, dtype=torch.float32).view(1, 21, 24, 36)
    alpha = torch.tanh(torch.sin(0.013 * i) + 0.1 * x.repeat(1, 7, 1, 1))
    beta  = 0.75 + 0.25 * torch.cos(0.007 * i).expand(2, -1, -1, -1)
    out   = (x.sqrt() * torch.tensor([1.0, 0.9, 1.1]).view(1, 3, 1, 1)).clamp(0, 1)
    return {"image": x, "enhanced": out, "alpha": alpha, "beta": beta,
            "denoised": (out + 0.05 * torch.sin(7 * x)).clamp(0, 1), "reference": out}


def stats(t: torch.Tensor) -> dict[str, Any]:
    """Shape, float64 sum and sum of squares, and values at fixed flat indices."""
    flat = t.detach().double().flatten()
    return {
        "shape" : list(t.shape),
        "sum"   : flat.sum().item(),
        "sumsq" : (flat**2).sum().item(),
        "values": [flat[k].item() for k in STATS_INDICES],
    }


def _module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(code_dir: str) -> dict[str, Any]:
    from pytorch_msssim import ssim

    root = Path(code_dir)
    m1, l1 = _module(root / "stage1/model.py", "sd_model1"), _module(root / "stage1/Myloss.py", "sd_loss1")
    m2, l2 = _module(root / "stage2/model.py", "sd_model2"), _module(root / "stage2/Myloss.py", "sd_loss2")

    light, denoise = m1.light_net().eval(), m2.denoise_net().eval()
    light.load_state_dict(torch.load(root / "stage1/snapshots_light/pre_train_1.pth", weights_only=True))
    denoise.load_state_dict(torch.load(root / "stage2/snapshots_denoise/pre_train_2.pth", weights_only=True)["net"])
    x = reference_input()
    with torch.no_grad():
        enhanced, alpha, beta = light(x)
        final = denoise(enhanced)

    t = loss_inputs()
    exp, smo, locl, gcol = l1.L_exp(4, 0.8), l1.L_SMO(), l1.L_localcolor(), l1.L_color()
    stage1 = {
        "exposure"    : 5 * torch.mean(exp(t["enhanced"], t["image"])),
        "alpha_tv"    : 1000 * smo(t["alpha"]),
        "beta_tv"     : 5000 * smo(t["beta"]),
        "local_color" : 1000 * torch.mean(locl(t["enhanced"], t["image"])),
        "global_color": 1500 * torch.mean(gcol(t["enhanced"])),
    }
    gra, smo2 = l2.L_gradient(), l2.L_SMO()
    stage2 = {
        "ssim"    : 10 * torch.mean(1 - ssim(t["denoised"], t["reference"])),
        "gradient": 40 * torch.mean(gra(t["denoised"], t["reference"])),
        "tv"      : 1 * torch.mean(smo2(t["denoised"])),
    }
    return {
        "light"   : stats(enhanced),
        "alpha"   : stats(alpha),
        "beta"    : stats(beta),
        "enhanced": stats(final),
        "stage1_terms": {k: v.item() for k, v in stage1.items()},
        "stage2_terms": {k: v.item() for k, v in stage2.items()},
        # pytorch_msssim at data_range=1, where SSIM varies (the official default 255 makes it nearly 1)
        "ssim_data_range_1": ssim(t["denoised"], t["reference"], data_range=1, size_average=False).tolist(),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"# Generated from the official code (old_version) with torch {torch.__version__}.")
    print(format_literal("OFFICIAL", main(sys.argv[1])))
