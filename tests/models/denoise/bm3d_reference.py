"""Reference inputs and scores for the BM3D parity test (no ``mon`` or ``torch`` imports).

Regenerate ``REFERENCE`` in ``test_bm3d.py`` with the authors' package (Linux x86-64, macOS, or Windows):

    uv run --no-project --with bm3d==4.0.3 --with bm4d==4.2.5 python -I tests/models/denoise/bm3d_reference.py
"""

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

_fmt_spec = importlib.util.spec_from_file_location(
    "reference_format", Path(__file__).parents[2] / "reference_format.py",
)
assert _fmt_spec is not None and _fmt_spec.loader is not None
_fmt = importlib.util.module_from_spec(_fmt_spec)
_fmt_spec.loader.exec_module(_fmt)
format_literal = _fmt.format_literal

SIZE   = (72, 88)
SIGMAS = (0.05, 0.15)


def clean_image(channels: int) -> np.ndarray:
    """``[H, W, C]`` in ``[0, 1]``: smooth waves plus a checkerboard of 16-pixel squares (edges to keep)."""
    h, w = SIZE
    i, j = np.arange(h)[:, None], np.arange(w)[None, :]
    out  = np.empty((h, w, channels))
    for c in range(channels):
        waves       = 0.3 * np.sin(0.15 * (c + 1) * i + 0.1 * j) * np.cos(0.07 * j - 0.05 * c * i)
        out[..., c] = 0.5 + waves + 0.15 * ((i // 16 + j // 16 + c) % 2)
    return np.clip(out, 0, 1)


def noisy_image(channels: int, sigma: float) -> np.ndarray:
    """``clean_image`` plus white Gaussian noise (seeded, not clipped)."""
    return clean_image(channels) + sigma * np.random.default_rng(0).standard_normal((*SIZE, channels))


def psnr(x: np.ndarray, ref: np.ndarray) -> float:
    return float(-10 * np.log10(np.mean((x - ref) ** 2)))


def main() -> None:
    import bm3d
    from bm3d import BM3DStages

    result: dict[str, Any] = {}
    for channels in (1, 3):
        for sigma in SIGMAS:
            clean, noisy = clean_image(channels), noisy_image(channels, sigma)
            if channels == 1:
                basic = bm3d.bm3d(noisy[..., 0], sigma, stage_arg=BM3DStages.HARD_THRESHOLDING)
                final = bm3d.bm3d(noisy[..., 0], sigma)
                ref   = clean[..., 0]
            else:
                basic = _rgb_basic(bm3d, noisy, sigma)
                final = bm3d.bm3d_rgb(noisy, sigma)
                ref   = clean
            result[f"c{channels}_s{sigma}"] = {"basic": psnr(basic, ref), "final": psnr(final, ref)}
    print(f"# Generated with bm3d 4.0.3 (bm4d 4.2.5) and numpy {np.__version__}.")
    print(format_literal("REFERENCE", result))


def _rgb_basic(bm3d: Any, noisy: np.ndarray, sigma: float) -> np.ndarray:
    """``bm3d.bm3d_rgb`` (opponent colors, scalar ``sigma``) with hard thresholding only: its own steps,
    since it has no ``stage_arg``."""
    opp, o_max, o_min, scale, _ = bm3d.rgb_to(noisy, "opp")
    basic = bm3d.bm3d(opp, sigma * np.sqrt(scale), stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING)
    return bm3d.rgb_to(basic, "opp", True, o_max, o_min)[0]


if __name__ == "__main__":
    main()
