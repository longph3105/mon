"""Tests for ``mon.models.denoise.bm3d``: PSNR parity with the authors' package, and behavior."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from mon.models.denoise.bm3d import BM3D, _haar_matrix, _match, _reference_grid, bm3d
from mon.models.registry import MODELS, load

_spec = importlib.util.spec_from_file_location("bm3d_reference", Path(__file__).with_name("bm3d_reference.py"))
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
clean_image, noisy_image, psnr, SIGMAS = _ref.clean_image, _ref.noisy_image, _ref.psnr, _ref.SIGMAS

# PSNR against the clean image of the authors' package (``bm3d.bm3d`` for gray, ``bm3d.bm3d_rgb`` for color):
# the hard-thresholding (basic) estimate and the final one. Output of ``bm3d_reference.py``.
# Generated with bm3d 4.0.3 (bm4d 4.2.5) and numpy 2.5.5.
REFERENCE: dict = {
    "c1_s0.05": {"basic": 35.43382229633478, "final": 35.42573585385851},
    "c1_s0.15": {"basic": 26.922815247378843, "final": 27.83949264013769},
    "c3_s0.05": {"basic": 35.21842832248151, "final": 34.56744086720175},
    "c3_s0.15": {"basic": 27.09328820282881, "final": 27.744697154092336},
}


# --- Parity with the authors' package ---

@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("sigma", SIGMAS)
def test_psnr_matches_reference_package(channels: int, sigma: float):
    noisy = torch.from_numpy(noisy_image(channels, sigma)).permute(2, 0, 1)
    clean = clean_image(channels)
    ref   = REFERENCE[f"c{channels}_s{sigma}"]
    basic = bm3d(noisy, sigma, wiener=False).permute(1, 2, 0).numpy()
    final = bm3d(noisy, sigma).permute(1, 2, 0).numpy()
    assert psnr(basic, clean) == pytest.approx(ref["basic"], abs=0.15)
    # Measured: -0.30 dB for gray at sigma 0.05, otherwise within 0.07 dB (module docstring).
    assert -0.35 < psnr(final, clean) - ref["final"] < 0.15


# --- Behavior ---

def test_haar_matrix_is_orthonormal():
    for n in (1, 2, 4, 32):
        h = _haar_matrix(n, torch.float64, torch.device("cpu"))
        assert torch.allclose(h @ h.T, torch.eye(n, dtype=torch.float64), atol=1e-12)
        assert torch.allclose(h[0], torch.full((n,), n**-0.5, dtype=torch.float64))  # DC first


def test_reference_grid_covers_the_image():
    rows, cols = _reference_grid(20, 17, torch.device("cpu"))
    assert sorted(set(rows.tolist())) == [0, 3, 6, 9, 12]
    assert sorted(set(cols.tolist())) == [0, 3, 6, 9]
    assert rows.numel() == 5 * 4


def test_match_finds_a_repeated_block_and_rounds_groups_to_powers_of_2():
    g     = torch.Generator().manual_seed(0)
    guide = torch.rand(40, 40, generator=g, dtype=torch.float64)
    guide[18:26, 20:28] = guide[2:10, 5:13]                            # exact copy of the block at (2, 5)
    rows, cols, size = _match(guide, torch.tensor([2]), torch.tensor([5]), 16, 1e-9)
    assert (rows[0, :2].tolist(), cols[0, :2].tolist()) == ([2, 18], [5, 20])  # itself, then its copy
    assert size.tolist() == [2]
    _, _, size = _match(guide, torch.tensor([2]), torch.tensor([5]), 16, 1e9)  # everything matches
    assert size.tolist() == [16]


def test_denoising_reduces_error_and_constant_image_is_fixed():
    g     = torch.Generator().manual_seed(0)
    clean = torch.linspace(0.2, 0.8, 48).expand(1, 3, 40, 48).clone()
    noisy = clean + 0.1 * torch.randn(clean.shape, generator=g)
    out   = BM3D(sigma=0.1)(noisy)
    assert (out - clean).square().mean() < (noisy - clean).square().mean() / 10
    flat = torch.full((1, 1, 16, 16), 0.4)
    assert torch.allclose(bm3d(flat, 0.1), flat, atol=1e-3)  # the Wiener gain shrinks the DC slightly


def test_batch_items_are_independent_and_shapes_and_dtypes_kept():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(2, 3, 24, 30, generator=g)
    out = bm3d(x, 0.1)
    assert out.shape == x.shape and out.dtype == torch.float32
    assert torch.allclose(out[1], bm3d(x[1], 0.1), atol=1e-6)
    assert bm3d(x.double(), 0.1).dtype == torch.float64
    assert bm3d(x.half(), 0.1).dtype == torch.float16
    gray = bm3d(x[:, :1], 0.1)
    assert gray.shape == (2, 1, 24, 30)
    plain = bm3d(x, 0.1, color=False)                                  # channels filtered as they are
    assert not torch.allclose(plain, out)


def test_errors():
    with pytest.raises(ValueError, match="sigma"):
        bm3d(torch.rand(1, 1, 16, 16), 0)
    with pytest.raises(ValueError, match="at least 8"):
        bm3d(torch.rand(1, 1, 7, 16), 0.1)
    with pytest.raises(ValueError, match="must be"):
        bm3d(torch.rand(16, 16), 0.1)
    with pytest.raises(TypeError):
        bm3d(torch.zeros(1, 1, 16, 16, dtype=torch.uint8), 0.1)


def test_no_gradients():
    x = torch.rand(1, 1, 16, 16, requires_grad=True)
    assert not bm3d(x, 0.1).requires_grad


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    x   = torch.from_numpy(noisy_image(3, 0.15)).permute(2, 0, 1)[None]
    cpu = bm3d(x, 0.15)
    gpu = bm3d(x.cuda(), 0.15).cpu()
    assert psnr(gpu.numpy(), cpu.numpy()) > 60


def test_registry_and_load():
    entry = MODELS.entry("bm3d")
    assert entry.obj is BM3D and entry.meta["arch"] == "bm3d"
    model = load("bm3d", sigma=0.05, wiener=False)
    assert isinstance(model, BM3D) and model.sigma == 0.05 and not model.wiener
    assert np.isfinite(model(torch.rand(1, 3, 16, 16)).numpy()).all()
