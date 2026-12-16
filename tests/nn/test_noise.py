"""Tests for ``mon.nn.noise``."""

import pytest
import torch
from torch.nn import functional as F

from mon.nn.noise import NoiseMap, SNRMap, estimate_sigma, noise_map, snr_map


def noisy(sigma, shape=(1, 1, 256, 256), level=0.5, seed=0, dtype=torch.float32):
    gen = torch.Generator().manual_seed(seed)
    return level + sigma * torch.randn(shape, generator=gen, dtype=dtype)


@pytest.mark.parametrize("method", ["mad", "mean"])
@pytest.mark.parametrize("sigma", [0.01, 0.05, 0.2])
def test_known_gaussian_sigma(method, sigma):
    assert estimate_sigma(noisy(sigma), method).item() == pytest.approx(sigma, rel=0.03)


@pytest.mark.parametrize("method", ["mad", "mean"])
def test_linear_gradient_does_not_count(method):
    ramp = torch.linspace(0, 1, 256).view(1, 1, 1, -1) + torch.linspace(0, 1, 256).view(1, 1, -1, 1)
    assert estimate_sigma(ramp, method).item() < 1e-6
    assert estimate_sigma(ramp + noisy(0.05, level=0), method).item() == pytest.approx(0.05, rel=0.03)


def test_mad_ignores_sparse_edges():
    image = noisy(0.02)
    image[..., 64:192, 64:192] += 0.4
    mad, mean = estimate_sigma(image, "mad").item(), estimate_sigma(image, "mean").item()
    assert mad == pytest.approx(0.02, rel=0.05) and mean > mad


def test_rgb_gives_luma_sigma():
    gray = noisy(0.05)
    assert torch.allclose(estimate_sigma(gray.expand(-1, 3, -1, -1)), estimate_sigma(gray), atol=1e-6)
    independent = estimate_sigma(noisy(0.05, (1, 3, 256, 256))).item()
    assert independent == pytest.approx(0.05 * (0.299 ** 2 + 0.587 ** 2 + 0.114 ** 2) ** 0.5, rel=0.03)


def test_residual_is_the_documented_filter():
    image  = torch.rand(1, 1, 20, 30, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    kernel = torch.tensor([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=torch.float64).view(1, 1, 3, 3) / 6
    r      = F.conv2d(image, kernel)
    assert torch.allclose(estimate_sigma(image, "mean"), (torch.pi / 2) ** 0.5 * r.abs().mean().view(1))
    assert torch.allclose(noise_map(image, 1)[..., 1:-1, 1:-1], (torch.pi / 2) ** 0.5 * r.abs())


@pytest.mark.parametrize("level", [0.0, 0.3, 1.0])
def test_flat_image(level):
    image = torch.full((2, 3, 32, 40), level)
    assert estimate_sigma(image, "mad").abs().max() < 1e-6
    assert estimate_sigma(image, "mean").abs().max() < 1e-6
    assert noise_map(image).abs().max() < 1e-6
    snr = snr_map(image)
    assert snr.isfinite().all() and torch.allclose(snr, torch.full_like(snr, level / 1e-4), rtol=0.02)


def test_dark_8bit_image():
    # Mostly clipped to black: over half of the residuals are 0, so the median is too; the mean still sees noise.
    image = (noisy(1.0, level=-1.0).round().clamp(0, 255)) / 255
    assert estimate_sigma(image, "mad").item() == 0
    assert estimate_sigma(image, "mean").item() > 0
    assert noise_map(image).max() > 0 and snr_map(image).isfinite().all()
    # Dark but not clipped: 8-bit rounding alone does not break either estimate.
    image = (noisy(3.0, level=15.0).round().clamp(0, 255)) / 255
    for method in ("mad", "mean"):
        assert estimate_sigma(image, method).item() * 255 == pytest.approx(3.0, rel=0.1)


def test_noise_map_follows_the_local_level():
    image = noisy(0.01, (1, 1, 128, 256))
    image[..., 128:] = noisy(0.05, (1, 1, 128, 128), seed=1)
    out = noise_map(image)
    assert out.shape == (1, 1, 128, 256)
    assert out[..., :112].mean().item() == pytest.approx(0.01, rel=0.05)
    assert out[..., 144:].mean().item() == pytest.approx(0.05, rel=0.05)
    border = torch.cat([out[..., 144:][..., 0, :].flatten(), out[..., -1].flatten()])
    assert border.mean().item() == pytest.approx(0.05, rel=0.1)         # no bias at the borders


def test_snr_map_is_lower_where_darker():
    image = noisy(0.02, (1, 3, 64, 128), level=0.1)
    image[..., 64:] += 0.6
    out = snr_map(image)
    assert out.shape == (1, 1, 64, 128) and (out > 0).float().mean() > 0.99
    assert out[..., 68:].median() > 3 * out[..., :60].median()


@pytest.mark.parametrize("fn", [estimate_sigma, lambda x: estimate_sigma(x, "mean"), noise_map, snr_map])
def test_batch_equals_single_images(fn):
    batch = torch.cat([noisy(s, (1, 3, 48, 64), seed=i) for i, s in enumerate((0.01, 0.05, 0.2))])
    out   = fn(batch)
    assert out.shape[0] == 3
    assert torch.allclose(out, torch.cat([fn(x[None]) for x in batch]), rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_dtype_is_kept(dtype):
    image = noisy(0.05, (1, 3, 64, 64)).to(dtype)
    for out in (estimate_sigma(image), estimate_sigma(image, "mean"), noise_map(image), snr_map(image)):
        assert out.dtype == dtype and out.isfinite().all()


def test_small_images_and_modules():
    image = torch.rand(1, 3, 3, 4, generator=torch.Generator().manual_seed(0))
    assert estimate_sigma(image).shape == (1,) and noise_map(image).shape == (1, 1, 3, 4)
    image = noisy(0.05, (2, 3, 32, 32))
    assert torch.equal(NoiseMap(7)(image), noise_map(image, 7))
    assert torch.equal(SNRMap(3, 1e-3)(image), snr_map(image, 3, 1e-3))
    assert not list(NoiseMap().parameters()) + list(SNRMap().parameters())


def test_bad_inputs():
    image = torch.rand(1, 3, 8, 8)
    with pytest.raises(ValueError, match="method"):
        estimate_sigma(image, "median")
    with pytest.raises(ValueError, match="shape"):
        estimate_sigma(image[0])
    with pytest.raises(ValueError, match="shape"):
        snr_map(torch.rand(1, 4, 8, 8))
    with pytest.raises(ValueError, match="3 × 3"):
        noise_map(image[..., :2])
    with pytest.raises(TypeError, match="floating"):
        estimate_sigma((image * 255).to(torch.uint8))
    for window in (0, 4):
        with pytest.raises(ValueError, match="window"):
            NoiseMap(window)
        with pytest.raises(ValueError, match="window"):
            snr_map(image, window)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fn", [estimate_sigma, lambda x: estimate_sigma(x, "mean"), noise_map, snr_map])
def test_cuda_equals_cpu(fn):
    image = noisy(0.05, (2, 3, 200, 301))
    assert torch.allclose(fn(image.cuda()).cpu(), fn(image), rtol=1e-3, atol=1e-6)
