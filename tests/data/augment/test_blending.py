"""Tests for ``mon.data.augment.blending``."""

import pytest
import torch

from mon.data.augment.blending import AlphaBlend, GaussianBlend, HistogramMatch, PoissonBlend, match_histograms


def _paste(blend, canvas=None, patch=None, alpha=None, top=4, left=4):
    canvas = torch.zeros(3, 16, 16) if canvas is None else canvas
    patch  = torch.ones(3, 8, 8) if patch is None else patch
    alpha  = torch.ones(8, 8) if alpha is None else alpha
    return blend(canvas, patch, alpha, top, left)


def test_alpha_blend_soft_and_hard():
    alpha = torch.full((8, 8), 0.75)
    soft = _paste(AlphaBlend(), alpha=alpha)
    assert float(soft[0, 5, 5]) == pytest.approx(0.75) and float(soft[0, 0, 0]) == 0
    hard = _paste(AlphaBlend(hard=True), alpha=alpha)
    assert float(hard[0, 5, 5]) == 1.0


def test_gaussian_blend_feathers_inward_only():
    out = _paste(GaussianBlend(sigma=1.5))
    outside = torch.ones(16, 16, dtype=torch.bool)
    outside[4:12, 4:12] = False
    assert float(out[:, outside].abs().max()) == 0.0
    assert 0 < float(out[0, 4, 4]) < float(out[0, 8, 8]) <= 1.0


def test_gaussian_blend_relative_and_zero():
    assert torch.equal(_paste(GaussianBlend(sigma=0.0)), _paste(AlphaBlend()))
    out = _paste(GaussianBlend(sigma=0.1, relative=True))
    assert float(out[0, 4, 4]) < 1.0


def test_poisson_blend_changes_only_masked_pixels():
    torch.manual_seed(0)
    canvas = torch.rand(3, 32, 32) * 0.2 + 0.4
    before = canvas.clone()
    alpha  = torch.zeros(10, 10)
    alpha[2:8, 2:8] = 1
    out = PoissonBlend()(canvas, torch.ones(3, 10, 10) * 0.9, alpha, 10, 10)
    changed = (out - before).abs().sum(0) > 1e-6
    allowed = torch.zeros(32, 32, dtype=torch.bool)
    allowed[12:18, 12:18] = True
    assert bool(changed.any()) and not bool((changed & ~allowed).any())


def test_poisson_blend_falls_back_at_the_border_and_for_gray():
    out = _paste(PoissonBlend(), top=0, left=0)
    assert float(out[0, 0, 0]) == 1.0  # AlphaBlend fallback
    gray = PoissonBlend()(torch.full((1, 32, 32), 0.5), torch.ones(1, 8, 8), torch.ones(8, 8), 10, 10)
    assert gray.shape == (1, 32, 32)
    with pytest.raises(ValueError, match="mode"):
        PoissonBlend("seamless")  # type: ignore[arg-type]


def test_match_histograms_maps_quantiles_and_respects_masks():
    src = torch.linspace(0, 1, 16).reshape(1, 4, 4)
    ref = torch.linspace(0.2, 0.4, 100).reshape(1, 10, 10)
    out = match_histograms(src, ref)
    assert float(out.min()) == pytest.approx(0.2) and float(out.max()) == pytest.approx(0.4)
    assert bool((out.flatten().diff() >= 0).all())  # order kept
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0] = True
    masked = match_histograms(src, ref, source_mask=mask)
    assert torch.equal(masked[:, 1:], src[:, 1:])
    with pytest.raises(ValueError, match="channel"):
        match_histograms(torch.rand(3, 2, 2), torch.rand(1, 2, 2))


def test_histogram_match_darkens_bright_patch_and_strength():
    canvas = torch.full((3, 16, 16), 0.1)
    full = _paste(HistogramMatch(), canvas=canvas.clone(), patch=torch.full((3, 8, 8), 0.9))
    half = _paste(HistogramMatch(strength=0.5), canvas=canvas.clone(), patch=torch.full((3, 8, 8), 0.9))
    assert float(full[0, 8, 8]) == pytest.approx(0.1) and float(half[0, 8, 8]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="context"):
        HistogramMatch(context=0.5)
