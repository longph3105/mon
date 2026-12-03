"""Tests for ``mon.models.lle.zero_dce_tiny`` (no official code: the paper's parameter counts and the losses)."""

import pytest
import torch
from torch import nn

from mon.models.lle.zero_dce import ZeroDCELoss, _DSConv
from mon.models.lle.zero_dce_tiny import (
    ZERO_DCE_TINY_RECIPE, ChannelConsistencyLoss, GhostModule, ZeroDCETiny, ZeroDCETinyLoss,
)
from mon.models.registry import load
from mon.runners.trainer import resolve_train_config


def _count(*modules: nn.Module) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())


def test_parameter_count_matches_the_paper():
    assert _count(ZeroDCETiny()) == 2731  # its Table 1


def test_ablation_counts_follow_the_same_reading():
    """The paper's "Only Ghost module" (5,331) and "Only CSPNet structure" (5,153) under this layout."""
    ghost_only = [GhostModule(3, 32), *[GhostModule(32, 32) for _ in range(3)],
                  *[GhostModule(64, 32) for _ in range(2)], _DSConv(64, 3)]
    csp_only = [_DSConv(3, 32), *[_DSConv(16, 16) for _ in range(3)], *[_DSConv(32, 16) for _ in range(2)],
                _DSConv(32, 32), _DSConv(48, 3)]
    assert _count(*ghost_only) == 5331 and _count(*csp_only) == 5153


@pytest.mark.parametrize("scale", [1.0, 12.0])
def test_forward_shapes_and_range(scale: float):
    model = ZeroDCETiny(scale_factor=scale).eval()
    x = torch.rand(2, 3, 60, 84)
    with torch.no_grad():
        out = model(x)
    assert out["enhanced"].shape == out["curve"].shape == x.shape
    assert out["enhanced"].min() >= 0 and out["enhanced"].max() <= 1
    assert out["curve"].abs().max() <= 1


def test_invalid_arguments():
    with pytest.raises(ValueError, match="scale_factor"):
        ZeroDCETiny(scale_factor=0.5)
    with pytest.raises(ValueError, match="smaller than"):
        ZeroDCETiny(scale_factor=12)(torch.rand(1, 3, 8, 64))
    with pytest.raises(ValueError, match="even"):
        GhostModule(4, 5)


def test_channel_consistency_is_zero_for_the_input_and_positive_otherwise():
    x = torch.rand(2, 3, 16, 16)
    loss = ChannelConsistencyLoss(reduction="none")
    assert torch.allclose(loss(x, x), torch.zeros(2), atol=1e-7)
    assert torch.allclose(loss(x, x + 0.3), torch.zeros(2), atol=1e-6)  # differences unchanged by an offset
    y = x.clone()
    y[:, 0] = y[:, 0].flip(-1)
    assert (loss(x, y) > 0).all()


def test_tiny_loss_adds_the_channel_term_to_zero_dce_pp():
    x = torch.rand(2, 3, 32, 32) * 0.3
    out = ZeroDCETiny()(x)
    terms = ZeroDCETinyLoss().terms(out["enhanced"], out["curve"], x)
    base = ZeroDCELoss(tv_weight=1600.0).terms(out["enhanced"], out["curve"], x)
    assert set(terms) == {*base, "channel"}
    for k, v in base.items():
        assert torch.equal(terms[k], v), k
    want = 5 * ChannelConsistencyLoss()(x, out["enhanced"])
    assert torch.allclose(terms["channel"], want)


def test_recipe_and_registry():
    cfg = resolve_train_config({"model": "zero_dce_tiny"})
    assert (cfg.data, cfg.resize, cfg.batch_size, cfg.epochs) == ("sice_me", [512, 512], 8, 100)
    assert (cfg.optimizer.lr, cfg.optimizer.weight_decay, cfg.grad_clip) == (1e-3, 0.0, None)
    assert cfg.model_args == {"scale_factor": 1.0} and ZERO_DCE_TINY_RECIPE.init is None
    assert isinstance(load("zero_dce_tiny", weights=None), ZeroDCETiny)
