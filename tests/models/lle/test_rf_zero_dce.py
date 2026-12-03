"""Tests for ``mon.models.lle.rf_zero_dce``: the three modes against Zero-DCE, and the training step.

No code was released, so the modes are checked against the paper's definitions written out with
``ZeroDCE``: forward is Zero-DCE; backward is ``1 − ZeroDCE(1 − I)`` ("way 1"), which the paper shows
equals applying the negated maps to ``I`` ("way 2"); fused interleaves forward and negated backward
curves (its Fig. 5).
"""

import pytest
import torch

from mon.models.lle.rf_zero_dce import RF_ZERO_DCE_RECIPE, RFZeroDCE
from mon.models.lle.zero_dce import ZERO_DCE_RECIPE, ZeroDCE, ZeroDCE_Weights, apply_curves
from mon.models.registry import MODELS, load


def released() -> dict:
    try:
        return ZeroDCE_Weights.SICE_ME.weights.load_state_dict(download=False)
    except FileNotFoundError as err:
        pytest.skip(f"released weights not available: {err}")


def _pair(mode: str, seed: int = 0) -> tuple[RFZeroDCE, ZeroDCE]:
    torch.manual_seed(seed)
    base = ZeroDCE().eval()
    rf   = RFZeroDCE(mode=mode).eval()  # type: ignore[arg-type]
    rf.load_state_dict(base.state_dict())  # strict: same parameter names
    return rf, base


def test_forward_mode_is_zero_dce():
    rf, base = _pair("forward")
    x = torch.rand(2, 3, 24, 36)
    with torch.no_grad():
        out, ref = rf(x), base(x)
    assert torch.equal(out["enhanced"], ref["enhanced"]) and torch.equal(out["curve"], ref["curve"])


def test_backward_mode_equals_zero_dce_on_the_inverted_image():
    rf, base = _pair("backward")
    x = torch.rand(2, 3, 24, 36)
    with torch.no_grad():
        out = rf(x)
        way1 = 1 - base(1 - x)["enhanced"]
    assert torch.allclose(out["enhanced"], way1, atol=1e-6)
    assert torch.equal(out["curve"], -base.estimate(1 - x))


def test_fused_mode_interleaves_forward_and_negated_backward_curves():
    rf, base = _pair("fused")
    x = torch.rand(1, 3, 20, 28)
    with torch.no_grad():
        out = rf(x)
        fwd = base.estimate(x).split(3, 1)
        bwd = (-base.estimate(1 - x)).split(3, 1)
        y = x
        for a, b in zip(fwd, bwd, strict=True):
            y = y + a * (y**2 - y)  # LE_n(·, A_I)
            y = y + b * (y**2 - y)  # LE_n(·, −A_R)
    assert out["curve"].shape == (1, 48, 20, 28)
    assert torch.allclose(out["enhanced"], y, atol=1e-6)


@pytest.mark.parametrize("mode", ["forward", "backward", "fused"])
def test_curve_output_reproduces_enhanced_and_stays_in_range(mode: str):
    rf, _ = _pair(mode)
    x = torch.rand(2, 3, 17, 23)  # any size
    with torch.no_grad():
        out = rf(x)
    assert torch.allclose(apply_curves(x, out["curve"].split(3, 1)), out["enhanced"])
    assert out["enhanced"].min() >= 0 and out["enhanced"].max() <= 1
    assert out["curve"].abs().max() <= 1


def test_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        RFZeroDCE(mode="both")  # type: ignore[arg-type]


def test_registry_entry_uses_zero_dce_weights_and_recipe():
    entry = MODELS.entry("rf_zero_dce")
    assert entry.meta["arch"] == "zero_dce" and entry.meta["train"].endswith(":RF_ZERO_DCE_RECIPE")
    assert RFZeroDCE.weights_enum is ZeroDCE_Weights
    assert RF_ZERO_DCE_RECIPE.defaults == ZERO_DCE_RECIPE.defaults and RF_ZERO_DCE_RECIPE.loss is ZERO_DCE_RECIPE.loss
    model = load("rf_zero_dce", weights=None, mode="backward")
    assert isinstance(model, RFZeroDCE) and model.mode == "backward" and not model.training


@pytest.mark.parametrize("mode", ["forward", "backward", "fused"])
def test_training_step_is_zero_dce_step_in_every_mode(mode: str):
    rf, base = _pair(mode)
    loss  = ZERO_DCE_RECIPE.loss()
    batch = {"image": torch.rand(2, 3, 32, 32)}
    got  = RF_ZERO_DCE_RECIPE.step(rf.train(), loss, batch)
    want = ZERO_DCE_RECIPE.step(base.train(), loss, batch)
    assert got.keys() == want.keys()
    for k in want:
        assert torch.allclose(got[k], want[k]), k
    got["loss"].backward()
    assert all(p.grad is not None for p in rf.parameters())


def test_released_weights_brighten_forward_and_darken_backward():
    """The paper's premise: the trained maps brighten, so backward darkens.

    The paper's maps are positive in its form ``I + A·I(1 − I)``; mon's ``x + r·(x² − x)`` (the official code's) has
    ``r = −A``, so here they are negative.
    """
    state = released()
    models = {}
    for mode in ("forward", "backward", "fused"):
        models[mode] = RFZeroDCE(mode=mode).eval()  # type: ignore[arg-type]
        models[mode].load_state_dict(state)
    torch.manual_seed(0)
    x = torch.rand(1, 3, 48, 64) * 0.6 + 0.2
    with torch.no_grad():
        fwd, bwd = models["forward"](x), models["backward"](x)
        fused = models["fused"](x)["enhanced"]
    assert (fwd["curve"] < 0).float().mean() > 0.95
    assert (fwd["enhanced"] >= x - 1e-6).all() and (bwd["enhanced"] <= x + 1e-6).all()
    assert bwd["enhanced"].mean() < x.mean() < fwd["enhanced"].mean()
    assert fused.min() >= 0 and fused.max() <= 1
