"""Tests for ``mon.models.lle.zero_didce``.

Parity uses reference values (``OFFICIAL``) from the official ``model.py``, made by ``zero_didce_reference.py``
(it documents how to regenerate them).
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from mon.data.io import write_image
from mon.models.lle.zero_didce import (
    ZERO_DIDCE_RECIPE, ZeroDiDCE, ZeroDiDCE_Weights, ZeroDiDCELoss, amplitude, iterations,
)
from mon.models.registry import load
from mon.runners.trainer import train

_spec = importlib.util.spec_from_file_location("zero_didce_reference",
                                               Path(__file__).with_name("zero_didce_reference.py"))
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
inputs, stats, formula_state = _ref.inputs, _ref.stats, _ref.formula_state

# Output of ``zero_didce_reference.py`` (official code at 6018687, torch 2.15, 2026-12-04).
OFFICIAL: dict = {
    "release_dark": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 2176.938286550343,
            "sumsq": 1031.2442285428747,
            "values": [
                0.351685494184494,
                0.5166493058204651,
                0.1465308517217636,
                0.38712358474731445,
                0.49726155400276184,
                0.42213892936706543,
                0.5179864168167114,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": -5181.0524134635925,
            "sumsq": 5178.161044853873,
            "values": [
                -0.9551581144332886,
                -0.9975873827934265,
                -0.9999898076057434,
                -0.9999942779541016,
                -0.9999932050704956,
                -0.9999918937683105,
                -0.9553799629211426,
            ],
        },
    },
    "release_mid": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 2684.67909437418,
            "sumsq": 1551.4490873518596,
            "values": [
                0.45931199193000793,
                0.6345023512840271,
                0.19024059176445007,
                0.4846048951148987,
                0.6114576458930969,
                0.52549809217453,
                0.6526188850402832,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": -5182.363879799843,
            "sumsq": 5180.757239041299,
            "values": [
                -0.9676231145858765,
                -0.9989056587219238,
                -0.9999979734420776,
                -0.9999994039535522,
                -0.999998927116394,
                -0.9999988079071045,
                -0.9665066599845886,
            ],
        },
    },
    "release_bright": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 3147.5602590069175,
            "sumsq": 2224.0261558847646,
            "values": [
                0.5166110992431641,
                0.7691715955734253,
                0.18386684358119965,
                0.5379340648651123,
                0.7300046682357788,
                0.596527636051178,
                0.8213323354721069,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": -5182.980298161507,
            "sumsq": 5181.98059707703,
            "values": [
                -0.9700511693954468,
                -0.999651312828064,
                -0.9999998807907104,
                -0.9999998807907104,
                -0.9999999403953552,
                -0.9999999403953552,
                -0.9731073379516602,
            ],
        },
    },
    "formula_dark": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 307.3410869142972,
            "sumsq": 22.04145559351324,
            "values": [
                0.05810146778821945,
                0.09647592157125473,
                0.018160339444875717,
                0.05970818176865578,
                0.06979183107614517,
                0.044875696301460266,
                0.06996414810419083,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": 89.7305035800673,
            "sumsq": 16.359027141899496,
            "values": [
                -0.054067932069301605,
                -0.06243379786610603,
                -0.04811205714941025,
                -0.04941985011100769,
                0.023126360028982162,
                0.0818333551287651,
                0.07632134109735489,
            ],
        },
    },
    "formula_mid": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 1057.9603920597583,
            "sumsq": 264.59333172871663,
            "values": [
                0.17834869027137756,
                0.2909170389175415,
                0.05761438235640526,
                0.18750189244747162,
                0.23946692049503326,
                0.16672508418560028,
                0.25790587067604065,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": 90.24934841925278,
            "sumsq": 16.349460503053702,
            "values": [
                -0.0456010177731514,
                -0.05286681652069092,
                -0.04985316842794418,
                -0.05062901973724365,
                0.02474844828248024,
                0.08149087429046631,
                0.0823175236582756,
            ],
        },
    },
    "formula_bright": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 2804.438363429159,
            "sumsq": 1858.4162414137663,
            "values": [
                0.43363073468208313,
                0.7028401494026184,
                0.13866069912910461,
                0.45198947191238403,
                0.6463577151298523,
                0.49139145016670227,
                0.7573654055595398,
            ],
        },
        "curve": {
            "shape": [2, 3, 24, 36],
            "sum": 90.63262409903109,
            "sumsq": 16.430879584264975,
            "values": [
                -0.04884306341409683,
                -0.0617656409740448,
                -0.05200619250535965,
                -0.04962944984436035,
                0.020407577976584435,
                0.08187513053417206,
                0.08366407454013824,
            ],
        },
    },
}


def assert_matches(actual: torch.Tensor, expected: dict, atol: float = 1e-5) -> None:
    got = stats(actual)
    assert got["shape"] == expected["shape"]
    n = math.prod(expected["shape"])
    assert got["sum"] == pytest.approx(expected["sum"], abs=atol * n)
    assert got["sumsq"] == pytest.approx(expected["sumsq"], abs=atol * n)
    assert got["values"] == pytest.approx(expected["values"], abs=atol)


def released() -> ZeroDiDCE:
    try:
        state = ZeroDiDCE_Weights.LOL.weights.load_state_dict(download=False)
    except FileNotFoundError as err:
        pytest.skip(f"released weights not available: {err}")
    model = ZeroDiDCE().eval()
    model.load_state_dict(state)  # strict
    return model


def formula_model() -> ZeroDiDCE:
    model = ZeroDiDCE().eval()
    model.load_state_dict(formula_state({k: list(v.shape) for k, v in model.state_dict().items()}))
    return model


# --- Parity with the official code ---

@pytest.mark.parametrize("name", ["dark", "mid", "bright"])
@pytest.mark.parametrize("kind", ["release", "formula"])
def test_matches_official_model(kind: str, name: str):
    model = released() if kind == "release" else formula_model()
    with torch.no_grad():
        out = model(inputs()[name])
    assert_matches(out["enhanced"], OFFICIAL[f"{kind}_{name}"]["enhanced"])
    assert_matches(out["curve"], OFFICIAL[f"{kind}_{name}"]["curve"])


def test_controllers_follow_the_official_code():
    assert amplitude(0.0) == pytest.approx(1.4) and amplitude(0.5) == pytest.approx(-0.79 / 4 + 0.405 + 1.4)
    assert [iterations(m) for m in (0.0, 0.05, 0.1, 0.3, 0.45, 0.9)] == [10, 8, 8, 7, 7, 9]


# --- Model ---

def test_iterations_are_per_image():
    model = formula_model()
    x = inputs()
    batch = torch.cat([x["dark"][:1], x["bright"][:1]])
    with torch.no_grad():
        out = model(batch)
        one = model(x["bright"][:1])
    assert out["iterations"].tolist() == [8, 7]
    assert torch.allclose(out["enhanced"][1:], one["enhanced"], atol=1e-6)


def test_the_curve_pulls_toward_the_target_level():
    model = ZeroDiDCE().eval()
    torch.nn.init.zeros_(model.e_conv7.weight)
    torch.nn.init.constant_(model.e_conv7.bias, -3.0)  # A ≈ −1 everywhere, like the release
    with torch.no_grad():
        dark = model(torch.full((1, 3, 8, 8), 0.2))["enhanced"].mean().item()
        bright = model(torch.full((1, 3, 8, 8), 0.9))["enhanced"].mean().item()
    assert 0.2 < dark < 0.63 + 1e-3 and 0.63 - 1e-3 < bright < 0.9


def test_release_saturates_its_curve_maps():
    """The module docstring: the released network's maps sit at −1 almost everywhere."""
    with torch.no_grad():
        curve = released()(inputs()["mid"])["curve"]
    assert (curve < -0.9).float().mean() > 0.95


# --- Training ---

def test_loss_branches_follow_the_bytecode():
    loss = ZeroDiDCELoss(reduction="none")
    out = torch.full((3, 3, 32, 32), 0.5)                       # error (0.5 − 0.6)² = 0.01 everywhere
    image = torch.stack([torch.full((3, 32, 32), v) for v in (0.1, 0.4, 0.9)])
    expected = [12 * 0.01, 10 / (1 + 25 * 0.4) * 0.01, 12 * 0.01]
    assert loss(out, image).tolist() == pytest.approx(expected, rel=1e-5)


def test_recipe_follows_the_paper():
    d = ZERO_DIDCE_RECIPE.defaults
    assert (d["data"], d["resize"], d["batch_size"], d["epochs"]) == ("lol_v1", [256, 256], 8, 200)
    assert d["optimizer"] == {"name": "adam", "lr": 1e-4}


def test_training_runs_and_its_checkpoint_loads(tmp_path: Path):
    gen = torch.Generator().manual_seed(0)
    for i in range(4):
        write_image(torch.randint(0, 120, (3, 40, 48), dtype=torch.uint8, generator=gen), tmp_path / "d" / f"{i}.png")
    run = train({"model": "zero_didce", "data": str(tmp_path / "d"), "epochs": 1, "resize": [32, 32],
                 "batch_size": 2, "num_workers": 0, "device": "cpu", "seed": 0, "run_dir": str(tmp_path / "run")})
    model = load("zero_didce", str(run / "best.pt"))
    with torch.no_grad():
        assert model(torch.rand(1, 3, 16, 16))["enhanced"].shape == (1, 3, 16, 16)


# --- Real data (LOL-v1 test split, released weights) ---

@pytest.mark.full
def test_lol_v1_psnr_regression(regression_device: torch.device):
    """Mean PSNR of 8-bit outputs vs targets, measured 2026-12-04 (also with the official code); paper: 18.23."""
    from torch.nn import functional as F

    from mon.core.path import datasets_dir
    from mon.data.zoo.lol import LOLv1
    try:
        root = datasets_dir() / LOLv1.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    model = released().to(regression_device)
    psnrs = []
    with torch.no_grad():
        for sample in LOLv1("test"):
            x      = (sample["image"].float() / 255).to(regression_device)
            target = (sample["target"].float() / 255).to(regression_device)
            y = (model(x[None])["enhanced"][0].clamp(0, 1) * 255).round() / 255
            psnrs.append(10 * torch.log10(1 / F.mse_loss(y, target)).item())
    assert len(psnrs) == 15
    assert sum(psnrs) / len(psnrs) == pytest.approx(17.941, abs=5e-3)
