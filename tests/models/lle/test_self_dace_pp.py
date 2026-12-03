"""Tests for ``mon.models.lle.self_dace_pp``.

Parity uses reference values (``OFFICIAL``) from the official ``new_version`` code, made by
``self_dace_pp_reference.py`` (it documents how to regenerate them).
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from mon.data.io import write_image
from mon.models.lle.self_dace import SelfDACELoss
from mon.models.lle.self_dace_pp import (
    SELF_DACE_PP_SMALL_RECIPE, SELF_DACE_PP_TINY_RECIPE, SelfDACEPP, SelfDACEPP_Weights, _augment,
    lift_curve, suppress_curve,
)
from mon.models.registry import load
from mon.runners.trainer import recipe_names, train

_spec = importlib.util.spec_from_file_location(
    "self_dace_pp_reference", Path(__file__).with_name("self_dace_pp_reference.py"),
)
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
reference_input, loss_inputs, stats, formula_state = (
    _ref.reference_input, _ref.loss_inputs, _ref.stats, _ref.formula_state,
)

# Output of ``self_dace_pp_reference.py`` (official new_version code, torch 2.15, 2026-12-04).
OFFICIAL: dict = {
    "small_release": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 3024.8105399645865,
            "sumsq": 1972.5528907046673,
            "values": [
                0.8237491250038147,
                0.8633098006248474,
                0.14135240018367767,
                0.45802587270736694,
                0.5603422522544861,
                0.4756793975830078,
                0.7394673228263855,
            ],
        },
        "alpha": {
            "shape": [2, 36, 24, 36],
            "sum": 11338.163601735805,
            "sumsq": 3593.414943712883,
            "values": [
                0.4438275992870331,
                0.44963929057121277,
                0.3707270324230194,
                0.39178305864334106,
                0.398884117603302,
                0.3966251313686371,
                -0.34240055084228516,
            ],
        },
        "beta": {
            "shape": [2, 36, 24, 36],
            "sum": 52632.159746177495,
            "sumsq": 48111.97678519184,
            "values": [
                0.7145317792892456,
                0.7399954199790955,
                0.7333644032478333,
                0.731287956237793,
                0.7219782471656799,
                0.8081427812576294,
                0.18861722946166992,
            ],
        },
    },
    "small_formula": {
        "train": {
            "shape": [2, 3, 24, 36],
            "sum": 3201.4608113765717,
            "sumsq": 1978.328818676418,
            "values": [
                0.6263585686683655,
                0.6328008770942688,
                0.5983993411064148,
                0.6276381611824036,
                0.6245056390762329,
                0.6119188666343689,
                0.6163860559463501,
            ],
        },
        "train_alpha": {
            "shape": [2, 36, 24, 36],
            "sum": 26539.495325565338,
            "sumsq": 15979.07155722128,
            "values": [
                0.5221108198165894,
                0.5200232863426208,
                0.5258658528327942,
                0.5258364081382751,
                0.5181288123130798,
                0.5046535134315491,
                -0.4746260941028595,
            ],
        },
        "fused": {
            "shape": [2, 3, 24, 36],
            "sum": 3205.8419131040573,
            "sumsq": 1983.8377038843955,
            "values": [
                0.628095269203186,
                0.6341595649719238,
                0.6024309992790222,
                0.6300957202911377,
                0.6257660984992981,
                0.6108404397964478,
                0.616348385810852,
            ],
        },
    },
    "small_terms": {
        "exposure": 2.539010524749756,
        "alpha_tv": 366.9468994140625,
        "beta_tv": 9.841012954711914,
        "local_color": 115.06026458740234,
        "global_color": 0.3827049434185028,
    },
    "tiny_release": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 3158.1845865398645,
            "sumsq": 1985.0035595014415,
            "values": [
                0.6336253881454468,
                0.714890718460083,
                0.36748912930488586,
                0.6223320960998535,
                0.705784797668457,
                0.6188635230064392,
                0.6188408732414246,
            ],
        },
        "alpha": {
            "shape": [2, 36, 24, 36],
            "sum": 7864.628110289574,
            "sumsq": 10866.984887376912,
            "values": [
                0.3455395996570587,
                0.364594042301178,
                0.3308999538421631,
                0.34275731444358826,
                0.3702344298362732,
                0.3699336051940918,
                -0.5570008754730225,
            ],
        },
        "beta": {
            "shape": [2, 36, 24, 36],
            "sum": 36597.023391246796,
            "sumsq": 25243.180274030165,
            "values": [
                0.73908531665802,
                0.769900918006897,
                0.7036826610565186,
                0.7319455146789551,
                0.7583221197128296,
                0.6970710754394531,
                0.18277913331985474,
            ],
        },
    },
    "tiny_formula": {
        "train": {
            "shape": [2, 3, 24, 36],
            "sum": 3073.312798887491,
            "sumsq": 1827.7301624669062,
            "values": [
                0.6046467423439026,
                0.6137291789054871,
                0.5354635119438171,
                0.5921517610549927,
                0.6061925292015076,
                0.6058363914489746,
                0.6210812926292419,
            ],
        },
        "train_alpha": {
            "shape": [2, 36, 24, 36],
            "sum": 15189.81700244546,
            "sumsq": 15398.723171106483,
            "values": [
                0.509346067905426,
                0.5219321250915527,
                0.5173993706703186,
                0.5096101760864258,
                0.5063306093215942,
                0.4910648763179779,
                -0.509186863899231,
            ],
        },
        "fused": {
            "shape": [2, 3, 24, 36],
            "sum": 3059.4349747002125,
            "sumsq": 1811.2243046572135,
            "values": [
                0.5972781777381897,
                0.6044490337371826,
                0.534127950668335,
                0.5917481780052185,
                0.6035779714584351,
                0.6012910008430481,
                0.6110795736312866,
            ],
        },
    },
    "tiny_terms": {
        "exposure": 2.539010524749756,
        "alpha_tv": 7338.93798828125,
        "beta_tv": 196.8202667236328,
        "local_color": 5.7530131340026855,
        "global_color": 0.0765409916639328,
    },
    "standard_release": {
        "light": {
            "shape": [2, 3, 24, 36],
            "sum": 3526.4802439957857,
            "sumsq": 2504.2276495378105,
            "values": [
                0.603278398513794,
                0.7437101602554321,
                0.3507651090621948,
                0.6733554601669312,
                0.7239290475845337,
                0.7883561849594116,
                0.6748475432395935,
            ],
        },
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 3543.7334967553616,
            "sumsq": 2518.902645800055,
            "values": [
                0.5945642590522766,
                0.746292769908905,
                0.3799129128456116,
                0.675650417804718,
                0.7238021492958069,
                0.7890731692314148,
                0.6817307472229004,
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


def released(member: SelfDACEPP_Weights) -> SelfDACEPP:
    try:
        state = member.weights.load_state_dict(download=False)
    except FileNotFoundError as err:
        pytest.skip(f"released weights not available: {err}")
    model = SelfDACEPP(**member.weights.meta["model_args"]).eval()
    model.load_state_dict(state)  # strict
    return model


def formula_model(variant: str) -> SelfDACEPP:
    model = SelfDACEPP(variant)  # type: ignore[arg-type]
    model.load_state_dict(formula_state({k: list(v.shape) for k, v in model.state_dict().items()}))
    return model


# --- Parity with the official code ---

@pytest.mark.parametrize(("variant", "member"), [("small", SelfDACEPP_Weights.SICE_SMALL),
                                                 ("tiny", SelfDACEPP_Weights.SICE_TINY)])
def test_released_weights_match_official_test_network(variant: str, member: SelfDACEPP_Weights):
    model = released(member)
    with torch.no_grad():
        out = model(reference_input())
    for key in ("enhanced", "alpha", "beta"):
        assert_matches(out[key], OFFICIAL[f"{variant}_release"][key])


@pytest.mark.parametrize("variant", ["small", "tiny"])
def test_training_mode_matches_official_with_a_fixed_order(variant: str, monkeypatch: pytest.MonkeyPatch):
    arange = torch.arange
    monkeypatch.setattr(torch, "randperm", lambda n, **kw: arange(n))
    model = formula_model(variant).train()
    with torch.no_grad():
        out = model(reference_input())
    assert_matches(out["enhanced"], OFFICIAL[f"{variant}_formula"]["train"])
    assert_matches(out["alpha"], OFFICIAL[f"{variant}_formula"]["train_alpha"])


@pytest.mark.parametrize("variant", ["small", "tiny"])
def test_eval_mode_matches_official_fusion(variant: str):
    model = formula_model(variant).eval()
    with torch.no_grad():
        out = model(reference_input())
    assert_matches(out["enhanced"], OFFICIAL[f"{variant}_formula"]["fused"])


@pytest.mark.parametrize("recipe", [SELF_DACE_PP_SMALL_RECIPE, SELF_DACE_PP_TINY_RECIPE])
def test_loss_terms_match_official(recipe):
    variant = recipe.defaults["model_args"]["variant"]
    t = loss_inputs()
    terms = recipe.loss().terms(t["enhanced"], t["alpha"], t["beta"], t["image"])
    assert {k: v.item() for k, v in terms.items()} == pytest.approx(OFFICIAL[f"{variant}_terms"], rel=1e-5)


def test_curves_match_official_formulas():
    torch.manual_seed(0)
    x, a = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    b_lift, b_supp = 0.3 + 0.7 * torch.rand(2, 3, 8, 8), 0.1 + 0.2 * torch.rand(2, 3, 8, 8)
    lift = x + a * 1 / (1 + torch.exp(-15 * (-x + b_lift - 0.1))) * x * (b_lift - x) * (1 / b_lift)
    supp = x + -a * 1 / (1 + torch.exp(15 * (-x + (1 - b_supp) + 0.1))) * (1 - x) * (x - (1 - b_supp)) * (1 / b_supp)
    assert torch.allclose(lift_curve(x, a, b_lift), lift, atol=1e-6)
    assert torch.allclose(suppress_curve(x, -a, b_supp), supp, atol=1e-6)


def test_released_standard_matches_official_stage2_network():
    """The release's Standard model: mon's ``self_dace`` with ``SICE_PP_STANDARD`` (its denoiser without ``tanh``)."""
    from mon.models.lle.self_dace import SelfDACE_Weights
    try:
        model = load("self_dace", SelfDACE_Weights.SICE_PP_STANDARD)
    except FileNotFoundError as err:
        pytest.skip(f"released weights not available: {err}")
    assert model.denoise.tanh is False
    with torch.no_grad():
        out = model(reference_input())
    assert_matches(out["light"], OFFICIAL["standard_release"]["light"])
    assert_matches(out["enhanced"], OFFICIAL["standard_release"]["enhanced"])


# --- Model ---

def test_layouts_and_parameter_counts():
    small, tiny = SelfDACEPP("small", 1, 1), SelfDACEPP("tiny", 1, 1)
    assert sum(p.numel() for p in small.parameters()) == 22_860  # the paper's Small: 0.023 M
    assert sum(p.numel() for p in tiny.parameters()) == 336      # Tiny: 0.00034 M
    assert (SelfDACEPP("small").lift_modules, SelfDACEPP("small").suppress_modules) == (11, 1)
    assert (SelfDACEPP("tiny").lift_loops, SelfDACEPP("tiny").suppress_loops) == (9, 3)
    with pytest.raises(ValueError, match="variant"):
        SelfDACEPP("large")  # type: ignore[arg-type]


def test_eval_mode_is_the_fused_average_looped():
    model = formula_model("tiny").eval()
    fused = SelfDACEPP("tiny", 1, 1, 9, 3).eval()
    fused.conv_curve[0].weight.data = torch.stack([c.weight for c in model.conv_curve]).mean(0)
    fused.conv_curve[0].bias.data = torch.stack([c.bias for c in model.conv_curve]).mean(0)
    fused.conv_curve_1[0].weight.data = torch.stack([c.weight for c in model.conv_curve_1]).mean(0)
    fused.conv_curve_1[0].bias.data = torch.stack([c.bias for c in model.conv_curve_1]).mean(0)
    x = torch.rand(1, 3, 20, 20) * 0.5
    with torch.no_grad():
        assert torch.allclose(model(x)["enhanced"], fused(x)["enhanced"], atol=1e-6)


def test_training_mode_draws_a_new_order_each_call():
    model = formula_model("small").train()
    x = torch.rand(1, 3, 16, 16) * 0.5
    torch.manual_seed(0)
    with torch.no_grad():
        outs = [model(x)["enhanced"] for _ in range(3)]
    assert not (torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2]))


def test_shapes_and_ranges():
    model = SelfDACEPP("small").eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 17, 23))  # any size
    assert out["alpha"].shape == out["beta"].shape == (2, 36, 17, 23)
    lift_a, supp_a = out["alpha"][:, :33], out["alpha"][:, 33:]
    assert lift_a.min() >= 0 and supp_a.max() <= 0
    assert out["beta"][:, :33].min() >= 0.3 and out["beta"][:, 33:].max() <= 0.3


def test_release_weights_set_the_fused_layout():
    assert SelfDACEPP_Weights.DEFAULT is SelfDACEPP_Weights.SICE_SMALL
    model = released(SelfDACEPP_Weights.SICE_TINY)
    via_load = load("self_dace++", "sice_tiny")
    assert (via_load.variant, via_load.lift_modules, via_load.lift_loops) == ("tiny", 1, 9)
    x = torch.rand(1, 3, 16, 16) * 0.4
    with torch.no_grad():
        assert torch.equal(via_load(x)["enhanced"], model(x)["enhanced"])
    assert load("self_dace++", "sice_tiny", lift_loops=5).lift_loops == 5  # kwargs override the weights' args


# --- Training ---

def test_augmentation_keeps_shape_and_range():
    torch.manual_seed(0)
    x = torch.rand(4, 3, 24, 24)
    y = _augment(x)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1 and not torch.equal(x, y)


def test_recipes_follow_the_official_scripts():
    assert recipe_names("self_dace++") == ["small", "tiny"]
    small, tiny = SELF_DACE_PP_SMALL_RECIPE.defaults, SELF_DACE_PP_TINY_RECIPE.defaults
    for d in (small, tiny):
        assert d["optimizer"] == {"name": "adam", "lr": 1e-4, "weight_decay": 1e-4} and d["epochs"] == 1000
        assert d["batch_size"] == 8 and d["grad_clip"] == 0.1 and d["resize"] is None and "scheduler" not in d
    assert (small["crop"], small["hflip"], tiny["crop"], tiny.get("hflip", False)) == (512, True, 256, False)
    loss = SELF_DACE_PP_SMALL_RECIPE.loss()
    assert isinstance(loss, SelfDACELoss) and loss.tv == "mean"


@pytest.mark.parametrize("recipe", ["small", "tiny"])
def test_each_recipe_trains_and_its_checkpoint_loads(recipe: str, tmp_path: Path):
    gen = torch.Generator().manual_seed(0)
    for i in range(4):
        write_image(torch.randint(0, 120, (3, 40, 48), dtype=torch.uint8, generator=gen), tmp_path / "d" / f"{i}.png")
    run = train({"model": "self_dace++", "recipe": recipe, "data": str(tmp_path / "d"), "epochs": 1, "crop": 32,
                 "batch_size": 2, "num_workers": 0, "device": "cpu", "seed": 0, "run_dir": str(tmp_path / "run")})
    model = load("self_dace++", str(run / "best.pt"), variant=recipe)
    assert not model.training and model.lift_modules == (11 if recipe == "small" else 9)
    with torch.no_grad():
        assert model(torch.rand(1, 3, 16, 16))["enhanced"].shape == (1, 3, 16, 16)


# --- Real data (LOL-v1 test split, released weights) ---

@pytest.mark.full
@pytest.mark.parametrize(("member", "expected_psnr"), [
    (SelfDACEPP_Weights.SICE_SMALL, 16.55),  # the paper's Small: 18.91 (see the module docstring)
    (SelfDACEPP_Weights.SICE_TINY, 17.65),   # the paper's Tiny: 17.65
])
def test_lol_v1_psnr_regression(member: SelfDACEPP_Weights, expected_psnr: float, regression_device: torch.device):
    """Mean PSNR of 8-bit outputs vs targets, measured 2026-12-04 (also with the official code)."""
    from torch.nn import functional as F

    from mon.core.path import datasets_dir
    from mon.data.zoo.lol import LOLv1
    try:
        root = datasets_dir() / LOLv1.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    model = released(member).to(regression_device)
    psnrs = []
    with torch.no_grad():
        for sample in LOLv1("test"):
            x      = (sample["image"].float() / 255).to(regression_device)
            target = (sample["target"].float() / 255).to(regression_device)
            y = (model(x[None])["enhanced"][0].clamp(0, 1) * 255).round() / 255
            psnrs.append(10 * torch.log10(1 / F.mse_loss(y, target)).item())
    assert len(psnrs) == 15
    assert sum(psnrs) / len(psnrs) == pytest.approx(expected_psnr, abs=5e-3)
