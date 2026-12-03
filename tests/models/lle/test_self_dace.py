"""Tests for ``mon.models.lle.self_dace``.

Parity uses reference values (``OFFICIAL``) from the official code with the released weights, made by
``self_dace_reference.py`` (it documents how to regenerate them).
"""

import csv
import importlib.util
import math
from pathlib import Path

import pytest
import torch

from mon.data.io import write_image
from mon.models.lle.self_dace import (
    SELF_DACE_RECIPE, SELF_DACE_STAGE2_RECIPE, SelfDACE, SelfDACE_Weights, SelfDACEDenoiseLoss, SelfDACELoss,
    adaptive_curve, add_training_noise,
)
from mon.models.registry import MODELS, load
from mon.runners import trainer
from mon.runners.trainer import recipe_names, resolve_train_config, train

_spec = importlib.util.spec_from_file_location(
    "self_dace_reference", Path(__file__).with_name("self_dace_reference.py"),
)
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
reference_input, loss_inputs, stats = _ref.reference_input, _ref.loss_inputs, _ref.stats

# Output of ``self_dace_reference.py`` (official old_version code, torch 2.15, 2026-12-03).
OFFICIAL: dict = {
    "light": {
        "shape": [2, 3, 24, 36],
        "sum": 3444.02865460515,
        "sumsq": 2398.552890361478,
        "values": [
            0.5899795293807983,
            0.7350037097930908,
            0.3283906877040863,
            0.6561653017997742,
            0.7048863768577576,
            0.7743305563926697,
            0.6653938293457031,
        ],
    },
    "alpha": {
        "shape": [2, 21, 24, 36],
        "sum": 14831.446465849876,
        "sumsq": 7621.963128512443,
        "values": [
            0.19988834857940674,
            0.23164358735084534,
            0.17867238819599152,
            0.20685499906539917,
            0.1610458940267563,
            0.21717694401741028,
            0.3985338509082794,
        ],
    },
    "beta": {
        "shape": [2, 21, 24, 36],
        "sum": 28582.88167512417,
        "sumsq": 22746.330288381512,
        "values": [
            0.7752407789230347,
            0.7793546915054321,
            0.7725151777267456,
            0.7761395573616028,
            0.7702629566192627,
            0.7774749994277954,
            0.9418998956680298,
        ],
    },
    "enhanced": {
        "shape": [2, 3, 24, 36],
        "sum": 3462.485896617174,
        "sumsq": 2413.5026452006005,
        "values": [
            0.5813120007514954,
            0.7374868988990784,
            0.35951313376426697,
            0.6590287089347839,
            0.7053702473640442,
            0.7750085592269897,
            0.6719772815704346,
        ],
    },
    "stage1_terms": {
        "exposure": 2.5393972396850586,
        "alpha_tv": 3082.353759765625,
        "beta_tv": 413.32257080078125,
        "local_color": 5.7530131340026855,
        "global_color": 11.479433059692383,
    },
    "stage2_terms": {"ssim": 0.002110004425048828, "gradient": 0.07467716187238693, "tv": 0.08082639425992966},
    "ssim_data_range_1": [0.9894227981567383, 0.9899250864982605],
}


def assert_matches(actual: torch.Tensor, expected: dict, atol: float = 1e-5) -> None:
    got = stats(actual)
    assert got["shape"] == expected["shape"]
    n = math.prod(expected["shape"])
    assert got["sum"] == pytest.approx(expected["sum"], abs=atol * n)
    assert got["sumsq"] == pytest.approx(expected["sumsq"], abs=atol * n)
    assert got["values"] == pytest.approx(expected["values"], abs=atol)


def released() -> dict:
    try:
        return SelfDACE_Weights.SICE.weights.load_state_dict(download=False)
    except FileNotFoundError as err:
        pytest.skip(f"released weights not available: {err}")


# --- Parity with the official code ---

def test_released_weights_match_official_forward():
    model = SelfDACE().eval()
    model.load_state_dict(released())  # strict
    with torch.no_grad():
        out = model(reference_input())
    for key in ("light", "alpha", "beta", "enhanced"):
        assert_matches(out[key], OFFICIAL[key])


def test_stage1_loss_terms_match_official():
    t = loss_inputs()
    terms = SelfDACELoss().terms(t["enhanced"], t["alpha"], t["beta"], t["image"])
    assert {k: v.item() for k, v in terms.items()} == pytest.approx(OFFICIAL["stage1_terms"], rel=1e-5)


def test_stage2_loss_terms_match_official():
    t = loss_inputs()
    terms = SelfDACEDenoiseLoss().terms(t["denoised"], t["reference"])
    # ssim: 10·(1 − SSIM) with SSIM ≈ 0.9998 at data_range=255, so float32 rounding is ~1e-6
    assert {k: v.item() for k, v in terms.items()} == pytest.approx(OFFICIAL["stage2_terms"], rel=1e-5, abs=1e-6)
    ssim1 = SelfDACEDenoiseLoss(ssim_data_range=1.0, reduction="none").terms(t["denoised"], t["reference"])["ssim"]
    assert (1 - ssim1 / 10).tolist() == pytest.approx(OFFICIAL["ssim_data_range_1"], abs=1e-6)


def test_adaptive_curve_matches_official_formula():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 8, 8)
    a = torch.rand(2, 6, 8, 8) * 2 - 1
    b = torch.rand(2, 6, 8, 8) * 0.5 + 0.5
    want = x
    for i in range(2):
        ai, bi = a[:, 3 * i:3 * i + 3], b[:, 3 * i:3 * i + 3]
        want = want + ai * 1 / (1 + torch.exp(-10 * (-want + bi - 0.1))) * want * (bi - want) * (1 / bi)
    assert torch.allclose(adaptive_curve(x, a, b), want, atol=1e-6)


# --- Model ---

def test_shapes_ranges_and_stage1_only():
    model = SelfDACE().eval()
    x = torch.rand(2, 3, 17, 23)  # any size
    with torch.no_grad():
        out = model(x)
        light_only = SelfDACE(denoise=False).eval()
        light_only.load_state_dict(model.state_dict())
        out1 = light_only(x)
    assert out["alpha"].shape == out["beta"].shape == (2, 21, 17, 23)
    assert out["alpha"].abs().max() <= 1 and out["beta"].min() >= 0.5 and out["beta"].max() <= 1
    assert torch.equal(out1["enhanced"], out1["light"]) and torch.equal(out1["light"], out["light"])
    assert not torch.equal(out["enhanced"], out["light"])


def test_parameter_counts_match_the_paper():
    model = SelfDACE()
    light = sum(p.numel() for p in model.light.parameters())
    assert light == 68_522  # the paper's 0.068 M, unused e_conv1_b included
    assert light + sum(p.numel() for p in model.denoise.parameters()) == 699_821  # 0.699 M


def test_official_quirk_beta1_uses_the_alpha1_layer():
    model = SelfDACE(denoise=False)
    out = model(torch.rand(1, 3, 16, 16))
    (out["enhanced"].sum() + out["beta"].sum()).backward()
    assert model.light.e_conv1_b.weight.grad is None
    assert model.light.e_conv1_a.weight.grad is not None and model.light.e_conv2_b.weight.grad is not None


# --- Losses ---

@pytest.mark.parametrize("loss", [SelfDACELoss, SelfDACEDenoiseLoss])
def test_loss_reductions(loss: type):
    t = loss_inputs()
    args = ((t["enhanced"], t["alpha"], t["beta"], t["image"]) if loss is SelfDACELoss
            else (t["denoised"], t["reference"]))
    none = loss(reduction="none")(*args)
    assert none.shape == (2,)
    assert torch.allclose(loss()(*args), none.mean()) and torch.allclose(loss(reduction="sum")(*args), none.sum())


def test_training_noise_is_shared_by_the_batch_and_weaker_where_bright():
    image = torch.cat([torch.full((1, 3, 64, 64), 0.3), torch.full((1, 3, 64, 64), 0.3)])
    gen = torch.Generator().manual_seed(0)
    noisy = add_training_noise(image, gen)
    assert torch.equal(noisy[0], noisy[1])  # one noise image per batch
    noise = noisy - image
    assert noise[:, 1].std() < 0.7 * noise[:, 0].std()  # green: σ/2
    assert noise.abs().max() <= 0.7 * 0.01 * 6  # (1 − I)·σ, σ <= 0.01
    bright = add_training_noise(torch.ones(1, 3, 8, 8), gen)
    assert torch.equal(bright, torch.ones(1, 3, 8, 8))


# --- Training ---

def test_stage2_step_trains_only_the_denoiser_against_the_clean_curves():
    model = SelfDACE().train()
    for p in model.light.parameters():
        p.requires_grad_(False)  # as the trainer's single "denoise" optimizer group sets it
    image = torch.rand(2, 3, 32, 32) * 0.4
    out = SELF_DACE_STAGE2_RECIPE.step(model, SelfDACEDenoiseLoss(), {"image": image})
    assert set(out) == {"loss_denoise", "ssim", "gradient", "tv"}
    out["loss_denoise"].backward()
    assert all(p.grad is not None for p in model.denoise.parameters())
    assert all(p.grad is None for p in model.light.parameters())


def test_stage1_step_returns_the_light_loss():
    model = SelfDACE().train()
    out = SELF_DACE_RECIPE.step(model, SelfDACELoss(), {"image": torch.rand(2, 3, 32, 32)})
    assert set(out) == {"loss_light", "exposure", "alpha_tv", "beta_tv", "local_color", "global_color"}


def test_recipes_follow_the_official_scripts():
    for recipe, lr, epochs in ((SELF_DACE_RECIPE, 1e-5, 500), (SELF_DACE_STAGE2_RECIPE, 1e-4, 1000)):
        d = recipe.defaults
        assert d["optimizer"] == {"name": "adam", "lr": lr, "weight_decay": 1e-4} and d["epochs"] == epochs
        assert d["scheduler"] == {"name": "step", "step_size": 250, "gamma": 0.99, "interval": "step"}
        assert d["resize"] == [256, 256] and d["batch_size"] == 8 and d["grad_clip"] == 0.1 and d["data"] == "sice"
    assert SELF_DACE_RECIPE.optimizers == {"light": ("light",)}
    assert SELF_DACE_STAGE2_RECIPE.optimizers == {"denoise": ("denoise",)}


def test_registry_entry_has_one_recipe_per_stage():
    entry = MODELS.entry("self_dace")
    assert entry.obj is SelfDACE and entry.meta["arch"] == "self_dace"
    assert recipe_names("self_dace") == ["stage1", "stage2"]
    assert trainer._recipe("self_dace") is SELF_DACE_RECIPE
    assert trainer._recipe("self_dace", "stage2") is SELF_DACE_STAGE2_RECIPE
    assert resolve_train_config({"model": "self_dace", "recipe": "stage2"}).epochs == 1000
    assert isinstance(load("self_dace", weights=None, denoise=False), SelfDACE)


def test_two_stage_training_runs(tmp_path: Path):
    gen = torch.Generator().manual_seed(0)
    for i in range(4):
        write_image(torch.randint(0, 120, (3, 40, 48), dtype=torch.uint8, generator=gen), tmp_path / "d" / f"{i}.png")
    fast = {"data": str(tmp_path / "d"), "epochs": 1, "resize": [32, 32], "batch_size": 2, "num_workers": 0,
            "device": "cpu", "seed": 0}
    run1 = train({"model": "self_dace", "run_dir": str(tmp_path / "s1"), **fast})
    with pytest.raises(ValueError, match="pass weights="):
        train({"model": "self_dace", "recipe": "stage2", "run_dir": str(tmp_path / "bad"), **fast})
    run2 = train({"model": "self_dace", "recipe": "stage2", "weights": str(run1 / "best.pt"),
                  "run_dir": str(tmp_path / "s2"), **fast})
    s1 = torch.load(run1 / "best.pt", weights_only=True)
    s2 = torch.load(run2 / "best.pt", weights_only=True)
    assert all(torch.equal(s1[k], s2[k]) for k in s1 if k.startswith("light."))  # stage I stayed fixed
    assert not all(torch.equal(s1[k], s2[k]) for k in s1 if k.startswith("denoise."))
    row = next(csv.DictReader((run2 / "log.csv").open()))
    assert float(row["train/loss"]) > 0 and row["step"] == "2"


# --- Real data (LOL-v1 test split, released weights) ---

@pytest.mark.full
@pytest.mark.parametrize(("denoise", "expected_psnr"), [(True, 19.153), (False, 18.500)])
def test_lol_v1_psnr_regression(denoise: bool, expected_psnr: float, regression_device: torch.device):
    """Mean PSNR of 8-bit outputs vs targets, measured 2026-12-03; the paper's Table 3: 19.15 and 18.50 ("Ours*")."""
    from torch.nn import functional as F

    from mon.core.path import datasets_dir
    from mon.data.zoo.lol import LOLv1
    try:
        root = datasets_dir() / LOLv1.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    released()  # skip without the weights
    model = load("self_dace", denoise=denoise, device=regression_device)
    psnrs = []
    with torch.no_grad():
        for sample in LOLv1("test"):
            x      = (sample["image"].float() / 255).to(regression_device)
            target = (sample["target"].float() / 255).to(regression_device)
            y = (model(x[None])["enhanced"][0].clamp(0, 1) * 255).round() / 255
            psnrs.append(10 * torch.log10(1 / F.mse_loss(y, target)).item())
    assert len(psnrs) == 15
    assert sum(psnrs) / len(psnrs) == pytest.approx(expected_psnr, abs=5e-3)
