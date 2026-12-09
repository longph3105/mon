"""Tests for ``mon.models.lle.uec`` and the ``msec_pairs`` dataset it trains on.

Parity uses reference values (``OFFICIAL``) from the official code with the three released files, made by
``uec_reference.py`` (it documents how to regenerate them).
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from mon.data.io import write_image
from mon.data.zoo.msec import MSECPairs
from mon.models.lle.uec import UEC, UEC_PAPER_RECIPE, UEC_RECIPE, UECLoss, _step, _tv, uec_init
from mon.models.registry import load
from mon.nn.training import TrainRecipe

_spec = importlib.util.spec_from_file_location("uec_reference", Path(__file__).with_name("uec_reference.py"))
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
loss_inputs, reference_pair, stats = _ref.loss_inputs, _ref.reference_pair, _ref.stats

# Output of ``uec_reference.py`` (official code at b90ac63, torch 2.15, CPU, 2026-12-08).
OFFICIAL: dict = {
    "uec_msec": {
        "enhanced": {
            "shape": [1, 3, 40, 70],
            "sum": 3712.9163715429604,
            "sumsq": 1904.5534410765313,
            "values": [
                0.4233856201171875,
                0.557409942150116,
                0.16225776076316833,
                0.37819817662239075,
                0.4035065770149231,
                0.5881053805351257,
                0.8149691820144653,
            ],
        },
        "alpha": [-0.22368423640727997, -0.13576699793338776, -0.08126185834407806],
    },
    "uec_radiometry": {
        "enhanced": {
            "shape": [1, 3, 40, 70],
            "sum": 3578.334361538291,
            "sumsq": 1779.3506812553296,
            "values": [
                0.46143749356269836,
                0.5325482487678528,
                0.07090815901756287,
                0.35335707664489746,
                0.3772572875022888,
                0.5738144516944885,
                0.777715802192688,
            ],
        },
        "alpha": [-0.2095995396375656, -0.11935849487781525, -0.04111737012863159],
    },
    "uec_tv_msec": {
        "enhanced": {
            "shape": [1, 3, 40, 70],
            "sum": 3547.0009241364896,
            "sumsq": 1757.7266553630634,
            "values": [
                0.3798004984855652,
                0.5277923941612244,
                0.13149826228618622,
                0.349651962518692,
                0.37272414565086365,
                0.552245020866394,
                0.8271463513374329,
            ],
        },
        "alpha": [-0.2144917994737625, -0.12565027177333832, -0.07262232899665833],
    },
    "loss": {"restoration": 0.026580266654491425, "monopoly": 0.11236923187971115, "tv": 0.016814136877655983},
}


def assert_matches(actual: torch.Tensor, expected: dict, atol: float = 1e-5) -> None:
    got = stats(actual)
    assert got["shape"] == expected["shape"]
    n = math.prod(expected["shape"])
    assert got["sum"] == pytest.approx(expected["sum"], abs=atol * n)
    assert got["sumsq"] == pytest.approx(expected["sumsq"], abs=atol * n)
    assert got["values"] == pytest.approx(expected["values"], abs=atol)


def _model(seed: int = 0) -> UEC:
    torch.manual_seed(seed)
    model = UEC()
    with torch.no_grad():  # weights large enough that α and h(x) matter
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model.eval()


# --- Network ---

def test_parameter_count_and_official_state_dict_keys():
    model = UEC()
    assert sum(p.numel() for p in model.parameters()) == 19388  # the paper's Table 4
    assert sorted(model.state_dict()) == sorted([
        "image_encoder.conv1.weight", "image_encoder.conv1.bias", "image_encoder.conv2.weight",
        "image_encoder.conv2.bias", "mExCorrector.ex_block.encoder.weight", "mExCorrector.ex_block.encoder.bias",
        "mExCorrector.ex_block.mid_conv.weight", "mExCorrector.ex_block.mid_conv.bias",
        "mExCorrector.ex_block.decoder.weight", "mExCorrector.ex_block.decoder.bias",
        "mDiffPredictor.fc3.weight", "mDiffPredictor.fc3.bias", "mDiffPredictor.fc4.weight",
        "mDiffPredictor.fc4.bias",
    ])


def test_correct_is_the_official_step():
    model = _model()
    x, ref = torch.rand(1, 3, 40, 70), torch.rand(1, 3, 90, 50)
    size = (256, int(256 * 70 / 40))

    def feature(t: torch.Tensor) -> torch.Tensor:
        f = model.image_encoder
        t = F.relu(f.conv1(F.pad(F.interpolate(t, size=size, mode="bilinear", align_corners=False), (1, 1, 1, 1))))
        t = F.relu(f.conv2(F.pad(t, (1, 1, 1, 1))))
        std, mean = torch.std_mean(t, dim=[2, 3])
        return torch.cat([std, mean, t.amax(dim=(2, 3))], 1)

    p, ex = model.mDiffPredictor, model.mExCorrector.ex_block
    with torch.no_grad():
        alpha = p.fc4(torch.cat([torch.tanh(p.fc3(feature(x))), torch.tanh(p.fc3(feature(ref)))], 1))
        y = ex.decoder(F.leaky_relu(ex.mid_conv(F.leaky_relu(ex.encoder(x)))))
        expected = (alpha * y + (1 - alpha) * x).clamp(0, 1)  # batch 1: [1, 1] broadcasts as upstream
        got, got_alpha = model.correct(x, ref)
    torch.testing.assert_close(got_alpha, alpha)
    torch.testing.assert_close(got, expected)


def test_forward_runs_three_steps_toward_the_reference():
    model = _model()
    x, ref = torch.rand(1, 3, 32, 48), torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x, ref)
        y = x
        for _ in range(3):
            y, _ = model.correct(y, ref)
    assert out["alpha"].shape == (1, 3)
    torch.testing.assert_close(out["enhanced"], y)
    assert out["enhanced"].min() >= 0 and out["enhanced"].max() <= 1


def test_batch_matches_single_images_and_shared_reference():
    model = _model()
    x, ref = torch.rand(3, 3, 32, 48), torch.rand(1, 3, 50, 50)
    with torch.no_grad():
        batch = model(x, ref)["enhanced"]
        single = torch.cat([model(x[i:i + 1], ref)["enhanced"] for i in range(3)])
    torch.testing.assert_close(batch, single, rtol=1e-5, atol=1e-6)


def test_no_reference_means_the_image_itself():
    model = _model()
    x = torch.rand(1, 3, 32, 48)
    with torch.no_grad():
        torch.testing.assert_close(model(x)["enhanced"], model(x, x)["enhanced"])


def test_init_is_normal_002_with_zero_bias():
    torch.manual_seed(0)
    model = UEC()
    uec_init(model)
    w = torch.cat([m.weight.flatten() for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))])
    assert abs(w.std().item() - 0.02) < 0.002
    assert all(not m.bias.any() for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)))


# --- Loss ---

def test_tv_is_the_official_tvloss():
    x = torch.rand(2, 3, 9, 13)
    h_tv = (x[:, :, 1:, :] - x[:, :, :-1, :]).pow(2).sum()
    w_tv = (x[:, :, :, 1:] - x[:, :, :, :-1]).pow(2).sum()
    official = 2 * (h_tv / (3 * 8 * 13) + w_tv / (3 * 9 * 12)) / 2  # TVLoss: sums over the batch, / batch
    torch.testing.assert_close(_tv(x).mean(), official)


def test_loss_terms_match_the_official_backward():
    enhanced, target, dark, bright = (torch.rand(1, 3, 16, 20) for _ in range(4))
    terms = UECLoss().terms(enhanced, target, dark, bright)
    assert set(terms) == {"restoration", "monopoly"}  # released code: no TV
    torch.testing.assert_close(terms["restoration"], F.mse_loss(enhanced, target))
    torch.testing.assert_close(terms["monopoly"], F.relu(dark - bright).mean())
    paper = UECLoss(tv_weight=0.1)
    total = paper(enhanced, target, dark, bright)
    torch.testing.assert_close(total, F.mse_loss(enhanced, target) + F.relu(dark - bright).mean()
                               + 0.1 * _tv(enhanced).mean())
    assert UECLoss(reduction="none").terms(*(torch.rand(2, 3, 8, 8) for _ in range(4)))["monopoly"].shape == (2,)


def test_step_backpropagates_through_every_part():
    model = _model().train()
    batch = {k: torch.rand(1, 3, 32, 40) for k in ("image", "target", "ref_dark", "ref_bright")}
    out = _step(model, UECLoss(tv_weight=0.1), batch)
    assert {"loss", "restoration", "monopoly", "tv", "psnr"} <= set(out)
    out["loss"].backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("recipe", [UEC_RECIPE, UEC_PAPER_RECIPE])
def test_recipes_follow_the_official_script(recipe: TrainRecipe):
    d = recipe.defaults
    assert d["data"] == "msec_pairs" and d["batch_size"] == 1 and d["epochs"] == 200
    assert d["optimizer"] == {"name": "adam", "lr": 1e-4, "betas": [0.9, 0.999]}
    assert d["scheduler"] == {"name": "none"}
    tv = recipe.loss().weights["tv"]  # type: ignore[attr-defined]
    assert (d["resize"], tv) == ((None, 0.0) if recipe is UEC_RECIPE else ([448, 448], 0.1))


# --- Weights ---

@pytest.mark.parametrize("weights", ["msec", "radiometry", "tv_msec"])
def test_released_weights_match_official_outputs(weights: str):
    try:
        model = load("uec", weights)
    except (FileNotFoundError, RuntimeError) as err:  # RuntimeError: no DATA_DIR / ZOO_DIR
        pytest.skip(f"released weights not available: {err}")
    x, ref = reference_pair()
    with torch.no_grad():
        out = model(x, ref)
    expected = OFFICIAL[f"uec_{weights}"]
    assert_matches(out["enhanced"], expected["enhanced"])
    assert out["alpha"][0].tolist() == pytest.approx(expected["alpha"], abs=1e-6)


def test_loss_terms_match_official_values():
    t = loss_inputs()
    terms = UECLoss(tv_weight=1.0).terms(t["enhanced"], t["target"], t["dark"], t["bright"])
    for key in ("restoration", "monopoly", "tv"):
        assert terms[key].item() == pytest.approx(OFFICIAL["loss"][key], rel=1e-6)


@pytest.mark.parametrize("weights", ["msec", "radiometry", "tv_msec"])
def test_released_weights_load(weights: str):
    try:
        model = load("uec", weights)
    except (FileNotFoundError, RuntimeError) as err:  # RuntimeError: no DATA_DIR / ZOO_DIR
        pytest.skip(f"released weights not available: {err}")
    with torch.no_grad():
        out = model(torch.rand(1, 3, 40, 60), torch.rand(1, 3, 40, 60))
    assert out["enhanced"].shape == (1, 3, 40, 60)


# --- msec_pairs ---

def _fake_msec(root: Path, scenes: int = 3) -> Path:
    for s in range(scenes):
        for k in range(1, 6):
            img = torch.full((3, 8, 12), 40 * k + s, dtype=torch.uint8)  # brightness encodes (scene, exposure)
            write_image(img, root / "train" / "images" / f"scene{s}" / f"{k}.JPG")
        write_image(torch.zeros(3, 8, 12, dtype=torch.uint8), root / "train" / "targets" / f"scene{s}.jpg")
    return root


def test_msec_pairs_draws_as_upstream(tmp_path: Path):
    ds = MSECPairs("train", root=_fake_msec(tmp_path / "msec"))
    assert len(ds) == 3
    torch.manual_seed(0)
    swapped = 0
    for _ in range(60):
        index = int(torch.randint(3, ()))
        s = ds[index]
        scene, k = s["meta"].stem.split("/")
        assert scene == f"scene{index}"
        level = {key: round((s[key].float().mean().item() - index) / 40) for key in ("image", "target")}
        assert level["image"] == int(k) and level["image"] != level["target"]
        swapped += level["image"] > level["target"]
        dark, bright = s["ref_dark"].float().mean().item(), s["ref_bright"].float().mean().item()
        assert dark < bright
        assert Path(s["meta"].paths["ref_dark"]).parent.name != scene  # another scene
    assert 10 < swapped < 50  # random order within the pair


@pytest.mark.parametrize("recipe", ["released", "paper"])
def test_training_runs_on_msec_pairs_and_its_checkpoint_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              recipe: str):
    from mon.runners.trainer import train

    _fake_msec(tmp_path / "data" / "datasets" / "msec")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("DATASETS_DIR", raising=False)
    extra = {"resize": [32, 32]} if recipe == "paper" else {}
    run = train({"model": "uec", "recipe": recipe, "epochs": 1, "num_workers": 0, "device": "cpu", "seed": 0,
                 "run_dir": str(tmp_path / "run"), **extra})
    model = load("uec", str(run / "best.pt"))
    with torch.no_grad():
        assert model(torch.rand(1, 3, 24, 24), torch.rand(1, 3, 24, 24))["enhanced"].shape == (1, 3, 24, 24)
