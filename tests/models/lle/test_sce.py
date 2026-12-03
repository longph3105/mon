"""Tests for ``mon.models.lle.sce``.

Parity uses reference values (``OFFICIAL``) from the official code (``inference.ipynb``'s ``gen_lut`` and Triton
kernels, ``train.py``), made by ``sce_reference.py`` (it documents how to regenerate them; CUDA and Triton).
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from mon.data.io import write_image
from mon.models.lle.sce import SCE, SCE_RECIPE, SCELoss, csi, dense_curve, dual_curve, make_luts
from mon.models.registry import load
from mon.runners.trainer import train

_spec = importlib.util.spec_from_file_location("sce_reference", Path(__file__).with_name("sce_reference.py"))
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
curve_params, image_levels, reference_input, stats = (
    _ref.curve_params, _ref.image_levels, _ref.reference_input, _ref.stats,
)

# Output of ``sce_reference.py`` (official code at 273df11, torch 2.15, RTX 3090, 2026-12-04).
OFFICIAL: dict = {
    "lut": {
        "shape": [2, 256, 16, 16],
        "sum": 57132.482934512525,
        "sumsq": 45497.83704768903,
        "values": [0.0, 0.0, 0.0, 0.050202809274196625, 0.00446475250646472, 0.2962498962879181, 1.0],
    },
    "csi_ln": {
        "shape": [2, 3, 37, 53],
        "sum": 1023078.6958553321,
        "sumsq": 194904348.11108798,
        "values": [
            168.0001678466797,
            241.8070831298828,
            150.35707092285156,
            5.426520347595215,
            0.06391983479261398,
            246.88893127441406,
            221.07275390625,
        ],
    },
    "csi_last": {
        "shape": [2, 3, 37, 53],
        "sum": 1020175.9459496834,
        "sumsq": 193971075.6819836,
        "values": [
            168.00006103515625,
            250.51336669921875,
            144.93763732910156,
            5.178788185119629,
            0.1493176817893982,
            246.88894653320312,
            223.72811889648438,
        ],
    },
    "bilinear": {
        "shape": [2, 3, 37, 53],
        "sum": 1038288.3255538658,
        "sumsq": 198470691.65607703,
        "values": [
            168.0,
            241.6792449951172,
            154.90005493164062,
            7.12544584274292,
            0.005609382875263691,
            248.5849151611328,
            221.50331115722656,
        ],
    },
    "train": {
        "enhanced": {
            "shape": [2, 3, 24, 36],
            "sum": 1373.272807582503,
            "sumsq": 930.1765584971067,
            "values": [
                0.2708841562271118,
                0.8337063789367676,
                0.062460366636514664,
                0.00010022000060416758,
                0.22124464809894562,
                0.00025027396623045206,
                0.9671640396118164,
            ],
        },
        "his": 8.00186824798584,
        "lut_tv": 0.019478315487504005,
    },
}


def assert_matches(actual: torch.Tensor, expected: dict, atol: float = 1e-5) -> None:
    got = stats(actual)
    assert got["shape"] == expected["shape"]
    n = math.prod(expected["shape"])
    assert got["sum"] == pytest.approx(expected["sum"], abs=atol * n)
    assert got["sumsq"] == pytest.approx(expected["sumsq"], abs=atol * n * 255)
    assert got["values"] == pytest.approx(expected["values"], abs=atol)


def official_luts() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The quantized LUTs (``0…255``), image levels and cell colors the reference fed to the kernels."""
    lut = (make_luts(curve_params()) * 255).to(torch.uint8).float()
    image = image_levels()
    return lut, image, F.interpolate(image.float(), (16, 16))


# --- Parity with the official code ---

def test_luts_match_official_gen_lut():
    assert_matches(make_luts(curve_params()), OFFICIAL["lut"])


def test_csi_matches_the_earlier_official_kernel():
    lut, image, color = official_luts()
    assert_matches(csi(lut, image, color, log=torch.log), OFFICIAL["csi_ln"], atol=2e-3)  # 0…255 scale


def test_the_last_official_kernel_differs_by_its_spatial_weights_not_its_log():
    """The last kernel's 1-D ``u``·``v`` bug (module docstring): ``log2`` vs ``ln`` barely matters, the bug does."""
    lut, image, color = official_luts()
    n = image.numel()
    log2, ln = csi(lut, image, color).double().sum().item(), csi(lut, image, color, log=torch.log).double().sum().item()
    assert abs(log2 - ln) < 1e-3 * n
    assert abs(log2 - OFFICIAL["csi_last"]["sum"]) > 0.1 * n


def test_bilinear_matches_official_triton_kernel():
    lut, image, _ = official_luts()
    assert_matches(csi(lut, image, None), OFFICIAL["bilinear"], atol=2e-3)


def test_dense_curve_and_histogram_term_match_official_training_forward():
    enhanced, his = dense_curve(reference_input(), curve_params(), with_his=True)
    assert_matches(enhanced, OFFICIAL["train"]["enhanced"])
    assert his is not None and his.mean().item() == pytest.approx(OFFICIAL["train"]["his"], rel=1e-5)


def test_lut_smoothness_matches_official_training_step():
    loss = SCELoss(exposure_weight=0.0, tv_weight=1.0, his_weight=0.0)
    params = curve_params()
    terms = loss.terms(torch.rand(2, 3, 32, 32), params)
    assert terms["lut_tv"].item() == pytest.approx(OFFICIAL["train"]["lut_tv"], rel=1e-4)


def test_dual_curve_follows_the_paper():
    x = torch.linspace(0, 1, 101)
    a = torch.tensor(0.7)
    assert torch.allclose(dual_curve(x, a, a), x + a * x * (1 - x))  # α1 = α2: Zero-DCE's quadratic curve
    dark_only = dual_curve(x, torch.tensor(0.0), a)                    # the paper's α1 (dark term)
    assert (dark_only - x)[:50].mean() > (dark_only - x)[51:].mean() > 0
    assert dual_curve(x, -a, a).min() >= 0 and dual_curve(x, a, -a).max() <= 1


# --- Model ---

def test_network_matches_the_paper():
    model = SCE()
    assert sum(p.numel() for p in model.parameters()) == 29_528  # the paper: 29.5k
    with torch.no_grad():
        params = model.estimate(torch.rand(1, 3, 300, 500))
    assert params.shape == (1, 8, 16, 16) and params.abs().max() <= 1
    assert SCE(global_curve=True).estimate(torch.rand(1, 3, 64, 64)).shape == (1, 8, 1, 1)
    with pytest.raises(ValueError, match="interpolation"):
        SCE(interpolation="nearest")  # type: ignore[arg-type]


def test_eval_paths_agree_closely_and_training_is_dense():
    torch.manual_seed(0)
    model = SCE()
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.normal_(m.weight, 0.0, 0.05)
    x = (torch.rand(1, 3, 1, 1) * 0.3 + 0.1).expand(1, 3, 48, 64).contiguous()  # flat: interpolation can't matter
    with torch.no_grad():
        model.train()
        dense = model(x)["enhanced"]
        model.eval()
        out = {i: SCE(interpolation=i, quantize=False).eval() for i in ("csi", "bilinear", "dense")}
        for m in out.values():
            m.load_state_dict(model.state_dict())
        res = {i: m(x)["enhanced"] for i, m in out.items()}
    assert torch.equal(res["dense"], dense)
    level = (x * 255).round() / 255  # the LUT path reads 8-bit levels
    assert torch.allclose(res["csi"], dense_curve(level, model.estimate(x))[0], atol=1e-5)
    assert torch.allclose(res["bilinear"], res["csi"], atol=1e-5)


def test_quantized_luts_and_outputs():
    model = SCE().eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 40, 40))
    assert torch.equal(out["lut"] * 255, (out["lut"] * 255).round())  # 8-bit tables
    assert out["enhanced"].min() >= 0 and out["enhanced"].max() <= 1 + 1e-6


def test_csi_prefers_cells_of_similar_color():
    lut = torch.zeros(1, 256, 2, 2)
    lut[:, :, 0, 0], lut[:, :, 0, 1] = 10.0, 200.0                      # left cell dark output, right cell bright
    lut[:, :, 1, 0], lut[:, :, 1, 1] = 10.0, 200.0
    color = torch.zeros(1, 3, 2, 2)
    color[:, :, :, 1] = 250.0                                           # right cells are bright
    mid = torch.full((1, 3, 1, 9), 240.0)                               # a bright pixel row
    plain, colored = csi(lut, mid, None), csi(lut, mid, color)
    assert (colored[..., 4] > plain[..., 4]).all()                      # pulled toward the similar (right) cell


def test_load_has_no_released_weights():
    with pytest.raises(ValueError, match="no pretrained weights"):
        load("sce")
    assert isinstance(load("sce", weights=None), SCE)


# --- Training ---

def test_loss_terms_and_recipe():
    loss = SCELoss()
    assert loss.weights == {"exposure": 3.0, "lut_tv": 300.0, "his": 1.0}
    x = torch.rand(2, 3, 32, 32) * 0.3
    params = torch.zeros(2, 8, 16, 16)
    terms = loss.terms(x, params)  # identity curves: T' = 1 in each of the 4 steps, flat LUTs
    assert terms["his"].item() == pytest.approx(4.0) and terms["lut_tv"].item() == 0.0
    d = SCE_RECIPE.defaults
    assert (d["crop"], d["batch_size"], d["epochs"], d["data"]) == (256, 16, 27, "sice")
    assert d["optimizer"] == {"name": "adam", "lr": 1e-4} and d["scheduler"] == {"name": "cosine", "eta_min": 1e-6}


def test_training_runs_and_its_checkpoint_loads(tmp_path: Path):
    gen = torch.Generator().manual_seed(0)
    for i in range(4):
        write_image(torch.randint(0, 120, (3, 40, 48), dtype=torch.uint8, generator=gen), tmp_path / "d" / f"{i}.png")
    run = train({"model": "sce", "data": str(tmp_path / "d"), "epochs": 1, "crop": 32, "batch_size": 2,
                 "num_workers": 0, "device": "cpu", "seed": 0, "run_dir": str(tmp_path / "run")})
    model = load("sce", str(run / "best.pt"))
    with torch.no_grad():
        assert model(torch.rand(1, 3, 24, 24))["enhanced"].shape == (1, 3, 24, 24)
