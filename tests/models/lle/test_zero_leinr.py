"""Tests for ``mon.models.lle.zero_leinr``.

Parity uses reference values (``OFFICIAL``) from the official code (``arch_enhance_net.py``, ``arch_unet.py``,
``Myloss.py``, ``utils.py``, ``train.py``), made by ``zero_leinr_reference.py`` (it documents how to regenerate
them; CUDA).
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from mon.models.lle.zero_leinr import (
    ZERO_LEINR_RECIPE, ColorAngleLoss, ZeroLEINR, ZeroLEINRLoss, add_poisson_noise, fuse, merge_official,
    pair_indices, subsample,
)
from mon.models.lle.zero_leinr import _reflect_index
from mon.models.registry import load
from mon.data.io import write_image
from mon.runners.trainer import resolve_train_config, train

_spec = importlib.util.spec_from_file_location("zero_leinr_reference",
                                               Path(__file__).with_name("zero_leinr_reference.py"))
assert _spec and _spec.loader
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
fixed_params, reference_input, stats = _ref.fixed_params, _ref.reference_input, _ref.stats

# Output of ``zero_leinr_reference.py`` (official code at 22756bf, torch 2.15, RTX 3090, 2026-12-04).
OFFICIAL: dict = {
    "fused": {
        "shape": [2, 3, 24, 36],
        "sum": 1101.6771493125707,
        "sumsq": 292.95059702848494,
        "values": [
            0.16319496929645538,
            0.2649414837360382,
            0.05185840278863907,
            0.16957134008407593,
            0.25252264738082886,
            0.1958989053964615,
            0.2972410321235657,
        ],
    },
    "enhanced": {
        "shape": [2, 3, 24, 36],
        "sum": 314.5504111982882,
        "sumsq": 21.735416662970856,
        "values": [
            0.031147964298725128,
            0.031136032193899155,
            0.03117264434695244,
            0.031182466074824333,
            0.0647420734167099,
            0.0861336812376976,
            0.0861002504825592,
        ],
    },
    "branch_1": {
        "smoothness": 0.8121768832206726,
        "spatial": 9.752146752362023e-07,
        "color": 0.05251128226518631,
        "exposure": 1.5204559564590454,
    },
    "branch_2": {
        "smoothness": 0.7256302237510681,
        "spatial": 5.178101218916709e-06,
        "exposure": 1.5025732517242432,
        "angle": 0.15861882269382477,
    },
    "denoise": {
        "pairs": [
            "02770631510253626174247466336221",
            "02312402301555712347256212547740",
            "32273062336232146256303355665750",
            "02164312504514736207067670511241",
            "54217174650366652727543575637237",
            "40511541643201215743142066554704",
            "74276135163755242737527263455367",
            "67176217662174612255527252075440",
            "00056567574337166104327772576736",
            "63424305325435527436641367250541",
            "65076724443777311105514416074763",
            "15215667613172267610733141310222",
            "05707472444135737523325722651065",
            "31030761276022422717667602166510",
            "43675112434523704325341554123327",
            "13500560454566753607705550372257",
            "11521015057255701617167204606501",
            "01016103661317477715355357115652",
            "57613067254107445162534456410162",
            "55034746273033403532706665173214",
            "73545255353652747560567365063772",
            "46103144714745205356132431711432",
            "37414706722021025065072571266262",
            "61076410524621764200215300351320",
            "63217621415306341126066350715363",
            "57260623143116141436662113275131",
            "76707641630127604650550501340210",
            "77207603357301774217573212177432",
            "43661572175631606742776026022276",
            "47776650046757627024716354401465",
            "21764564405621266260773245336230",
            "23270621664615035126116340321641",
            "03310331270240207742166234745257",
            "44531533127233074212140651002705",
            "42570303107207423226567710575376",
            "12363210536027770445020064701751",
            "05025515317142557007373733320224",
            "66747173407500132715750544034476",
            "17412340363532642446741336302001",
            "65253630261120266046155540445656",
            "30105525467631612713070464773465",
            "61160045735544657540473025072210",
            "70612550415077213110506206522140",
            "72274542772442565265246611747377",
            "42427601246706033615052173544472",
            "02122631133045461401625142224161",
            "76417342205056632521235511535235",
            "00766452407650077301101232371723",
            "17673426354313224236766162755267",
            "35441133634466605440677344634001",
            "31411323236621234677206252670610",
            "55105026247276573253331732176526",
            "36133173113176550412112205403536",
            "32737112663721310051157431627513",
            "63515643465631725572227625476011",
            "56702067552757152277065673746536",
            "33324605340521767724523672575701",
            "06716620037163604643644412464704",
            "44353471370366312375675013331767",
            "17541413743130226452027001542713",
            "05537774777440704100616313112750",
            "02272475735677766567227636764576",
            "37422160532252307455256656161130",
            "65124347751150541403274122727002",
        ],
        "sub1": {
            "shape": [2, 3, 32, 32],
            "sum": 1307.3546781353652,
            "sumsq": 348.444820513481,
            "values": [
                0.16319496929645538,
                0.16267982125282288,
                0.07863899320363998,
                0.036409344524145126,
                0.06739762425422668,
                0.18177363276481628,
                0.25560060143470764,
            ],
        },
        "rec": 0.03287626802921295,
        "reg": 0.019725903868675232,
    },
}


def _close(got: torch.Tensor, want: dict, rtol: float = 1e-4) -> None:
    s = stats(got)
    assert s["shape"] == want["shape"]
    assert math.isclose(s["sum"], want["sum"], rel_tol=rtol, abs_tol=1e-3)
    assert math.isclose(s["sumsq"], want["sumsq"], rel_tol=rtol, abs_tol=1e-3)
    assert np.allclose(s["values"], want["values"], rtol=rtol, atol=1e-5)


def _fixed_model() -> ZeroLEINR:
    model = ZeroLEINR().eval()
    for offset, part in enumerate((model.enh_b1, model.enh_b2, model.denoiser)):
        fixed_params(part, offset)
    return model


# --- Model ---

def test_forward_any_size():
    model = ZeroLEINR().eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 37, 53))
    assert out["enhanced"].shape == out["fused"].shape == (2, 3, 37, 53)


@pytest.mark.parametrize(("n", "size"), [(1, 5), (2, 9), (3, 20), (400, 608), (7, 7)])
def test_reflect_index_matches_numpy_pad(n: int, size: int):
    want = np.pad(np.arange(n), (0, size - n), "reflect") if n > 1 else np.zeros(size, dtype=int)
    assert _reflect_index(n, size, torch.device("cpu")).tolist() == want.tolist()


def test_fuse_takes_norm_of_first_and_direction_of_second():
    a, b = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8) + 0.1
    y = fuse(a, b)
    assert torch.allclose(y.norm(dim=1), a.norm(dim=1), atol=1e-6)
    assert torch.allclose(F.normalize(y, dim=1), F.normalize(b, dim=1), atol=1e-6)


def test_merge_official_prefixes_parts():
    model = ZeroLEINR()
    sd = model.state_dict()
    parts = {p: {k.removeprefix(p + "."): v for k, v in sd.items() if k.startswith(p + ".")}
             for p in ("enh_b1", "enh_b2", "denoiser")}
    parallel = {f"module.{k}": v for k, v in parts["denoiser"].items()}  # DataParallel
    ZeroLEINR().load_state_dict(merge_official(parts["enh_b1"], parts["enh_b2"], parallel), strict=True)


def test_registry_loads_without_weights():
    assert isinstance(load("zero_leinr", weights=None), ZeroLEINR)


# --- Neighbor2Neighbor subsampling ---

def _official_subimages(img: torch.Tensor, rd_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``utils.generate_mask_pair`` with a given draw, then ``generate_subimages`` (CPU port)."""
    n, c, h, w = img.shape
    idx_pair = torch.tensor(_ref.PAIRS)[rd_idx.flatten()]
    idx_pair += torch.arange(0, n * h // 2 * w // 2 * 4, 4).reshape(-1, 1)
    subs = []
    for k in (0, 1):
        mask = torch.zeros(n * h // 2 * w // 2 * 4, dtype=torch.bool)
        mask[idx_pair[:, k]] = True
        sub = torch.zeros(n, c, h // 2, w // 2)
        for i in range(c):
            unf = F.unfold(img[:, i:i + 1], 2, stride=2).view(n, 4, h // 2, w // 2)
            picked = unf.permute(0, 2, 3, 1).reshape(-1)[mask]
            sub[:, i:i + 1] = picked.reshape(n, h // 2, w // 2, 1).permute(0, 3, 1, 2)
        subs.append(sub)
    return subs[0], subs[1]


@pytest.mark.parametrize("size", [(8, 12), (10, 6)])  # the official index arithmetic needs even sizes
def test_subsample_matches_official_masks(size: tuple[int, int]):
    img   = torch.rand(2, 3, *size)
    pairs = pair_indices(2, *size)
    want  = _official_subimages(img, pairs)
    got   = subsample(img, pairs)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


def test_poisson_noise_keeps_mean():
    x = torch.full((4, 3, 64, 64), 0.3)
    y = add_poisson_noise(x)
    assert y.shape == x.shape and abs(y.mean().item() - 0.3) < 0.02 and y.std() > 0.01


# --- Losses ---

def test_color_angle_is_zero_for_scaled_colors_and_reduces():
    x = torch.rand(2, 3, 8, 8) + 0.1
    assert ColorAngleLoss()(x, 1.7 * x).item() < 0.2  # the clamp at 0.999999 leaves ~0.08°
    y = torch.zeros_like(x)
    y[:, 0] = 1.0
    x[:, 1:] = 0.0
    x[:, 0] = 0.0
    x[:, 1] = 1.0
    assert torch.allclose(ColorAngleLoss(reduction="none")(x, y), torch.full((2,), 90.0), atol=0.1)


def test_combined_forward_is_refused():
    with pytest.raises(TypeError, match="branch_1"):
        ZeroLEINRLoss()(torch.rand(1, 3, 8, 8))


# --- Parity ---

def test_inference_matches_official():
    model = _fixed_model().cuda() if torch.cuda.is_available() else _fixed_model()
    x = reference_input().to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(x)
    _close(out["fused"], OFFICIAL["fused"])
    _close(out["enhanced"], OFFICIAL["enhanced"], rtol=1e-3)  # 8-bit rounding can flip a level


def test_branch_losses_match_official():
    model, loss, x = _fixed_model(), ZeroLEINRLoss(), reference_input()
    with torch.no_grad():
        o1, o2 = model.enh_b1(x), model.enh_b2(x)
        t1 = loss.branch_1.terms(o1["enhanced"], o1["curve"], x)
        t2 = loss.branch_2(o2["enhanced"], o2["curve"], x)
    for got, want in ((t1, OFFICIAL["branch_1"]), (t2, OFFICIAL["branch_2"])):
        assert got.keys() == want.keys()
        for k in got:
            assert math.isclose(got[k].item(), want[k], rel_tol=1e-4, abs_tol=1e-7), k


def test_denoise_loss_matches_official():
    model, loss, x = _fixed_model(), ZeroLEINRLoss(), reference_input(2, _ref.DENOISE_SIZE, _ref.DENOISE_SIZE)
    want = OFFICIAL["denoise"]
    with torch.no_grad():
        fused = model.enhance(x)
        b, _, h, w = fused.shape
        pairs = torch.tensor([int(d) for row in want["pairs"] for d in row]).view(b, h // 2, w // 2)
        sub1, sub2 = subsample(fused, pairs)
        den1, den2 = subsample(model.denoiser(fused), pairs)
        terms = loss.denoise(model.denoiser(sub1), sub2, den1 - den2, _ref.EPOCH / _ref.EPOCHS)
    _close(sub1, want["sub1"])
    assert math.isclose(terms["rec"].item(), want["rec"], rel_tol=1e-4)
    assert math.isclose(terms["reg"].item(), want["reg"], rel_tol=1e-4)


# --- Training ---

def test_recipe_resolves_official_settings():
    cfg = resolve_train_config({"model": "zero_leinr"})
    assert (cfg.data, cfg.resize, cfg.batch_size, cfg.epochs, cfg.grad_clip) == ("sice_me", [256, 256], 16, 100, 0.1)
    assert (cfg.optimizer.lr, cfg.optimizer.weight_decay) == (6e-4, 1e-5)
    den = cfg.per_optimizer["denoiser"]
    assert den["optimizer"]["lr"] == 1e-4 and den["scheduler"]["milestones"] == [19, 39, 59, 79]
    assert ZERO_LEINR_RECIPE.schedule is not None and ZERO_LEINR_RECIPE.schedule(1) == ("enh_b1", "enh_b2", "denoiser")


def test_train_step_shares_one_noisy_input(monkeypatch: pytest.MonkeyPatch):
    calls = []
    real  = add_poisson_noise

    def counting(image: torch.Tensor, lam: tuple[float, float] = (5.0, 50.0)) -> torch.Tensor:
        calls.append(1)
        return real(image, lam)

    monkeypatch.setattr("mon.models.lle.zero_leinr.add_poisson_noise", counting)
    model, loss = ZeroLEINR(), ZeroLEINRLoss()
    batch = {"image": torch.rand(2, 3, 64, 64), "epoch": 1, "epochs": 4}
    assert isinstance(ZERO_LEINR_RECIPE.step, dict)
    outs = {n: fn(model, loss, batch) for n, fn in ZERO_LEINR_RECIPE.step.items()}
    assert len(calls) == 1
    assert set(outs["denoiser"]) == {"loss", "rec", "reg"} and outs["denoiser"]["reg"] > 0
    assert set(outs["enh_b2"]) == {"loss", "spatial", "exposure", "angle", "smoothness"}


def test_trains_and_resumes_on_cpu(tmp_path: Path):
    gen = torch.Generator().manual_seed(0)
    for i in range(4):
        write_image(torch.randint(0, 120, (3, 40, 48), dtype=torch.uint8, generator=gen), tmp_path / "d" / f"{i}.png")
    cfg = {"model": "zero_leinr", "data": str(tmp_path / "d"), "resize": [64, 64], "batch_size": 2,
           "num_workers": 0, "device": "cpu", "seed": 0}
    run = train({**cfg, "epochs": 2, "run_dir": str(tmp_path / "run")})
    ckpt = torch.load(run / "last.ckpt", weights_only=True)
    assert ckpt["step"] == 4 and set(ckpt["optimizer"]) == {"enh_b1", "enh_b2", "denoiser"}
    assert ckpt["optimizer"]["denoiser"]["param_groups"][0]["lr"] == 1e-4
    with pytest.raises(ValueError, match="multiples of 64"):
        train({**cfg, "resize": [32, 32], "epochs": 1, "run_dir": str(tmp_path / "small")})
