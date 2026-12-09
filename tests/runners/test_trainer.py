"""Tests for ``mon.runners.trainer`` and ``mon train`` (tiny synthetic data; CPU unless marked ``gpu``)."""

import csv
import dataclasses
import math
from pathlib import Path as StdPath

import pytest
import torch
import yaml

from mon.data.io import write_image
from mon.models.registry import MODELS, load
from mon.nn.training import TrainRecipe
from mon.runners import trainer
from mon.runners.cli import main
from mon.runners.trainer import TrainConfig, resolve_train_config, train

FAST = {"resize": [32, 32], "batch_size": 2, "num_workers": 0, "device": "cpu", "seed": 0}


def _images(root: StdPath, n: int = 4, size: tuple[int, int] = (40, 48), *, seed: int = 0) -> StdPath:
    gen = torch.Generator().manual_seed(seed)
    for i in range(n):
        write_image(torch.randint(0, 120, (3, *size), dtype=torch.uint8, generator=gen), root / f"{i:02d}.png")
    return root


@pytest.fixture
def folder(tmp_path: StdPath) -> StdPath:
    return _images(tmp_path / "train")


def _cfg(folder: StdPath, tmp_path: StdPath, **kw: object) -> dict[str, object]:
    return {"model": "zero_dce", "data": str(folder), "epochs": 1, "run_dir": str(tmp_path / "run"), **FAST, **kw}


# --- Config ---

def test_recipe_defaults_sit_under_user_values():
    cfg = resolve_train_config({"model": "zero_dce", "epochs": 3})
    assert (cfg.data, cfg.resize, cfg.batch_size, cfg.grad_clip) == ("sice_me", [512, 512], 8, 0.1)
    assert (cfg.optimizer.name, cfg.optimizer.lr, cfg.optimizer.weight_decay, cfg.epochs) == ("adam", 1e-4, 1e-4, 3)
    pp = resolve_train_config({"model": "zero_dce++", "model_args": {"num_iters": 8}})
    assert pp.resize == [512, 512] and pp.model_args == {"scale_factor": 1.0, "num_iters": 8}
    zig = resolve_train_config({"model": "zero_ig", "data": "x"})
    assert zig.shuffle is False and zig.eval_mode_after == 1  # the official script's eval-mode switch
    assert resolve_train_config({"model": "zero_ig", "data": "x", "eval_mode_after": None}).eval_mode_after is None
    assert resolve_train_config({"model": "zero_dce"}).eval_mode_after is None


@pytest.mark.parametrize(("cfg", "match"), [
    ({"data": "x"}, "model is required"),
    ({"model": "dccnet", "data": "x"}, "no training recipe"),
    ({"model": "sci"}, "names no training set"),
    ({"model": "zero_dce", "optimizer": {"name": "lion"}}, "optimizer.name"),
    ({"model": "zero_dce", "monitor": "psnr"}, "needs val_data"),
    ({"model": "zero_dce", "resize": [32]}, r"resize must be \[H, W\]"),
    ({"model": "zero_dce", "eval_mode_after": -1}, "eval_mode_after"),
])
def test_invalid_configs(cfg: dict, match: str):
    with pytest.raises(ValueError, match=match):
        resolve_train_config(cfg)


def test_registry_recipes_resolve():
    trainable = [e.name for e in MODELS.entries() if e.meta.get("train")]
    assert trainable == ["rf_zero_dce", "sce", "sci", "sci++", "self_dace", "self_dace++", "uec",
                         "zero_dce", "zero_dce++", "zero_dce_tiny", "zero_didce", "zero_ig", "zero_leinr"]
    for name in trainable:
        for recipe in trainer.recipe_names(name):
            assert isinstance(trainer._recipe(name, recipe or None), TrainRecipe)


def test_named_recipes_and_the_default():
    assert trainer.recipe_names("zero_dce") == [""] and trainer.recipe_names("dccnet") == []
    assert trainer.recipe_names("self_dace") == ["stage1", "stage2"]
    assert resolve_train_config({"model": "self_dace"}).recipe is None  # the default: stage1
    assert resolve_train_config({"model": "self_dace"}).epochs == 500
    assert resolve_train_config({"model": "self_dace", "recipe": "stage2"}).epochs == 1000


@pytest.mark.parametrize(("cfg", "match"), [
    ({"model": "self_dace", "recipe": "stage3"}, "has no recipe 'stage3'"),
    ({"model": "zero_dce", "recipe": "stage2"}, "has one training recipe"),
])
def test_unknown_recipe_names_raise(cfg: dict, match: str):
    with pytest.raises(ValueError, match=match):
        resolve_train_config(cfg)


# --- Runs ---

def test_run_writes_log_checkpoints_and_loadable_weights(folder: StdPath, tmp_path: StdPath):
    run = train(_cfg(folder, tmp_path, epochs=2, save_every=1))
    assert {p.name for p in run.iterdir()} == {"config.yaml", "log.csv", "last.ckpt", "best.pt",
                                               "epoch_0001.pt", "epoch_0002.pt"}
    rows = list(csv.DictReader((run / "log.csv").open()))
    assert [r["epoch"] for r in rows] == ["1", "2"] and rows[1]["step"] == "4"
    assert {"train/loss", "train/spatial", "train/exposure", "train/color", "train/smoothness"} <= set(rows[0])
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["seed"] == 0 and saved["optimizer"]["lr"] == 1e-4  # recipe value recorded
    model = load("zero_dce", weights=str(run / "best.pt"))
    assert model(torch.rand(1, 3, 16, 16))["enhanced"].shape == (1, 3, 16, 16)


def test_resume_continues_exactly(folder: StdPath, tmp_path: StdPath):
    straight = train(_cfg(folder, tmp_path, epochs=3, hflip=True, run_dir=str(tmp_path / "a")))
    part     = train(_cfg(folder, tmp_path, epochs=1, hflip=True, run_dir=str(tmp_path / "b")))
    resumed  = train({"resume": str(part), "epochs": 3})
    a = torch.load(straight / "last.ckpt", weights_only=True)
    b = torch.load(resumed / "last.ckpt", weights_only=True)
    assert a["step"] == b["step"] == 6
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    rows = list(csv.DictReader((resumed / "log.csv").open()))
    assert [r["epoch"] for r in rows] == ["1", "2", "3"]
    assert train({"resume": str(resumed / "last.ckpt"), "epochs": 3}) == resumed  # done: no-op
    with pytest.raises(ValueError, match="only"):
        train({"resume": str(resumed), "batch_size": 4})


@pytest.mark.parametrize(("scheduler", "factors"), [
    ({"name": "none"}, [1, 1, 1, 1]),
    ({"name": "step", "step_size": 2, "gamma": 0.5}, [1, 1, 0.5, 0.5]),
    ({"name": "multistep", "milestones": [1, 3], "gamma": 0.1}, [1, 0.1, 0.1, 0.01]),
    ({"name": "cosine"}, [1, (1 + math.cos(math.pi / 4)) / 2, 0.5, (1 + math.cos(3 * math.pi / 4)) / 2]),
])
def test_schedulers_step_once_per_epoch(scheduler: dict, factors: list[float], folder: StdPath, tmp_path: StdPath):
    run  = train(_cfg(folder, tmp_path, epochs=4, scheduler=scheduler))
    lrs  = [float(r["lr"]) for r in csv.DictReader((run / "log.csv").open())]  # the LR each epoch trained with
    base = resolve_train_config({"model": "zero_dce"}).optimizer.lr
    assert lrs == pytest.approx([base * f for f in factors], rel=1e-6)


def test_scheduler_can_step_after_every_update(folder: StdPath, tmp_path: StdPath):
    sched = {"name": "step", "step_size": 2, "gamma": 0.5, "interval": "step"}
    run  = train(_cfg(folder, tmp_path, epochs=2, batch_size=1, scheduler=sched))  # 4 updates per epoch
    rows = list(csv.DictReader((run / "log.csv").open()))
    base = resolve_train_config({"model": "zero_dce"}).optimizer.lr
    assert [r["step"] for r in rows] == ["4", "8"]
    assert [float(r["lr"]) for r in rows] == pytest.approx([base / 4, base / 16], rel=1e-6)  # after 4, 8 updates


@pytest.mark.parametrize(("sched", "match"), [
    ({"name": "step", "interval": "batch"}, "scheduler.interval"),
    ({"name": "cosine", "interval": "step"}, "needs step or multistep"),
])
def test_invalid_scheduler_interval(sched: dict, match: str, folder: StdPath, tmp_path: StdPath):
    with pytest.raises(ValueError, match=match):
        train(_cfg(folder, tmp_path, scheduler=sched))


def test_unknown_scheduler_raises(folder: StdPath, tmp_path: StdPath):
    with pytest.raises(ValueError, match="scheduler.name"):
        train(_cfg(folder, tmp_path, scheduler={"name": "linear"}))


def test_longer_cosine_resume_anneals_over_the_new_epochs(folder: StdPath, tmp_path: StdPath):
    def lrs(run: StdPath) -> list[float]:
        return [float(r["lr"]) for r in csv.DictReader((run / "log.csv").open())]

    cosine   = {"scheduler": {"name": "cosine"}}
    straight = train(_cfg(folder, tmp_path, epochs=4, run_dir=str(tmp_path / "a"), **cosine))
    part     = train(_cfg(folder, tmp_path, epochs=2, run_dir=str(tmp_path / "b"), **cosine))
    resumed  = train({"resume": str(part), "epochs": 4})
    # Epochs 3-4 follow the 4-epoch curve (lr0/2, then lr0·(1 + cos 3π/4)/2), not the saved T_max=2,
    # which had reached eta_min and would cosine back up.
    assert lrs(resumed)[2:] == pytest.approx(lrs(straight)[2:], rel=1e-6)
    assert lrs(resumed)[2] == pytest.approx(lrs(straight)[0] / 2, rel=1e-6)
    sched = torch.load(resumed / "last.ckpt", weights_only=True)["scheduler"]
    assert sched["T_max"] == 4 and sched["last_epoch"] == 4


def test_multi_optimizer_resume_continues_exactly(tmp_path: StdPath):
    folder   = _images(tmp_path / "train", n=6, size=(16, 24))
    cfg      = {"model": "sci++", "data": str(folder), "num_workers": 0, "device": "cpu"}
    straight = train({**cfg, "epochs": 4, "run_dir": str(tmp_path / "a")})
    part     = train({**cfg, "epochs": 2, "run_dir": str(tmp_path / "b")})
    resumed  = train({"resume": str(part), "epochs": 4})
    a = torch.load(straight / "last.ckpt", weights_only=True)
    b = torch.load(resumed / "last.ckpt", weights_only=True)
    assert a["step"] == b["step"] == 24 and set(b["optimizer"]) == {"ha", "hb"}
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    for n in ("ha", "hb"):  # 24 steps: ha at ≡ 1–6 (mod 10), hb at ≡ 8, 9
        steps = {int(s["step"]) for s in b["optimizer"][n]["state"].values()}
        assert steps == ({16} if n == "ha" else {4}), (n, steps)


def test_recipe_optimizer_groups_are_validated():
    def step(model, loss, batch):  # noqa: ANN001, ANN202
        return {}

    with pytest.raises(ValueError, match="together"):
        TrainRecipe(loss=torch.nn.L1Loss, step=step, optimizers={"a": ("x",)})
    with pytest.raises(ValueError, match="disjoint"):
        TrainRecipe(loss=torch.nn.L1Loss, step=step, optimizers={"a": ("x",), "b": ("x",)}, schedule=lambda s: "a")


def test_recipe_step_mapping_needs_one_step_per_optimizer():
    def step(model, loss, batch):  # noqa: ANN001, ANN202
        return {}

    with pytest.raises(ValueError, match="one step per optimizer"):
        TrainRecipe(loss=torch.nn.L1Loss, step={"a": step}, optimizers={"a": ("x",), "b": ("y",)},
                    schedule=lambda s: "a")
    with pytest.raises(ValueError, match="one step per optimizer"):
        TrainRecipe(loss=torch.nn.L1Loss, step={"a": step})


class _TwoParts(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Conv2d(3, 3, 1)
        self.b = torch.nn.Conv2d(3, 3, 1)


def _two_part_recipe(seen: list) -> TrainRecipe:
    def step_a(model, loss, batch):  # noqa: ANN001, ANN202
        seen.append(("a", batch["epoch"], batch["epochs"], model.b.weight.requires_grad))
        batch["shared"] = batch["image"] * 2
        return {"loss": model.a(batch["image"]).square().mean()}

    def step_b(model, loss, batch):  # noqa: ANN001, ANN202
        seen.append(("b", "shared" in batch, model.a.weight.requires_grad))
        return {"loss": model.b(batch["shared"]).abs().mean(), "extra": torch.tensor(1.0)}

    return TrainRecipe(loss=torch.nn.L1Loss, step={"a": step_a, "b": step_b},
                       optimizers={"a": ("a",), "b": ("b",)}, schedule=lambda s: ("a", "b"),
                       defaults={"per_optimizer": {"b": {"optimizer": {"lr": 0.5}, "grad_clip": None}}})


def test_several_updates_per_step_with_per_optimizer_settings(folder: StdPath, tmp_path: StdPath,
                                                              monkeypatch: pytest.MonkeyPatch):
    seen: list = []
    recipe, real_entry = _two_part_recipe(seen), MODELS.entry
    monkeypatch.setattr(trainer, "_recipe", lambda name, r=None: recipe)
    monkeypatch.setattr(MODELS, "entry", lambda name: dataclasses.replace(real_entry(name), obj=_TwoParts))
    run = train(_cfg(folder, tmp_path, model="zero_dce", epochs=2, grad_clip=0.1,
                     optimizer={"name": "sgd", "lr": 0.1}))
    ckpt = torch.load(run / "last.ckpt", weights_only=True)
    assert ckpt["optimizer"]["a"]["param_groups"][0]["lr"] == 0.1
    assert ckpt["optimizer"]["b"]["param_groups"][0]["lr"] == 0.5
    assert seen[0] == ("a", 0, 2, False) and seen[1] == ("b", True, False) and seen[-2][1] == 1
    row = next(csv.DictReader((run / "log.csv").open()))
    assert {"train/loss", "train/loss_a", "train/loss_b", "train/b_extra"} <= set(row)
    assert math.isclose(float(row["train/loss"]), float(row["train/loss_a"]) + float(row["train/loss_b"]),
                        rel_tol=1e-6)


def test_per_optimizer_names_are_checked(folder: StdPath, tmp_path: StdPath):
    with pytest.raises(ValueError, match="not optimizers"):
        train(_cfg(folder, tmp_path, model="sci++", per_optimizer={"x": {"grad_clip": 1.0}}))
    with pytest.raises(ValueError, match="unknown keys"):
        resolve_train_config({"model": "sci++", "data": "x", "per_optimizer": {"ha": {"lr": 1.0}}})
    with pytest.raises(ValueError, match="per_optimizer.ha.optimizer.name"):
        resolve_train_config({"model": "sci++", "data": "x", "per_optimizer": {"ha": {"optimizer": {"name": "x"}}}})


def test_existing_run_dir_raises(folder: StdPath, tmp_path: StdPath):
    train(_cfg(folder, tmp_path))
    with pytest.raises(FileExistsError, match="exist_ok"):
        train(_cfg(folder, tmp_path))


def test_validation_with_targets_and_best_by_metric(tmp_path: StdPath, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "datasets" / "lol_v1"
    for split in ("train", "test"):
        _images(root / split / "images", n=2, seed=1)
        _images(root / split / "targets", n=2, seed=2)
    monkeypatch.setenv("DATASETS_DIR", str(tmp_path / "datasets"))
    run = train({"model": "zero_dce", "data": "lol_v1", "val_data": "lol_v1", "epochs": 2, "val_every": 2,
                 "run_dir": str(tmp_path / "run"), **FAST})
    rows = list(csv.DictReader((run / "log.csv").open()))
    assert rows[0]["val/psnr"] == "" and float(rows[1]["val/psnr"]) > 0  # validated on epoch 2 only
    best = torch.load(run / "last.ckpt", weights_only=True)["best"]
    assert best["name"] == "psnr" and best["epoch"] == 2


def test_fr_metrics_without_targets_raise(folder: StdPath, tmp_path: StdPath):
    with pytest.raises(ValueError, match="no targets"):
        train(_cfg(folder, tmp_path, val_data=str(folder)))


@pytest.mark.parametrize("model", [
    "rf_zero_dce", "sci", "sci++", "self_dace", "zero_dce++", "zero_dce_tiny", "zero_ig",
])
def test_each_recipe_trains_one_epoch(model: str, folder: StdPath, tmp_path: StdPath):
    run = train(_cfg(folder, tmp_path, model=model, batch_size=1))
    row = next(csv.DictReader((run / "log.csv").open()))
    assert float(row["train/loss"]) > 0 and row["step"] == "4"


def test_eval_mode_after_switches_the_model_for_later_epochs(
    folder: StdPath, tmp_path: StdPath, monkeypatch: pytest.MonkeyPatch,
):
    real, modes = trainer._recipe("zero_dce"), []

    def step(model, loss, batch):
        modes.append(model.training)
        return real.step(model, loss, batch)

    monkeypatch.setattr(trainer, "_recipe", lambda name, recipe=None: TrainRecipe(loss=real.loss, step=step))
    train(_cfg(folder, tmp_path, epochs=3, eval_mode_after=1))
    assert modes == [True, True, False, False, False, False]  # 2 steps per epoch


def test_validation_keeps_the_training_mode():
    model = torch.nn.BatchNorm2d(3).eval()
    trainer._validate_epoch(model, [], {}, 1, None, torch.device("cpu"))
    assert not model.training


def test_non_finite_loss_raises(folder: StdPath, tmp_path: StdPath, monkeypatch: pytest.MonkeyPatch):
    real = trainer._recipe("zero_dce")
    bad  = TrainRecipe(loss=real.loss, step=lambda m, loss, b: {"loss": m(b["image"])["enhanced"].sum() * float("nan")})
    monkeypatch.setattr(trainer, "_recipe", lambda name, recipe=None: bad)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        train(_cfg(folder, tmp_path))


@pytest.mark.gpu
def test_amp_on_cuda(folder: StdPath, tmp_path: StdPath):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    run = train(_cfg(folder, tmp_path, device="cuda", amp=True))
    assert torch.load(run / "last.ckpt", weights_only=True)["scaler"]["scale"] > 0


def test_cli_train(folder: StdPath, tmp_path: StdPath, capsys: pytest.CaptureFixture[str]):
    args = ["train", "model=zero_dce", f"data={folder}", "epochs=1", f"run_dir={tmp_path / 'cli'}",
            "resize=[32,32]", "batch_size=2", "num_workers=0", "device=cpu", "seed=0"]
    assert main(args) == 0 and capsys.readouterr().out.strip().endswith("cli")


def test_full_config_instance_overrides_recipe(folder: StdPath, tmp_path: StdPath):
    cfg = resolve_train_config(TrainConfig(model="zero_dce", data=str(folder)))
    assert cfg.optimizer.lr == 1e-3 and cfg.resize is None  # schema defaults, not the recipe's


def test_cache_gives_identical_training(folder: StdPath, tmp_path: StdPath):
    plain  = train(_cfg(folder, tmp_path, epochs=2, run_dir=str(tmp_path / "plain")))
    cached = train(_cfg(folder, tmp_path, epochs=2, cache=True, num_workers=2, run_dir=str(tmp_path / "cached")))
    a = torch.load(plain / "last.ckpt", weights_only=True)["model"]
    b = torch.load(cached / "last.ckpt", weights_only=True)["model"]
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    with pytest.raises(ValueError, match="deterministic"):
        resolve_train_config({"model": "zero_dce", "cache": True, "hflip": True})


@pytest.mark.gpu
def test_device_cache_matches_ram_cache(folder: StdPath, tmp_path: StdPath):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    ram = train(_cfg(folder, tmp_path, device="cuda", cache=True, run_dir=str(tmp_path / "ram")))
    gpu = train(_cfg(folder, tmp_path, device="cuda", cache=True, cache_device="device", run_dir=str(tmp_path / "gpu")))
    a = torch.load(ram / "last.ckpt", weights_only=True)["model"]
    b = torch.load(gpu / "last.ckpt", weights_only=True)["model"]
    assert all(torch.allclose(v, b[k], atol=1e-6) for k, v in a.items())


def test_auto_batch_size_is_opt_in(folder: StdPath, tmp_path: StdPath):
    assert resolve_train_config({"model": "zero_dce"}).batch_size == 8  # the recipe's, unless asked
    assert resolve_train_config({"model": "zero_dce", "batch_size": "auto"}).batch_size == "auto"
    with pytest.raises(ValueError, match="batch_size must be"):
        resolve_train_config({"model": "zero_dce", "batch_size": 0})
    with pytest.raises(ValueError, match="needs a CUDA device"):
        train(_cfg(folder, tmp_path, batch_size="auto"))


@pytest.mark.gpu
def test_auto_batch_size_on_cuda(folder: StdPath, tmp_path: StdPath, caplog: pytest.LogCaptureFixture):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    run = train(_cfg(folder, tmp_path, device="cuda", batch_size="auto"))
    chosen = yaml.safe_load((run / "config.yaml").read_text())["batch_size"]
    assert chosen == 4  # capped by the 4 training images; a power of two
    assert "does not reproduce the paper" in caplog.text  # recipe batch 8 != 4


@pytest.mark.gpu
def test_resume_on_cuda(folder: StdPath, tmp_path: StdPath):
    """The checkpoint loads onto the GPU; its RNG states must still restore (they need CPU tensors)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    part = train(_cfg(folder, tmp_path, epochs=1, device="cuda", run_dir=str(tmp_path / "gpu")))
    resumed = train({"resume": str(part), "epochs": 2})
    assert torch.load(resumed / "last.ckpt", weights_only=True)["epoch"] == 2


def test_train_transform_keeps_pixels_in_range():
    from torchvision import tv_tensors  # noqa: PLC0415

    from mon.runners.trainer import _train_transform  # noqa: PLC0415

    x = torch.zeros(3, 64, 64, dtype=torch.uint8)
    x[:, :, 32:] = 255                                       # a sharp edge: bicubic overshoots both ways
    cfg = resolve_train_config({"model": "zero_dce", "resize": [24, 24]})
    out = _train_transform(cfg, 1)({"image": tv_tensors.Image(x)})["image"]
    assert out.shape == (3, 24, 24) and out.dtype == torch.float32
    assert out.min() >= 0 and out.max() <= 1
