"""Tests for ``mon.data.zoo.msec``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch
from torchvision import tv_tensors

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.msec import MSEC, MSECExpertA, MSECExpertB, MSECExpertD, MSECExpertE

EXPERTS = {"a": MSECExpertA, "b": MSECExpertB, "d": MSECExpertD, "e": MSECExpertE}


def _img(value: int) -> torch.Tensor:
    return torch.full((3, 4, 6), value, dtype=torch.uint8)


def _scene(root: StdPath, split: str, scene: str, targets: tuple[str, ...] = ("targets",)) -> None:
    for k in range(1, 6):
        write_image(_img(10 * k), root / split / "images" / scene / f"{k}.JPG", quality=100)
    for i, t in enumerate(targets):
        write_image(_img(200 + i), root / split / t / f"{scene}.jpg", quality=100)


# --- Registration ---

def test_registered():
    assert DATASETS.get("msec") is MSEC
    assert DATASETS.entry("msec").meta["tasks"] == {Task.LLE}
    assert DATASETS.entry("msec").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert MSEC.folder == "msec"


@pytest.mark.parametrize(("expert", "cls"), EXPERTS.items())
def test_expert_variants_registered(expert: str, cls: type):
    assert DATASETS.get(f"msec_expert_{expert}") is cls
    assert DATASETS.entry(f"msec_expert_{expert}").meta["tasks"] == {Task.LLE}
    assert DATASETS.entry(f"msec_expert_{expert}").meta["splits"] == {Split.TEST}
    assert cls.folder == "msec"  # a view of msec/test


# --- Synthetic folders ---

def test_pairs_each_exposure_with_its_scene_target(tmp_path: StdPath):
    _scene(tmp_path, "train", "a0002-dgw_005")
    _scene(tmp_path, "train", "a0001-jmac_DSC1459")
    ds = MSEC("train", root=tmp_path)
    assert len(ds) == 10
    assert [ds[i]["meta"].stem for i in range(5)] == [f"a0001-jmac_DSC1459/{k}" for k in range(1, 6)]
    s = ds[7]
    assert set(s) == {"image", "target", "meta"} and isinstance(s["target"], tv_tensors.Image)
    assert s["meta"].paths["target"].name == "a0002-dgw_005.jpg"
    assert ds[0]["meta"].paths["target"] == ds[4]["meta"].paths["target"]


def test_missing_scene_target(tmp_path: StdPath):
    _scene(tmp_path, "val", "a0024-_DSC8932")
    _scene(tmp_path, "val", "a0075-x", targets=())
    with pytest.raises(ValueError, match="target: 5 missing"):
        MSEC("val", root=tmp_path)
    assert len(MSEC("val", root=tmp_path, on_missing="skip")) == 5


def test_expert_variants_use_their_targets(tmp_path: StdPath):
    targets = ("targets", "targets_a", "targets_b", "targets_d", "targets_e")
    _scene(tmp_path, "test", "a0016-jmac_MG_0795", targets=targets)
    assert MSEC("test", root=tmp_path)[0]["meta"].paths["target"].parent.name == "targets"
    for expert, cls in EXPERTS.items():
        ds = cls("test", root=tmp_path)
        assert len(ds) == 5 and ds[2]["meta"].stem == "a0016-jmac_MG_0795/3"
        assert ds[2]["meta"].paths["target"].parent.name == f"targets_{expert}"
        with pytest.raises(ValueError, match="no 'train' split"):
            cls("train", root=tmp_path)


# --- Real data ---

@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "msec"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in {Split.TRAIN: 17675, Split.VAL: 750, Split.TEST: 5905}.items():
        ds = MSEC(split, root=root)
        assert len(ds) == n
        s = ds[0]
        assert s["image"].shape == s["target"].shape
    for cls in EXPERTS.values():
        assert len(cls("test", root=root)) == 5905
