"""Tests for ``mon.data.zoo.bdd100k``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.bdd100k import DET_CLASSES, BDD100KDet, BDD100KDrivable, BDD100KSeg


def test_registered():
    for name, cls, task, splits in (
        ("bdd100k_det", BDD100KDet, Task.DETECT, {Split.TRAIN, Split.VAL, Split.TEST}),
        ("bdd100k_seg", BDD100KSeg, Task.SEGMENT, {Split.TRAIN, Split.VAL}),
        ("bdd100k_drivable", BDD100KDrivable, Task.SEGMENT, {Split.TRAIN, Split.VAL}),
    ):
        assert DATASETS.get(name) is cls and cls.folder == "bdd100k"
        assert DATASETS.entry(name).meta["tasks"] == {task}
        assert DATASETS.entry(name).meta["splits"] == splits
    assert BDD100KDet.classes.names == DET_CLASSES and len(BDD100KSeg.classes) == 19


def _mask(path: StdPath, value: int) -> None:
    write_image(torch.full((1, 4, 6), value, dtype=torch.uint8), path)


def test_det_and_seg(tmp_path: StdPath):
    root = tmp_path / "bdd100k"
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), root / "det" / "val" / "images" / "a.jpg")
    (root / "det" / "val" / "labels").mkdir(parents=True)
    (root / "det" / "val" / "labels" / "a.txt").write_text("2 0.5 0.5 0.5 0.5\n")
    s = BDD100KDet("val", root=root)[0]
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0] and s["labels"].tolist() == [2]
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), root / "seg" / "val" / "images" / "b.jpg")
    _mask(root / "seg" / "val" / "labels" / "b.png", 13)
    assert int(BDD100KSeg("val", root=root)[0]["mask"].max()) == 13


def test_drivable_reads_det_images(tmp_path: StdPath):
    root = tmp_path / "bdd100k"
    write_image(torch.full((3, 4, 6), 90, dtype=torch.uint8), root / "det" / "val" / "images" / "a.jpg")
    _mask(root / "drivable" / "val" / "labels" / "a.png", 1)
    (root / "drivable" / "val" / "images.txt").write_text("bdd100k/det/val/images/a.jpg\n")
    s = BDD100KDrivable("val", root=root)[0]
    assert s["meta"].stem == "a" and s["image"].shape[-2:] == s["mask"].shape[-2:] == (4, 6)
    assert int(s["mask"].max()) == 1


def test_drivable_missing_image(tmp_path: StdPath):
    root = tmp_path / "bdd100k"
    _mask(root / "drivable" / "val" / "labels" / "a.png", 1)
    (root / "drivable" / "val" / "images.txt").write_text("bdd100k/det/val/images/a.jpg\n")
    with pytest.raises(FileNotFoundError, match="1 image or mask"):
        BDD100KDrivable("val", root=root)
    assert len(BDD100KDrivable("val", root=root, on_missing="skip")) == 0


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "bdd100k"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "drivable" / "val" / "images.txt").is_file():
        pytest.skip(f"{root} not built on this machine")
    for cls, counts in (
        (BDD100KDet, {Split.TRAIN: 70000, Split.VAL: 10000, Split.TEST: 20000}),
        (BDD100KSeg, {Split.TRAIN: 6996, Split.VAL: 998}),
        (BDD100KDrivable, {Split.TRAIN: 70000, Split.VAL: 10000}),
    ):
        for split, n in counts.items():
            assert len(cls(split, root=root)) == n
    assert (root / "det" / "classes.txt").read_text().splitlines() == DET_CLASSES
    s = BDD100KDrivable("val", root=root)[0]
    assert s["image"].shape[-2:] == s["mask"].shape[-2:] == (720, 1280)
