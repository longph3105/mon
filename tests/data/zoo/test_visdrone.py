"""Tests for ``mon.data.zoo.visdrone``: a synthetic folder, plus checks on the real data when present."""

import json
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.visdrone import VisDrone2019DET, VisDrone2019DETChallenge


def _real_root() -> StdPath:
    try:
        root = datasets_dir() / "visdrone2019_det"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    return root


def test_registered():
    assert DATASETS.get("visdrone2019_det") is VisDrone2019DET
    assert DATASETS.get("visdrone2019_det_challenge") is VisDrone2019DETChallenge
    assert DATASETS.entry("visdrone2019_det").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("visdrone2019_det").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert DATASETS.entry("visdrone2019_det_challenge").meta["splits"] == {Split.TEST}
    assert len(VisDrone2019DET.classes) == 10


def test_yolo_boxes(tmp_path: StdPath):
    write_image(torch.zeros((3, 100, 200), dtype=torch.uint8), tmp_path / "val" / "images" / "a.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / "a.txt").write_text("9 0.5 0.5 0.1 0.2\n")
    s = VisDrone2019DET("val", root=tmp_path)[0]
    assert s["labels"].tolist() == [9]
    assert [round(v) for v in s["boxes"][0].tolist()] == [90, 40, 110, 60]


def test_challenge_is_images_only(tmp_path: StdPath):
    write_image(torch.zeros((3, 8, 8), dtype=torch.uint8), tmp_path / "test_challenge" / "images" / "a.jpg")
    assert set(VisDrone2019DETChallenge("test", root=tmp_path)[0]) == {"image", "meta"}


@pytest.mark.slow
def test_real_counts():
    root = _real_root()
    assert (root / "classes.txt").read_text().splitlines() == list(VisDrone2019DET.classes.names)
    for split, images, boxes in (("train", 6471, 343200), ("val", 548, 38759), ("test", 1610, 75102)):
        assert len(VisDrone2019DET(split, root=root)) == images
        coco = json.loads((root / split / "annotations.json").read_text())
        assert len(coco["images"]) == images
        assert sum(not a["iscrowd"] for a in coco["annotations"]) == boxes
    assert len(VisDrone2019DETChallenge("test", root=root)) == 1580


@pytest.mark.slow
def test_real_yolo_matches_coco():
    root = _real_root()
    coco = json.loads((root / "val" / "annotations.json").read_text())
    ids = {im["file_name"][:-4]: im["id"] for im in coco["images"]}
    s = VisDrone2019DET("val", root=root)[0]
    rows = [a for a in coco["annotations"] if a["image_id"] == ids[s["meta"].stem] and not a["iscrowd"]]
    assert s["labels"].tolist() == [a["category_id"] - 1 for a in rows]
    expected = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in rows)], dtype=torch.float32)
    assert torch.allclose(s["boxes"].as_subclass(torch.Tensor), expected, atol=0.01)


@pytest.mark.slow
def test_real_splits_disjoint():
    root = _real_root()
    stems = [{p.stem for p in (root / d / "images").iterdir()} for d in ("train", "val", "test", "test_challenge")]
    assert len(set.union(*stems)) == sum(map(len, stems))
