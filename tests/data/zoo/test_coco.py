"""Tests for ``mon.data.zoo.coco``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch
from torchvision import tv_tensors

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.coco import COCO

EXPECTED = {Split.TRAIN: (118287, 849947), Split.VAL: (5000, 36335)}


def test_registered():
    assert DATASETS.get("coco") is COCO and COCO.folder == "coco"
    assert DATASETS.entry("coco").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("coco").meta["splits"] == {Split.TRAIN, Split.VAL}


def test_classes():
    assert COCO.classes is not None and len(COCO.classes) == 80
    assert [c.name for c in COCO.classes][:3] == ["person", "bicycle", "car"]
    assert [(c.id, c.source_id) for c in COCO.classes][11:13] == [(11, 13), (12, 14)]  # COCO ids skip 12


def test_loads_synthetic_folder(tmp_path: StdPath):
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / "val" / "images" / "000000000139.jpg")
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / "val" / "images" / "000000000285.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / "000000000139.txt").write_text("79 0.5 0.5 0.5 0.5\n0 0.25 0.25 0.1 0.1\n")
    (tmp_path / "val" / "labels" / "000000000285.txt").write_text("")  # an image without boxes
    ds = COCO("val", root=tmp_path)
    assert len(ds) == 2
    s = ds[0]
    assert isinstance(s["boxes"], tv_tensors.BoundingBoxes) and s["boxes"].shape == (2, 4)
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0]  # XYXY pixels on 60×40
    assert s["labels"].tolist() == [79, 0]
    assert ds[1]["boxes"].shape == (0, 4)


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "coco"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, (n_images, n_boxes) in EXPECTED.items():
        ds = COCO(split, root=root)
        assert len(ds) == n_images
        total = sum(sum(1 for line in p["objects"].read_text().splitlines() if line.strip()) for _, p in ds.items())
        assert total == n_boxes
        s = ds[0]
        assert s["image"].dtype == torch.uint8 and s["image"].shape[0] == 3
        assert int(s["labels"].max()) < 80
