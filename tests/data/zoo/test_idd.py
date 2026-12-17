"""Tests for ``mon.data.zoo.idd``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import numpy as np
import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.cityscapes import IGNORE_INDEX
from mon.data.zoo.idd import IDD_CLASSES, IDD_LITE_CLASSES, IDDDetection, idd_level3_ids

COUNTS = {
    "idd_segmentation": {"train": 6993, "val": 981, "test": 2029},
    "idd_20k_part_ii" : {"train": 7034, "val": 1055, "test": 2009},
    "idd_lite"        : {"train": 1403, "val": 204, "test": 404},
    "idd_detection"   : {"train": 31569, "val": 10225, "test": 4794},
}
BOXES = {"train": 381515, "val": 126059}


@pytest.mark.parametrize("name", COUNTS)
def test_registered(name: str):
    entry = DATASETS.entry(name)
    assert entry.meta["tasks"] == {Task.DETECT if name == "idd_detection" else Task.SEGMENT}
    assert entry.meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}


def test_level3_ids():
    out = idd_level3_ids(torch.arange(256, dtype=torch.uint8))
    assert out.dtype == torch.uint8 and out[:35].unique().tolist() == list(range(26))
    assert bool((out[35:] == IGNORE_INDEX).all())
    assert [IDD_CLASSES.by_id(int(out[i])).name for i in (2, 6, 12, 26, 33)] == [
        "drivable fallback", "person", "car", "pole", "sky",
    ]


@pytest.mark.parametrize(("name", "stored", "expected"), [
    ("idd_segmentation", (12, 35), (9, IGNORE_INDEX)),
    ("idd_20k_part_ii", (33, 39), (25, IGNORE_INDEX)),
    ("idd_lite", (3, 255), (3, IGNORE_INDEX)),
])
def test_segmentation_synthetic_folder(tmp_path: StdPath, name: str, stored: tuple, expected: tuple):
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), tmp_path / "val" / "images" / "3_027012.jpg")
    label = torch.full((1, 4, 6), stored[1], dtype=torch.uint8)
    label[:, :2] = stored[0]
    write_image(label, tmp_path / "val" / "labels" / "3_027012.png")
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), tmp_path / "test" / "images" / "4_000001.jpg")
    s = DATASETS.build(name, "val", root=tmp_path)[0]
    assert s["meta"].stem == "3_027012" and s["mask"][0, 0] == expected[0] and s["mask"][3, 0] == expected[1]
    assert set(DATASETS.build(name, "test", root=tmp_path)[0]) == {"image", "meta"}


def test_detection_synthetic_folder(tmp_path: StdPath):
    stem = "frontFar_BLR-2018-03-22_17-39-26_2_frontFar_001542_r"
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / "val" / "images" / f"{stem}.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / f"{stem}.txt").write_text("5 0.5 0.5 0.2 0.5\n")
    s = IDDDetection("val", root=tmp_path)[0]
    assert s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0]]
    assert IDDDetection.classes is not None and IDDDetection.classes.by_id(int(s["labels"][0])).name == "autorickshaw"


@pytest.mark.slow
@pytest.mark.parametrize("name", COUNTS)
def test_real_counts_and_samples(name: str):
    try:
        root = datasets_dir() / name
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    classes = {*range(len(IDD_LITE_CLASSES if name == "idd_lite" else IDD_CLASSES)), IGNORE_INDEX}
    seen = set()
    for split, n in COUNTS[name].items():
        ds = DATASETS.build(name, split, root=root)
        stems = {stem for stem, _ in ds.items()}
        assert len(ds) == len(stems) == n and not stems & seen
        seen |= stems
        for i in np.linspace(0, n - 1, 5).astype(int).tolist():
            s = ds[i]
            if "mask" in s:
                assert s["mask"].shape == s["image"].shape[-2:] and set(s["mask"].unique().tolist()) <= classes
        if name == "idd_detection" and split in BOXES:
            rows = [line.split() for _, p in ds.items() for line in p["objects"].read_text().splitlines()]
            assert len(rows) == BOXES[split] and {int(r[0]) for r in rows} == set(range(15))
            for cx, cy, w, h in (map(float, r[1:]) for r in rows):  # clipped to the image by make_idd_detection.sh
                assert 0 < w <= 1 and 0 < h <= 1 and cx - w / 2 > -1e-6 and cx + w / 2 < 1 + 1e-6
                assert cy - h / 2 > -1e-6 and cy + h / 2 < 1 + 1e-6
