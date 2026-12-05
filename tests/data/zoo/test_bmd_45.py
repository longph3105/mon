"""Tests for ``mon.data.zoo.bmd_45``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.bmd_45 import BMD45


def test_registered():
    assert DATASETS.get("bmd_45") is BMD45
    assert DATASETS.entry("bmd_45").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("bmd_45").meta["splits"] == {Split.TRAIN, Split.VAL}
    assert len(BMD45.classes) == 13


def test_yolo_boxes(tmp_path: StdPath):
    write_image(torch.zeros((3, 100, 200), dtype=torch.uint8), tmp_path / "val" / "images" / "57.png")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / "57.txt").write_text("7 0.5 0.5 0.1 0.2\n")
    s = BMD45("val", root=tmp_path)[0]
    assert s["labels"].tolist() == [7]
    assert [round(v) for v in s["boxes"][0].tolist()] == [90, 40, 110, 60]


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "bmd_45"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    assert len(BMD45("train", root=root)) == 35752
    val = BMD45("val", root=root)
    assert len(val) == 10178
    assert (root / "classes.txt").read_text().splitlines() == list(BMD45.classes.names)
