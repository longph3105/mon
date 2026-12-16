"""Tests for ``mon.data.zoo.dronergbt``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch
from torchvision import tv_tensors

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.dronergbt import DroneRGBT


def test_registered():
    assert DATASETS.get("dronergbt") is DroneRGBT
    assert DATASETS.entry("dronergbt").meta["tasks"] == {Task.COUNT}
    assert DATASETS.entry("dronergbt").meta["splits"] == {Split.TRAIN, Split.TEST}


def test_samples(tmp_path: StdPath):
    for d in ("images", "infrared"):
        write_image(torch.zeros((3, 8, 10), dtype=torch.uint8), tmp_path / "test" / d / "1.jpg")
    (tmp_path / "test" / "points").mkdir()
    (tmp_path / "test" / "points" / "1.txt").write_text("1 2\n1 2\n9 7\n")
    s = DroneRGBT("test", root=tmp_path)[0]
    assert set(s) == {"image", "infrared", "points", "meta"} and s["infrared"].shape == (3, 8, 10)
    assert isinstance(s["points"], tv_tensors.KeyPoints) and s["points"].canvas_size == (8, 10)
    assert s["points"].tolist() == [[1.0, 2.0], [1.0, 2.0], [9.0, 7.0]]  # repeated points are kept


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "dronergbt"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, pairs, people in (("train", 1807, 121558), ("test", 1800, 54391)):
        ds = DroneRGBT(split, root=root)
        assert len(ds) == pairs
        assert sum(p["points"].read_text().count("\n") for _, p in ds.items()) == people
        assert ds[0]["image"].shape == ds[0]["infrared"].shape == (3, 512, 640)
