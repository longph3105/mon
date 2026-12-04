"""Tests for ``mon.data.zoo.llvip``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.llvip import LLVIP

EXPECTED = {Split.TRAIN: (12025, 34130), Split.TEST: (3463, 8302)}


def test_registered():
    assert DATASETS.get("llvip") is LLVIP and LLVIP.folder == "llvip"
    assert DATASETS.entry("llvip").meta["tasks"] == {Task.DETECT, Task.LLE}
    assert DATASETS.entry("llvip").meta["splits"] == {Split.TRAIN, Split.TEST}
    assert LLVIP.classes is not None and LLVIP.classes.names == ["person"]


def test_loads_pair_and_boxes(tmp_path: StdPath):
    write_image(torch.full((3, 40, 60), 10, dtype=torch.uint8), tmp_path / "test" / "images" / "190001.jpg")
    write_image(torch.full((3, 40, 60), 200, dtype=torch.uint8), tmp_path / "test" / "infrared" / "190001.jpg")
    (tmp_path / "test" / "labels").mkdir(parents=True)
    (tmp_path / "test" / "labels" / "190001.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    s = LLVIP("test", root=tmp_path)[0]
    assert set(s) == {"image", "infrared", "boxes", "labels", "meta"}
    assert s["image"].shape == s["infrared"].shape == (3, 40, 60)
    assert int(s["image"].float().mean()) < 50 < int(s["infrared"].float().mean())
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0] and s["labels"].tolist() == [0]


def test_missing_infrared(tmp_path: StdPath):
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), tmp_path / "test" / "images" / "190001.jpg")
    (tmp_path / "test" / "infrared").mkdir(parents=True)
    (tmp_path / "test" / "labels").mkdir(parents=True)
    with pytest.raises(ValueError, match="infrared: 1 missing"):
        LLVIP("test", root=tmp_path)


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "llvip"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, (n_images, n_boxes) in EXPECTED.items():
        ds = LLVIP(split, root=root)
        assert len(ds) == n_images
        total = sum(sum(1 for line in p["objects"].read_text().splitlines() if line.strip()) for _, p in ds.items())
        assert total == n_boxes
        s = ds[0]
        assert s["image"].shape == s["infrared"].shape == (3, 1024, 1280)
