"""Tests for ``mon.data.zoo.ua_detrac``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.ua_detrac import UADETRAC

EXPECTED = {Split.TRAIN: (82085, 598281), Split.TEST: (56167, 675774)}


def test_registered():
    assert DATASETS.get("ua_detrac") is UADETRAC and UADETRAC.folder == "ua_detrac"
    assert DATASETS.entry("ua_detrac").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("ua_detrac").meta["splits"] == {Split.TRAIN, Split.TEST}
    assert UADETRAC.classes is not None and UADETRAC.classes.names == ["car", "bus", "van", "others"]


def test_loads_synthetic_folder(tmp_path: StdPath):
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / "test" / "images" / "MVI_39031_img00001.jpg")
    (tmp_path / "test" / "labels").mkdir(parents=True)
    (tmp_path / "test" / "labels" / "MVI_39031_img00001.txt").write_text("2 0.5 0.5 0.5 0.5\n0 0.25 0.25 0.1 0.1\n")
    s = UADETRAC("test", root=tmp_path)[0]
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0] and s["labels"].tolist() == [2, 0]


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "ua_detrac"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, (n_images, n_boxes) in EXPECTED.items():
        ds = UADETRAC(split, root=root)
        assert len(ds) == n_images
        total = sum(sum(1 for line in p["objects"].read_text().splitlines() if line.strip()) for _, p in ds.items())
        assert total == n_boxes
        s = ds[0]
        assert s["image"].shape == (3, 540, 960) and int(s["labels"].max()) < 4
