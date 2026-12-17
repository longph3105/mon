"""Tests for ``mon.data.zoo.crowdhuman``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.crowdhuman import CrowdHuman


def test_registered():
    assert DATASETS.get("crowdhuman") is CrowdHuman
    assert DATASETS.entry("crowdhuman").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("crowdhuman").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert CrowdHuman.classes is not None and CrowdHuman.classes.names == ["person"]


def test_loads_synthetic_folder(tmp_path: StdPath):
    image, stem = torch.zeros(3, 40, 60, dtype=torch.uint8), "273271,1a0"  # upstream ids have a comma
    write_image(image, tmp_path / "val" / "images" / f"{stem}.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.5\n")
    write_image(image, tmp_path / "test" / "images" / "1066405,2b.jpg")
    s = CrowdHuman("val", root=tmp_path)[0]
    assert s["meta"].stem == stem and s["labels"].tolist() == [0]
    assert s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0]]
    assert set(CrowdHuman("test", root=tmp_path)[0]) == {"image", "meta"}


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "crowdhuman"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    stems = {}
    for split, n_images, n_boxes in (("train", 15000, 339565), ("val", 4370, 99481)):
        items = CrowdHuman(split, root=root).items()
        stems[split] = {k for k, _ in items}
        rows = [line.split() for _, p in items for line in p["objects"].read_text().splitlines()]
        assert len(items) == n_images and len(rows) == n_boxes and {r[0] for r in rows} == {"0"}
        for cx, cy, w, h in (map(float, r[1:]) for r in rows):  # clipped to the image by make_crowdhuman.sh
            assert 0 < w <= 1 and 0 < h <= 1 and cx - w / 2 > -1e-6 and cx + w / 2 < 1 + 1e-6
            assert cy - h / 2 > -1e-6 and cy + h / 2 < 1 + 1e-6
    stems["test"] = {k for k, _ in CrowdHuman("test", root=root).items()}
    assert len(stems["test"]) == 5018 and len(set.union(*stems.values())) == 15000 + 4370 + 5018
