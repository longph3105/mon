"""Tests for ``mon.data.zoo.widerperson``: a synthetic folder, plus checks on the real data when present."""

from collections import Counter
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.widerperson import WiderPerson

EXPECTED = {Split.TRAIN: (8000, [160757, 1474, 70599]), Split.VAL: (1000, [17833, 185, 9335])}  # images, boxes by class


def test_registered():
    assert DATASETS.get("widerperson") is WiderPerson
    assert DATASETS.entry("widerperson").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("widerperson").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert WiderPerson.classes is not None
    assert WiderPerson.classes.names == ["pedestrian", "rider", "partially-visible person"]


def test_loads_synthetic_folder(tmp_path: StdPath):
    for split in ("train", "test"):
        write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / split / "images" / "000040.jpg")
    (tmp_path / "train" / "labels").mkdir(parents=True)
    (tmp_path / "train" / "labels" / "000040.txt").write_text("0 0.5 0.5 0.2 0.5\n2 0.5 0.5 0.5 0.5\n")
    s = WiderPerson("train", root=tmp_path)[0]
    assert set(s) == {"image", "boxes", "labels", "meta"} and s["labels"].tolist() == [0, 2]
    assert s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0], [15.0, 10.0, 45.0, 30.0]]
    assert set(WiderPerson("test", root=tmp_path)[0]) == {"image", "meta"}


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "widerperson"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    stems: dict[str, str] = {}
    for split, (n_images, n_boxes) in EXPECTED.items():
        items = WiderPerson(split, root=root).items()
        assert len(items) == n_images
        rows = [line.split() for _, p in items for line in p["objects"].read_text().splitlines()]
        counts = Counter(r[0] for r in rows)
        assert [counts[str(k)] for k in range(3)] == n_boxes and len(rows) == sum(n_boxes)
        for cx, cy, w, h in (map(float, r[1:]) for r in rows):
            assert 0 < w <= 1 and 0 < h <= 1 and cx - w / 2 > -1e-6 and cx + w / 2 < 1 + 1e-6
            assert cy - h / 2 > -1e-6 and cy + h / 2 < 1 + 1e-6
        stems |= {stem: split for stem, _ in items}
    test = [stem for stem, _ in WiderPerson("test", root=root).items()]
    assert len(test) == 4382 and not set(test) & set(stems) and len(stems) == 9000
