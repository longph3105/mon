"""Tests for ``mon.data.zoo.imagenet``: a synthetic folder, plus checks on the real data when present."""

import random
from collections import Counter
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.imagenet import ImageNet


def test_registered():
    assert DATASETS.get("imagenet") is ImageNet
    assert DATASETS.entry("imagenet").meta["tasks"] == {Task.CLASSIFY}
    assert DATASETS.entry("imagenet").meta["splits"] == {Split.TRAIN, Split.VAL}


def test_samples(tmp_path: StdPath):
    (tmp_path / "classes.txt").write_text("n01440764\nn01443537\n")
    write_image(torch.zeros((3, 8, 12), dtype=torch.uint8), tmp_path / "val/n01443537/ILSVRC2012_val_00000262.jpg")
    (tmp_path / "test_unlabeled" / "images").mkdir(parents=True)  # not read
    ds = ImageNet("val", root=tmp_path)
    assert len(ds) == 1 and int(ds[0]["label"]) == 1
    assert ds[0]["image"].shape == (3, 8, 12) and ds[0]["meta"].stem == "n01443537/ILSVRC2012_val_00000262"


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "imagenet"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    wnids = (root / "classes.txt").read_text().split()
    assert len(wnids) == 1000 and wnids == sorted(wnids)
    assert [line.split(" ", 1)[0] for line in (root / "synsets.txt").read_text().splitlines()] == wnids
    rng = random.Random(0)
    for split, n, lo, hi in (("train", 1281167, 732, 1300), ("val", 50000, 50, 50)):
        ds = ImageNet(split, root=root)
        counts = Counter(ds.labels)
        assert len(ds) == n and len(counts) == 1000
        assert (min(counts.values()), max(counts.values())) == (lo, hi)
        for i in rng.sample(range(n), 50):
            s = ds[i]
            assert s["image"].shape[0] == 3 and s["image"].dtype == torch.uint8
            assert wnids[int(s["label"])] == s["meta"].stem.split("/")[0]
