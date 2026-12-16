"""Tests for ``mon.data.zoo.dronecrowd``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.dronecrowd import DroneCrowd


def test_registered():
    assert DATASETS.get("dronecrowd") is DroneCrowd
    assert DATASETS.entry("dronecrowd").meta["tasks"] == {Task.COUNT}
    assert DATASETS.entry("dronecrowd").meta["splits"] == {Split.TRAIN, Split.TEST}


def test_samples(tmp_path: StdPath):
    write_image(torch.zeros((3, 8, 16), dtype=torch.uint8), tmp_path / "test" / "images" / "img011001.jpg")
    for d in ("points", "seq"):
        (tmp_path / "test" / d).mkdir()
    (tmp_path / "test" / "points" / "img011001.txt").write_text("3 4\n15 7.5\n")
    (tmp_path / "test" / "seq" / "00011.xml").write_text("<annotations/>")  # not read
    ds = DroneCrowd("test", root=tmp_path)
    assert len(ds) == 1 and set(ds[0]) == {"image", "points", "meta"}
    assert ds[0]["points"].tolist() == [[3.0, 4.0], [15.0, 7.5]]


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "dronecrowd"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    stems: dict[str, set[str]] = {}
    for split, seqs, frames, heads in (("train", 82, 24600, 3629202), ("test", 30, 9000, 1235078)):
        ds = DroneCrowd(split, root=root)
        assert len(ds) == frames
        assert len(list((root / split / "seq").glob("*.xml"))) == seqs
        assert sum(p["points"].read_text().count("\n") for _, p in ds.items()) == heads
        stems[split] = {stem for stem, _ in ds.items()}
    val = {line.removesuffix(".jpg") for line in (root / "val_images.txt").read_text().splitlines()}
    assert len(val) == 360 and val <= stems["test"]
    assert not stems["train"] & stems["test"]
