"""Tests for ``mon.data.zoo.traffic_cam``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.traffic_cam import TrafficCAM, TrafficCAMUnlabelled

EXPECTED = {
    TrafficCAM:           ("traffic_cam", {Split.TRAIN: 2264, Split.VAL: 210, Split.TEST: 1530}),
    TrafficCAMUnlabelled: ("traffic_cam_unlabelled", {Split.TRAIN: 58684}),
}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name, splits = EXPECTED[cls]
    assert DATASETS.get(name) is cls
    assert DATASETS.entry(name).meta["tasks"] == {Task.SEGMENT}
    assert DATASETS.entry(name).meta["splits"] == set(splits)


def test_mask_pairs(tmp_path: StdPath):
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), tmp_path / "val" / "images" / "v_frame0.jpg")
    write_image(torch.full((1, 4, 6), 7, dtype=torch.uint8), tmp_path / "val" / "labels" / "v_frame0.png")
    s = TrafficCAM("val", root=tmp_path)[0]
    assert s["meta"].stem == "v_frame0" and int(s["mask"].max()) == 7


def test_unlabelled(tmp_path: StdPath):
    write_image(torch.zeros(3, 4, 6, dtype=torch.uint8), tmp_path / "unlabelled" / "images" / "v_frame2.jpg")
    s = TrafficCAMUnlabelled("train", root=tmp_path)[0]
    assert "mask" not in s and s["meta"].stem == "v_frame2"


@pytest.mark.slow
@pytest.mark.parametrize("cls", list(EXPECTED))
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in EXPECTED[cls][1].items():
        assert len(cls(split, root=root)) == n
