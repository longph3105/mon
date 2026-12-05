"""Tests for ``mon.data.zoo.reside``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.reside import (
    ResideHSTS, ResideHSTSReal, ResideITS, ResideRTTS, ResideSOTSIndoor, ResideSOTSOutdoor,
)

EXPECTED = {
    ResideITS:         ("reside_its", {Split.TRAIN: 100_000}),
    ResideSOTSIndoor:  ("reside_sots_indoor", {Split.TEST: 500}),
    ResideSOTSOutdoor: ("reside_sots_outdoor", {Split.TEST: 500}),
    ResideHSTS:        ("reside_hsts", {Split.TEST: 10}),
    ResideHSTSReal:    ("reside_hsts_real", {Split.TEST: 10}),
    ResideRTTS:        ("reside_rtts", {Split.TEST: 4_322}),
}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name, splits = EXPECTED[cls]
    assert DATASETS.get(name) is cls
    assert Task.DEHAZE in DATASETS.entry(name).meta["tasks"]
    assert DATASETS.entry(name).meta["splits"] == set(splits)


def test_many_hazy_to_one_clear(tmp_path: StdPath):
    for k, v in ((1, 200), (2, 150)):
        write_image(torch.full((3, 5, 7), v, dtype=torch.uint8),
                    tmp_path / "train" / "images" / "0001" / f"0001_{k:02d}_0.9.png")
    write_image(torch.full((3, 5, 7), 40, dtype=torch.uint8), tmp_path / "train" / "targets" / "0001.png")
    ds = ResideITS("train", root=tmp_path)
    assert len(ds) == 2
    for s in (ds[0], ds[1]):
        assert int(s["target"][0, 0, 0]) == 40
    assert {int(ds[i]["image"][0, 0, 0]) for i in range(2)} == {200, 150}


def test_rtts_boxes(tmp_path: StdPath):
    write_image(torch.zeros((3, 10, 20), dtype=torch.uint8), tmp_path / "test" / "images" / "a.png")
    (tmp_path / "test" / "labels").mkdir(parents=True)
    (tmp_path / "test" / "labels" / "a.txt").write_text("4 0.5 0.5 0.5 0.4\n")
    s = ResideRTTS("test", root=tmp_path)[0]
    assert s["labels"].tolist() == [4]
    assert s["boxes"].tolist() == [[5.0, 3.0, 15.0, 7.0]]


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
