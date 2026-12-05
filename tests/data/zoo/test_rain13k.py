"""Tests for ``mon.data.zoo.rain13k``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.rain13k import (
    Rain13K,
    Rain13KRain100H,
    Rain13KRain100L,
    Rain13KTest100,
    Rain13KTest1200,
    Rain13KTest2800,
)

EXPECTED = {
    Rain13K:         ("rain13k", "train", {Split.TRAIN: 13711}),
    Rain13KRain100H: ("rain13k_rain100h", "rain100h", {Split.TEST: 100}),
    Rain13KRain100L: ("rain13k_rain100l", "rain100l", {Split.TEST: 100}),
    Rain13KTest100:  ("rain13k_test100", "test100", {Split.TEST: 98}),
    Rain13KTest1200: ("rain13k_test1200", "test1200", {Split.TEST: 1200}),
    Rain13KTest2800: ("rain13k_test2800", "test2800", {Split.TEST: 2800}),
}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name, _, counts = EXPECTED[cls]
    assert DATASETS.get(name) is cls
    assert DATASETS.entry(name).meta["tasks"] == {Task.DERAIN}
    assert DATASETS.entry(name).meta["splits"] == set(counts)


def test_pairs_by_name(tmp_path: StdPath):
    write_image(torch.full((3, 5, 7), 200, dtype=torch.uint8), tmp_path / "rain100h" / "images" / "12.png")
    write_image(torch.full((3, 5, 7), 40, dtype=torch.uint8), tmp_path / "rain100h" / "targets" / "12.png")
    s = Rain13KRain100H("test", root=tmp_path)[0]
    assert s["meta"].stem == "12" and int(s["image"][0, 0, 0]) == 200 and int(s["target"][0, 0, 0]) == 40


@pytest.mark.slow
@pytest.mark.parametrize("cls", list(EXPECTED))
def test_real_counts(cls):
    _, sub, counts = EXPECTED[cls]
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / sub).is_dir():
        pytest.skip(f"{root / sub} not on this machine")
    for split, n in counts.items():
        assert len(cls(split, root=root)) == n
