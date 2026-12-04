"""Tests for ``mon.data.zoo.haze``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.haze import DenseHaze, IHaze, NHHaze, OHaze

EXPECTED = {
    OHaze:     {Split.TRAIN: 35, Split.VAL: 5, Split.TEST: 5},
    IHaze:     {Split.TRAIN: 25, Split.TEST: 5},
    DenseHaze: {Split.TRAIN: 45, Split.VAL: 5, Split.TEST: 5},
    NHHaze:    {Split.TRAIN: 45, Split.VAL: 5, Split.TEST: 5},
}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name = cls.folder
    assert DATASETS.get(name) is cls
    assert DATASETS.entry(name).meta["tasks"] == {Task.DEHAZE}
    assert DATASETS.entry(name).meta["splits"] == set(EXPECTED[cls])


def test_pairs_by_name(tmp_path: StdPath):
    write_image(torch.full((3, 5, 7), 200, dtype=torch.uint8), tmp_path / "test" / "images" / "51.png")
    write_image(torch.full((3, 5, 7), 40, dtype=torch.uint8), tmp_path / "test" / "targets" / "51.png")
    s = NHHaze("test", root=tmp_path)[0]
    assert s["meta"].stem == "51" and int(s["image"][0, 0, 0]) == 200 and int(s["target"][0, 0, 0]) == 40


@pytest.mark.slow
@pytest.mark.parametrize("cls", list(EXPECTED))
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in EXPECTED[cls].items():
        assert len(cls(split, root=root)) == n
