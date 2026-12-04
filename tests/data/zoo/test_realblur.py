"""Tests for ``mon.data.zoo.realblur``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.realblur import RealBlurJ, RealBlurR


@pytest.mark.parametrize(("name", "cls"), [("realblur_j", RealBlurJ), ("realblur_r", RealBlurR)])
def test_registered(name, cls):
    assert DATASETS.get(name) is cls and cls.folder == name
    assert DATASETS.entry(name).meta["tasks"] == {Task.DEBLUR}
    assert DATASETS.entry(name).meta["splits"] == {Split.TRAIN, Split.TEST}


def test_pairs_by_name(tmp_path: StdPath):
    write_image(torch.full((3, 5, 7), 30, dtype=torch.uint8), tmp_path / "test" / "images" / "scene230_7.png")
    write_image(torch.full((3, 5, 7), 220, dtype=torch.uint8), tmp_path / "test" / "targets" / "scene230_7.png")
    s = RealBlurJ("test", root=tmp_path)[0]
    assert s["meta"].stem == "scene230_7"
    assert int(s["image"][0, 0, 0]) == 30 and int(s["target"][0, 0, 0]) == 220


@pytest.mark.slow
@pytest.mark.parametrize("cls", [RealBlurJ, RealBlurR])
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in {Split.TRAIN: 3758, Split.TEST: 980}.items():
        ds = cls(split, root=root)
        assert len(ds) == n
    s = ds[0]
    assert s["image"].shape == s["target"].shape
