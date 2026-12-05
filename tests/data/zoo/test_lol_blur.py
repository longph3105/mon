"""Tests for ``mon.data.zoo.lol_blur``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.lol_blur import LOLBlur, LOLBlurNoiseless


def test_registered():
    assert DATASETS.get("lol_blur") is LOLBlur and DATASETS.get("lol_blur_noiseless") is LOLBlurNoiseless
    for name in ("lol_blur", "lol_blur_noiseless"):
        assert DATASETS.entry(name).meta["tasks"] == {Task.LLE, Task.DEBLUR}
        assert DATASETS.entry(name).meta["splits"] == {Split.TRAIN, Split.TEST}
    assert LOLBlur.folder == LOLBlurNoiseless.folder == "lol_blur"


def test_pairs_and_noiseless_inputs(tmp_path: StdPath):
    for sub, value in (("images", 10), ("low_blur", 60), ("targets", 200)):
        write_image(torch.full((3, 4, 6), value, dtype=torch.uint8), tmp_path / "test" / sub / "0246_0010.png")
    s = LOLBlur("test", root=tmp_path)[0]
    n = LOLBlurNoiseless("test", root=tmp_path)[0]
    assert int(s["image"][0, 0, 0]) == 10 and int(n["image"][0, 0, 0]) == 60
    assert int(s["target"][0, 0, 0]) == int(n["target"][0, 0, 0]) == 200
    assert s["meta"].stem == "0246_0010"


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "lol_blur"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for cls in (LOLBlur, LOLBlurNoiseless):
        for split, n in {Split.TRAIN: 10200, Split.TEST: 1800}.items():
            assert len(cls(split, root=root)) == n
        s = cls(Split.TEST, root=root)[0]
        assert s["image"].shape == s["target"].shape == (3, 640, 1120)
