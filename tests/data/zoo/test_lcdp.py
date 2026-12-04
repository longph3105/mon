"""Tests for ``mon.data.zoo.lcdp``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.lcdp import LCDP


def test_registered():
    assert DATASETS.get("lcdp") is LCDP
    assert DATASETS.entry("lcdp").meta["tasks"] == {Task.LLE}
    assert DATASETS.entry("lcdp").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert LCDP.folder == "lcdp"


def test_pairs_by_name(tmp_path: StdPath):
    for name, value in (("a0003-NKIM_MG_8178", 10), ("a2223-jmac_DSC1311 (1)", 20)):  # upstream has such names
        write_image(torch.full((3, 4, 6), value, dtype=torch.uint8), tmp_path / "val" / "images" / f"{name}.png")
        write_image(torch.full((3, 4, 6), 200, dtype=torch.uint8), tmp_path / "val" / "targets" / f"{name}.png")
    ds = LCDP("val", root=tmp_path)
    assert [stem for stem, _ in ds.items()] == ["a0003-NKIM_MG_8178", "a2223-jmac_DSC1311 (1)"]
    s = ds[1]
    assert set(s) == {"image", "target", "meta"} and int(s["image"][0, 0, 0]) == 20 and int(s["target"][0, 0, 0]) == 200


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "lcdp"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in {Split.TRAIN: 1415, Split.VAL: 100, Split.TEST: 218}.items():
        ds = LCDP(split, root=root)
        assert len(ds) == n
        s = ds[0]
        assert s["image"].shape == s["target"].shape
