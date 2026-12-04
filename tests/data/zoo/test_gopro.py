"""Tests for ``mon.data.zoo.gopro``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.gopro import GoPro, GoProGamma


def test_registered():
    assert DATASETS.get("gopro") is GoPro and DATASETS.get("gopro_gamma") is GoProGamma
    for name in ("gopro", "gopro_gamma"):
        assert DATASETS.entry(name).meta["tasks"] == {Task.DEBLUR}
        assert DATASETS.entry(name).meta["splits"] == {Split.TRAIN, Split.TEST}
    assert GoPro.folder == GoProGamma.folder == "gopro"


def test_pairs_and_gamma_inputs(tmp_path: StdPath):
    for sub, value in (("images", 10), ("images_gamma", 60), ("targets", 200)):
        path = tmp_path / "test" / sub / "GOPR0384_11_00_000001.png"
        write_image(torch.full((3, 4, 6), value, dtype=torch.uint8), path)
    s = GoPro("test", root=tmp_path)[0]
    g = GoProGamma("test", root=tmp_path)[0]
    assert int(s["image"][0, 0, 0]) == 10 and int(g["image"][0, 0, 0]) == 60
    assert int(s["target"][0, 0, 0]) == int(g["target"][0, 0, 0]) == 200
    assert s["meta"].stem == "GOPR0384_11_00_000001"


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / "gopro"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for cls in (GoPro, GoProGamma):
        for split, n in {Split.TRAIN: 2103, Split.TEST: 1111}.items():
            ds = cls(split, root=root)
            assert len(ds) == n
        s = ds[0]
        assert s["image"].shape == s["target"].shape == (3, 720, 1280)
