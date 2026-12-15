"""Tests for ``tools/in_place_augment.py`` (a tiny synthetic FishEye8K in ``tmp_path``)."""

import importlib.util
import sys
from pathlib import Path as StdPath
from types import ModuleType

import pytest
import torch

from mon.data.io import write_image
from mon.data.zoo.fisheye8k import FishEye8K

TOOL = StdPath(__file__).parents[2] / "tools" / "in_place_augment.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("in_place_augment", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["in_place_augment"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def src(tmp_path):
    root = tmp_path / "src"
    for i in range(4):  # one car per frame, in four separate places
        write_image(torch.full((3, 40, 80), 50 * i, dtype=torch.uint8), root / f"train/images/camera3_A_{i}.jpg")
        label = root / f"train/labels/camera3_A_{i}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(f"2 {0.125 + 0.25 * i} 0.5 0.1 0.2\n")
    return root


def test_writes_a_loadable_augmented_copy(tool, src, tmp_path, capsys):
    out  = tmp_path / "out"
    args = ["fisheye8k", "--root", str(src), "--out", str(out), "--n", "2"]
    assert tool.main(args) == 0
    assert "4 images, 4 -> 12 boxes" in capsys.readouterr().out
    ds = FishEye8K("train", root=out)
    assert len(ds) == 4 and all(len(s["labels"]) == 3 for s in (ds[i] for i in range(4)))
    with pytest.raises(SystemExit, match="not empty"):
        tool.main(args)


def test_fraction_limits_images_and_sources(tool, src, tmp_path):
    base = ["fisheye8k", "--root", str(src), "--fraction", "0.5", "--per-class", "Car=9", "--blur-roi"]
    tool.main([*base, "--out", str(tmp_path / "a")])
    tool.main([*base, "--out", str(tmp_path / "b"), "--bank-all"])
    a, b = FishEye8K("train", root=tmp_path / "a"), FishEye8K("train", root=tmp_path / "b")
    assert [s for s, _ in a.items()] == [s for s, _ in b.items()] and len(a) == 2
    assert len(a[0]["labels"]) == 2 and len(b[0]["labels"]) == 4


def test_bad_arguments(tool):
    with pytest.raises(SystemExit, match="per-class"):
        tool.parse_counts(["Boat=3"], {"Car": 2})
    with pytest.raises(SystemExit, match="fraction"):
        tool.subset(["camera3_A_0"], lambda s: s, 0.0, 0)
