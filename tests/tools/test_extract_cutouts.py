"""Tests for ``tools/extract_cutouts.py`` (synthetic COCO JSON and instance-ID maps in ``tmp_path``)."""

import importlib.util
import json
import sys
from pathlib import Path as StdPath
from types import ModuleType

import numpy as np
import pytest
import torch

from mon.data.augment.sources import CutoutPool
from mon.data.io import read_image, write_image

TOOL = StdPath(__file__).parents[2] / "tools" / "extract_cutouts.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("extract_cutouts", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["extract_cutouts"] = module
    spec.loader.exec_module(module)
    return module


def _encode_rle(mask: np.ndarray) -> list[int]:
    flat = mask.T.reshape(-1)
    runs, value, n = [], False, 0
    for v in flat:
        if bool(v) == value:
            n += 1
        else:
            runs.append(n)
            value, n = bool(v), 1
    runs.append(n)
    return runs


def _compress(runs: list[int]) -> str:
    """pycocotools' ``rleToString`` (for a round-trip test)."""
    out = []
    for i, x in enumerate(runs):
        if i > 2:
            x -= runs[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def test_rle_round_trip(tool):
    rng  = np.random.default_rng(0)
    mask = rng.random((7, 9)) > 0.5
    runs = _encode_rle(mask)
    assert np.array_equal(tool.decode_rle(runs, 7, 9), mask)
    assert tool.rle_from_string(_compress(runs)) == runs


def test_coco_mask_polygon(tool):
    mask = tool.coco_mask([[2, 2, 8, 2, 8, 6, 2, 6]], 10, 12)
    assert mask[4, 5] and not mask[0, 0] and mask.shape == (10, 12)


def test_extract_coco(tool, tmp_path):
    image = torch.randint(0, 255, (3, 60, 80), dtype=torch.uint8)
    write_image(image, tmp_path / "img" / "a.png")
    big = np.zeros((60, 80), dtype=bool)
    big[10:50, 20:40] = True
    data = {
        "images": [{"id": 1, "file_name": "a.png", "height": 60, "width": 80}],
        "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "segmentation": {"counts": _encode_rle(big), "size": [60, 80]}},
            {"id": 12, "image_id": 1, "category_id": 3, "iscrowd": 0,
             "segmentation": [[50, 10, 70, 10, 70, 40, 50, 40]]},
            {"id": 13, "image_id": 1, "category_id": 1, "iscrowd": 1, "segmentation": [[1, 1, 30, 1, 30, 30]]},
            {"id": 14, "image_id": 1, "category_id": 1, "iscrowd": 0, "segmentation": [[0, 0, 10, 0, 10, 40, 0, 40]]},
        ],
    }
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps(data))
    out = tmp_path / "out"
    assert tool.main(["coco", "--images", str(tmp_path / "img"), "--annotations", str(ann), "--out", str(out),
                      "--min-area", "100", "--min-height", "10"]) == 0
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png")) == ["car/a_12.png", "person/a_11.png"]
    rgba = read_image(out / "person" / "a_11.png", mode="unchanged")
    assert rgba.shape == (4, 40, 20) and torch.equal(rgba[:3], image[:, 10:50, 20:40]) and int(rgba[3].min()) == 255
    pool = CutoutPool.from_folder(out, classes=["person", "car"])
    assert sorted(pool.labels) == [0, 1]
    with pytest.raises(SystemExit, match="bus"):
        tool.extract_coco(tmp_path / "img", ann, out, ["bus"], tool.Filters())


def test_extract_instance_ids(tool, tmp_path):
    image = torch.randint(0, 255, (3, 40, 60), dtype=torch.uint8)
    write_image(image, tmp_path / "img" / "city" / "x_leftImg8bit.png")
    ids = torch.zeros(1, 40, 60, dtype=torch.uint16)
    ids[0, 5:35, 10:20] = 24001   # person, instance 1
    ids[0, 5:35, 30:50] = 26000   # car, instance 0
    ids[0, 0:5, 0:5]    = 24      # person crowd region (id < 1000): skipped
    write_image(ids, tmp_path / "gt" / "city" / "x_gtFine_instanceIds.png")
    out = tmp_path / "out"
    tool.main(["instance-ids", "--images", str(tmp_path / "img"), "--instances", str(tmp_path / "gt"),
               "--out", str(out), "--classes", "person", "car=26", "--min-area", "50", "--min-height", "10"])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.png")) == ["car/x_0.png", "person/x_1.png"]
    assert tool.parse_classes(["rider", "truck=27"]) == {"rider": 25, "truck": 27}
    with pytest.raises(SystemExit):
        tool.parse_classes(["unicorn"])


def test_filters(tool):
    image = torch.zeros(3, 20, 20, dtype=torch.uint8)
    mask  = np.zeros((20, 20), dtype=bool)
    mask[0:10, 5:10] = True  # touches the top border
    assert tool.cutout(image, mask, tool.Filters(min_area=1, min_height=1)) is None
    kept = tool.cutout(image, mask, tool.Filters(min_area=1, min_height=1, keep_truncated=True, pad=2))
    assert kept is not None and kept.shape == (4, 12, 9)
    assert tool.cutout(image, mask, tool.Filters(min_area=100, min_height=1, keep_truncated=True)) is None
