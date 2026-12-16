"""Tests for ``mon.data.zoo.uavdt``: synthetic folders, plus checks on the real data when present."""

import json
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.uavdt import UAVDT, UAVDTSOT


def _real_root(name: str) -> StdPath:
    try:
        root = datasets_dir() / name
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "test").is_dir():
        pytest.skip(f"{root} not on this machine")
    return root


def test_registered():
    assert DATASETS.get("uavdt") is UAVDT and DATASETS.get("uavdt_sot") is UAVDTSOT
    assert DATASETS.entry("uavdt").meta["tasks"] == {Task.TRACK, Task.DETECT}
    assert DATASETS.entry("uavdt").meta["splits"] == {Split.TRAIN, Split.TEST}
    assert DATASETS.entry("uavdt_sot").meta["tasks"] == {Task.TRACK}  # not DETECT: one vehicle per frame is labelled
    assert DATASETS.entry("uavdt_sot").meta["splits"] == {Split.TEST}


def test_uavdt_boxes(tmp_path: StdPath):
    write_image(torch.zeros((3, 40, 60), dtype=torch.uint8), tmp_path / "test" / "images" / "M0203_img000001.jpg")
    (tmp_path / "test" / "labels").mkdir()
    (tmp_path / "test" / "labels" / "M0203_img000001.txt").write_text("2 0.5 0.5 0.2 0.5\n")
    s = UAVDT("test", root=tmp_path)[0]
    assert s["labels"].tolist() == [2] and s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0]]


def test_uavdt_sot_boxes(tmp_path: StdPath):
    seq = tmp_path / "test" / "seq" / "S0101"
    for k in (1, 2):
        write_image(torch.zeros((3, 40, 60), dtype=torch.uint8), seq / "img" / f"img{k:06d}.jpg")
    (seq / "groundtruth.txt").write_text("1,2,10,20\n3,4,10,20\n")
    ds = UAVDTSOT("test", root=tmp_path)
    assert ds.sequences() == {"S0101": [0, 1]}
    assert ds[1]["boxes"].tolist() == [[3.0, 4.0, 13.0, 24.0]] and ds[1]["labels"].tolist() == [0]


@pytest.mark.slow
def test_uavdt_real_counts():
    root = _real_root("uavdt")
    assert (root / "classes.txt").read_text().splitlines() == list(UAVDT.classes.names)
    for split, seqs, frames, boxes in (("train", 30, 24143, 422911), ("test", 20, 16592, 375884)):
        assert len(list((root / split / "seq").iterdir())) == seqs
        ds = UAVDT(split, root=root)
        assert len(ds) == frames
        assert sum(p["objects"].read_text().count("\n") for _, p in ds.items()) == boxes
        coco = json.loads((root / split / "annotations.json").read_text())
        assert sum(not a["iscrowd"] for a in coco["annotations"]) == boxes


@pytest.mark.slow
def test_uavdt_sot_real_counts():
    ds = UAVDTSOT("test", root=_real_root("uavdt_sot"))
    assert len(ds) == 37084 and len(ds.sequences()) == 50
    assert all(len(ds.target_boxes(seq)) == len(indices) for seq, indices in ds.sequences().items())
