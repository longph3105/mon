"""Tests for ``mon.data.zoo.visdrone``: a synthetic folder, plus checks on the real data when present."""

import json
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.visdrone import (
    VisDrone2019DET,
    VisDrone2019DETChallenge,
    VisDrone2019MOT,
    VisDrone2019MOTChallenge,
    VisDrone2019VID,
)


def _real_root(name: str = "visdrone2019_det") -> StdPath:
    try:
        root = datasets_dir() / name
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    return root


def test_registered():
    assert DATASETS.get("visdrone2019_det") is VisDrone2019DET
    assert DATASETS.get("visdrone2019_det_challenge") is VisDrone2019DETChallenge
    assert DATASETS.entry("visdrone2019_det").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("visdrone2019_det").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert DATASETS.entry("visdrone2019_det_challenge").meta["splits"] == {Split.TEST}
    assert len(VisDrone2019DET.classes) == 10


def test_yolo_boxes(tmp_path: StdPath):
    write_image(torch.zeros((3, 100, 200), dtype=torch.uint8), tmp_path / "val" / "images" / "a.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / "a.txt").write_text("9 0.5 0.5 0.1 0.2\n")
    s = VisDrone2019DET("val", root=tmp_path)[0]
    assert s["labels"].tolist() == [9]
    assert [round(v) for v in s["boxes"][0].tolist()] == [90, 40, 110, 60]


def test_challenge_is_images_only(tmp_path: StdPath):
    write_image(torch.zeros((3, 8, 8), dtype=torch.uint8), tmp_path / "test_challenge" / "images" / "a.jpg")
    assert set(VisDrone2019DETChallenge("test", root=tmp_path)[0]) == {"image", "meta"}


@pytest.mark.slow
def test_real_counts():
    root = _real_root()
    assert (root / "classes.txt").read_text().splitlines() == list(VisDrone2019DET.classes.names)
    for split, images, boxes in (("train", 6471, 343200), ("val", 548, 38759), ("test", 1610, 75102)):
        assert len(VisDrone2019DET(split, root=root)) == images
        coco = json.loads((root / split / "annotations.json").read_text())
        assert len(coco["images"]) == images
        assert sum(not a["iscrowd"] for a in coco["annotations"]) == boxes
    assert len(VisDrone2019DETChallenge("test", root=root)) == 1580


@pytest.mark.slow
def test_real_yolo_matches_coco():
    root = _real_root()
    coco = json.loads((root / "val" / "annotations.json").read_text())
    ids = {im["file_name"][:-4]: im["id"] for im in coco["images"]}
    s = VisDrone2019DET("val", root=root)[0]
    rows = [a for a in coco["annotations"] if a["image_id"] == ids[s["meta"].stem] and not a["iscrowd"]]
    assert s["labels"].tolist() == [a["category_id"] - 1 for a in rows]
    expected = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in rows)], dtype=torch.float32)
    assert torch.allclose(s["boxes"].as_subclass(torch.Tensor), expected, atol=0.01)


@pytest.mark.slow
def test_real_splits_disjoint():
    root = _real_root()
    stems = [{p.stem for p in (root / d / "images").iterdir()} for d in ("train", "val", "test", "test_challenge")]
    assert len(set.union(*stems)) == sum(map(len, stems))


# --- VisDrone2019-MOT ---

def test_mot_registered():
    assert DATASETS.get("visdrone2019_mot") is VisDrone2019MOT
    assert DATASETS.get("visdrone2019_mot_challenge") is VisDrone2019MOTChallenge
    assert DATASETS.entry("visdrone2019_mot").meta["tasks"] == {Task.TRACK, Task.DETECT}
    assert DATASETS.entry("visdrone2019_mot").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}
    assert VisDrone2019MOT.classes.names == VisDrone2019DET.classes.names


def test_mot_loads_synthetic_folder(tmp_path: StdPath):
    frame = torch.zeros((3, 40, 60), dtype=torch.uint8)
    write_image(frame, tmp_path / "val" / "images" / "uav1_v_0000001.jpg")
    (tmp_path / "val" / "labels").mkdir(parents=True)
    (tmp_path / "val" / "labels" / "uav1_v_0000001.txt").write_text("3 0.5 0.5 0.2 0.5\n")
    write_image(frame, tmp_path / "test_challenge" / "seq" / "uav2_v" / "img1" / "0000001.jpg")
    (tmp_path / "test_challenge" / "seq" / "uav2_v" / "seqinfo.ini").write_text("[Sequence]\n")  # ignored
    s = VisDrone2019MOT("val", root=tmp_path)[0]
    assert s["labels"].tolist() == [3] and s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0]]
    t = VisDrone2019MOTChallenge("test", root=tmp_path)
    assert len(t) == 1 and set(t[0]) == {"image", "meta"} and t[0]["meta"].stem == "uav2_v/img1/0000001"


@pytest.mark.slow
def test_mot_real_counts():
    root = _real_root("visdrone2019_mot")
    assert (root / "classes.txt").read_text().splitlines() == list(VisDrone2019MOT.classes.names)
    for split, seqs, frames, boxes in (("train", 56, 24201, 1105516), ("val", 7, 2846, 114132),
                                       ("test", 17, 6635, 307799)):
        assert len(list((root / split / "seq").iterdir())) == seqs
        ds = VisDrone2019MOT(split, root=root)
        assert len(ds) == frames
        assert sum(p["objects"].read_text().count("\n") for _, p in ds.items()) == boxes
    assert len(VisDrone2019MOTChallenge("test", root=root)) == 6333


@pytest.mark.slow
def test_mot_real_sequences_disjoint():
    root = _real_root("visdrone2019_mot")
    seqs = [{p.name for p in (root / d / "seq").iterdir()} for d in ("train", "val", "test", "test_challenge")]
    assert len(set.union(*seqs)) == sum(map(len, seqs)) == 96


# --- VisDrone2019-VID ---

def test_vid_registered():
    assert DATASETS.get("visdrone2019_vid") is VisDrone2019VID
    assert DATASETS.entry("visdrone2019_vid").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("visdrone2019_vid").meta["splits"] == {Split.TRAIN, Split.VAL, Split.TEST}


def test_vid_reads_images_from_mot(tmp_path: StdPath):
    image = tmp_path / "visdrone2019_mot" / "val" / "images" / "uav1_v_0000001.jpg"
    write_image(torch.zeros((3, 40, 60), dtype=torch.uint8), image)
    root = tmp_path / "visdrone2019_vid"
    (root / "val" / "labels").mkdir(parents=True)
    (root / "val" / "images.txt").write_text("visdrone2019_mot/val/images/uav1_v_0000001.jpg\n")
    (root / "val" / "labels" / "uav1_v_0000001.txt").write_text("3 0.5 0.5 0.2 0.5\n")
    s = VisDrone2019VID("val", root=root)[0]
    assert s["labels"].tolist() == [3] and s["boxes"].tolist() == [[24.0, 10.0, 36.0, 30.0]]
    image.unlink()
    with pytest.raises(FileNotFoundError, match="come from `visdrone2019_mot`, extracted next to `visdrone2019_vid`"):
        VisDrone2019VID("val", root=root)


@pytest.mark.slow
def test_vid_real_matches_mot():
    root = _real_root("visdrone2019_vid")
    mot = _real_root("visdrone2019_mot")
    for split, frames in (("train", 24201), ("val", 2846), ("test", 6635)):
        a, b = VisDrone2019VID(split, root=root).items(), VisDrone2019MOT(split, root=mot).items()
        assert len(a) == frames and [k for k, _ in a] == [k for k, _ in b]
        assert all(p["objects"].read_bytes() == q["objects"].read_bytes() for (_, p), (_, q) in zip(a, b, strict=True))
