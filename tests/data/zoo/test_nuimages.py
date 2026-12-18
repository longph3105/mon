"""Tests for ``mon.data.zoo.nuimages``: a synthetic folder, plus checks on the real data when present."""

import json
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.nuimages import CLASSES, NuImages

EXPECTED = {Split.TRAIN: (67279, 557709), Split.VAL: (16445, 136073)}
STEM = "n008-2018-05-30-15-20-59-0400__CAM_FRONT__1527708795797295"


def test_registered():
    assert DATASETS.get("nuimages") is NuImages and NuImages.folder == "nuimages"
    assert DATASETS.entry("nuimages").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("nuimages").meta["splits"] == {Split.TRAIN, Split.VAL}
    assert NuImages.classes.names == CLASSES and len(CLASSES) == 23


def _make(tmp_path: StdPath) -> StdPath:
    """``nuimages/samples/CAM_FRONT/<STEM>.jpg`` with one box in ``det/val``."""
    root = tmp_path / "nuimages"
    write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), root / "samples" / "CAM_FRONT" / f"{STEM}.jpg")
    (root / "det" / "val" / "labels").mkdir(parents=True)
    (root / "det" / "val" / "images.txt").write_text(f"nuimages/samples/CAM_FRONT/{STEM}.jpg\n")
    (root / "det" / "val" / "labels" / f"{STEM}.txt").write_text("16 0.5 0.5 0.5 0.5\n")
    return root


def test_reads_keyframes_from_samples(tmp_path: StdPath):
    ds = NuImages("val", root=_make(tmp_path))
    assert [stem for stem, _ in ds.items()] == [STEM]
    assert ds.items()[0][1]["image"] == tmp_path / "nuimages" / "samples" / "CAM_FRONT" / f"{STEM}.jpg"
    s = ds[0]
    assert s["image"].shape == (3, 40, 60) and s["labels"].tolist() == [16]
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0]


def test_missing_image(tmp_path: StdPath):
    root = _make(tmp_path)
    (root / "samples" / "CAM_FRONT" / f"{STEM}.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 image or label"):
        NuImages("val", root=root)
    assert len(NuImages("val", root=root, on_missing="skip")) == 0


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "nuimages"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "det" / "val" / "images.txt").is_file():
        pytest.skip(f"{root} not built on this machine")
    assert (root / "det" / "classes.txt").read_text().splitlines() == CLASSES
    stems = {}
    for split, (n_images, n_boxes) in EXPECTED.items():
        ds = NuImages(split, root=root)
        assert len(ds) == n_images
        stems[split] = {stem for stem, _ in ds.items()}
        total = sum(sum(1 for line in p["objects"].read_text().splitlines() if line.strip()) for _, p in ds.items())
        assert total == n_boxes
        coco = json.loads((root / "det" / split.value / "annotations.json").read_text())
        assert len(coco["images"]) == n_images and len(coco["annotations"]) == n_boxes
        s = ds[0]
        assert s["image"].dtype == torch.uint8 and s["image"].shape == (3, 900, 1600)
        assert int(s["labels"].max()) < 23
    assert not stems[Split.TRAIN] & stems[Split.VAL]
