"""Tests for ``mon.data.zoo.lvis``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.lvis import LVIS

EXPECTED = {Split.TRAIN: (100170, 1270141), Split.VAL: (19809, 244707)}


def test_registered():
    assert DATASETS.get("lvis") is LVIS and LVIS.folder == "lvis"
    assert DATASETS.entry("lvis").meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry("lvis").meta["splits"] == {Split.TRAIN, Split.VAL}


def _make(tmp_path: StdPath) -> StdPath:
    """``coco/{train,val}/images`` with one image each, and ``lvis/val`` listing both."""
    for split, stem in (("train", "000000000009"), ("val", "000000000139")):
        write_image(torch.zeros(3, 40, 60, dtype=torch.uint8), tmp_path / "coco" / split / "images" / f"{stem}.jpg")
    root = tmp_path / "lvis"
    (root / "val" / "labels").mkdir(parents=True)
    (root / "classes.txt").write_text("aerosol_can\nair_conditioner\nzucchini\n")
    (root / "val" / "images.txt").write_text("coco/train/images/000000000009.jpg\ncoco/val/images/000000000139.jpg\n")
    (root / "val" / "labels" / "000000000009.txt").write_text("2 0.5 0.5 0.5 0.5\n")
    (root / "val" / "labels" / "000000000139.txt").write_text("")
    return root


def test_reads_images_from_coco(tmp_path: StdPath):
    ds = LVIS("val", root=_make(tmp_path))
    assert [stem for stem, _ in ds.items()] == ["000000000009", "000000000139"]
    assert ds.items()[0][1]["image"] == tmp_path / "coco" / "train" / "images" / "000000000009.jpg"
    assert ds.classes is not None and ds.classes.names == ["aerosol_can", "air_conditioner", "zucchini"]
    s = ds[0]
    assert s["image"].shape == (3, 40, 60) and s["labels"].tolist() == [2]
    assert s["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0]
    assert ds[1]["boxes"].shape == (0, 4)


def test_missing_coco_image(tmp_path: StdPath):
    root = _make(tmp_path)
    (tmp_path / "coco" / "val" / "images" / "000000000139.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="extracted next to `lvis`"):
        LVIS("val", root=root)
    assert len(LVIS("val", root=root, on_missing="skip")) == 1


@pytest.mark.slow
def test_real_counts_and_boxes():
    try:
        root = datasets_dir() / "lvis"
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir() or not (root.parent / "coco").is_dir():
        pytest.skip("lvis or coco not on this machine")
    for split, (n_images, n_boxes) in EXPECTED.items():
        ds = LVIS(split, root=root)
        assert len(ds) == n_images
        total = sum(sum(1 for line in p["objects"].read_text().splitlines() if line.strip()) for _, p in ds.items())
        assert total == n_boxes
        assert ds.classes is not None and len(ds.classes) == 1203
        s = ds[0]
        assert s["image"].dtype == torch.uint8 and s["image"].shape[0] == 3 and int(s["labels"].max()) < 1203
