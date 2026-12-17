"""Tests for ``mon.data.zoo.cityscapes``: the label definitions, synthetic folders, and the real data when present."""

from pathlib import Path as StdPath

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.cityscapes import CITYSCAPES_CLASSES, IGNORE_INDEX, cityscapes_train_ids

STEM = "ulm_000000_000019"
COUNTS = {
    "cityscapes"            : {"train": 2975, "val": 500, "test": 1525},
    "cityscapes_extra"      : {"train": 19997},
    "foggy_cityscapes"      : {"train": 8925, "val": 1500, "test": 4575},
    "foggy_cityscapes_extra": {"train": 19997},
    "foggy_cityscapes_dbf"  : {"train": 8925, "val": 1500},
    "raincityscapes"        : {"train": 9432, "val": 1188},
}


def test_cityscapes_classes_and_train_ids():
    assert len(CITYSCAPES_CLASSES) == 19
    assert [c.source_id for c in CITYSCAPES_CLASSES][:3] == [7, 8, 11]
    assert CITYSCAPES_CLASSES.by_id(18).name == "bicycle" and CITYSCAPES_CLASSES["sky"].color == (70, 130, 180)
    ids = torch.arange(256, dtype=torch.uint8)
    out = cityscapes_train_ids(ids)
    assert out.dtype == torch.uint8
    assert out[[7, 8, 26, 33]].tolist() == [0, 1, 13, 18]
    keep = {c.source_id for c in CITYSCAPES_CLASSES}
    assert all(int(out[i]) == IGNORE_INDEX for i in range(256) if i not in keep)


@pytest.mark.parametrize("name", COUNTS)
def test_registered(name: str):
    entry = DATASETS.entry(name)
    assert Task.SEGMENT in entry.meta["tasks"] and entry.meta["splits"] == {Split(s) for s in COUNTS[name]}
    assert DATASETS.get(name).classes is CITYSCAPES_CLASSES


def _write_base(root: StdPath, split: str) -> None:
    write_image(torch.full((3, 4, 6), 200, dtype=torch.uint8), root / "cityscapes" / split / "images" / f"{STEM}.png")
    label = torch.zeros(1, 4, 6, dtype=torch.uint8)
    label[:, :2] = 26
    write_image(label, root / "cityscapes" / split / "labels" / f"{STEM}.png")


def test_cityscapes_synthetic_folder(tmp_path: StdPath):
    for split in ("val", "train_extra"):
        _write_base(tmp_path, split)
    for name, split in (("cityscapes", "val"), ("cityscapes_extra", "train")):
        s = DATASETS.build(name, split, root=tmp_path / "cityscapes")[0]
        assert set(s) == {"image", "mask", "meta"} and s["meta"].stem == STEM
        assert s["mask"][0].tolist() == [13] * 6 and s["mask"][3].tolist() == [IGNORE_INDEX] * 6  # car, unlabelled


@pytest.mark.parametrize(("name", "suffixes"), [
    ("foggy_cityscapes", ("_foggy_beta_0.005", "_foggy_beta_0.02")),
    ("foggy_cityscapes_dbf", ("_foggy_beta_0.005", "_foggy_beta_0.02")),
    ("raincityscapes", ("_rain_alpha_0.01_beta_0.005_dropsize_0.01_pattern_1",
                        "_rain_alpha_0.02_beta_0.01_dropsize_0.005_pattern_10")),
])
def test_degraded_reads_targets_and_labels_from_cityscapes(tmp_path: StdPath, name: str, suffixes: tuple[str, ...]):
    _write_base(tmp_path, "val")
    root = tmp_path / name
    for suffix in suffixes:
        write_image(torch.full((3, 4, 6), 90, dtype=torch.uint8), root / "val" / "images" / f"{STEM}{suffix}.png")
    if name == "raincityscapes":
        write_image(torch.zeros(1, 4, 6, dtype=torch.uint8), root / "val" / "depth" / f"{STEM}.png")
    ds = DATASETS.build(name, "val", root=root)
    assert [k for k, _ in ds.items()] == sorted(f"{STEM}{suffix}" for suffix in suffixes)
    for s in ds:
        assert int(s["image"].max()) == 90 and int(s["target"].min()) == 200 and s["mask"][0, 0] == 13
        assert ("depth" in s) == (name == "raincityscapes")


def _detail(image: torch.Tensor) -> torch.Tensor:
    gray = F.avg_pool2d(image.float().mean(0)[None, None], 2)
    return (gray - F.avg_pool2d(gray, 9, stride=1, padding=4)).flatten()


@pytest.mark.slow
@pytest.mark.parametrize("name", COUNTS)
def test_real_counts_and_samples(name: str):
    try:
        root = datasets_dir() / DATASETS.get(name).folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir() or not (root.parent / "cityscapes").is_dir():
        pytest.skip(f"{root} or cityscapes not on this machine")
    for split, n in COUNTS[name].items():
        ds = DATASETS.build(name, split, root=root)
        assert len(ds) == n
        for i in np.linspace(0, n - 1, 5).astype(int).tolist():
            s = ds[i]
            assert s["image"].shape == (3, 1024, 2048)
            if "mask" in s:
                assert s["mask"].shape == (1024, 2048)
                assert set(s["mask"].unique().tolist()) <= {*range(19), IGNORE_INDEX}
            if "target" in s:  # the same scene: fine detail survives fog and rain, overall brightness does not
                assert torch.corrcoef(torch.stack([_detail(s["image"]), _detail(s["target"])]))[0, 1] > 0.4
