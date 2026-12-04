"""Tests for ``mon.data.zoo.indraeye``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.indraeye import CLASSES, IndraEyeEO, IndraEyeIR

EXPECTED = {
    IndraEyeEO: {Split.TRAIN: (2026, 74440), Split.VAL: (60, 2447)},
    IndraEyeIR: {Split.TRAIN: (2963, 50968), Split.VAL: (58, 1188)},
}


@pytest.mark.parametrize(("name", "cls"), [("indraeye_eo", IndraEyeEO), ("indraeye_ir", IndraEyeIR)])
def test_registered(name, cls):
    assert DATASETS.get(name) is cls and cls.folder == "indraeye"
    assert DATASETS.entry(name).meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry(name).meta["splits"] == {Split.TRAIN, Split.VAL}
    assert cls.classes.names == CLASSES and len(CLASSES) == 12


def test_sensor_folders(tmp_path: StdPath):
    for sensor, value in (("eo", 10), ("ir", 200)):
        write_image(torch.full((3, 40, 60), value, dtype=torch.uint8), tmp_path / sensor / "val" / "images" / "a.jpg")
        (tmp_path / sensor / "val" / "labels").mkdir(parents=True)
        (tmp_path / sensor / "val" / "labels" / "a.txt").write_text("6 0.5 0.5 0.5 0.5\n")
    eo, ir = IndraEyeEO("val", root=tmp_path)[0], IndraEyeIR("val", root=tmp_path)[0]
    assert int(eo["image"].float().mean()) < 50 < int(ir["image"].float().mean())
    assert eo["boxes"][0].tolist() == [15.0, 10.0, 45.0, 30.0] and eo["labels"].tolist() == [6]


@pytest.mark.slow
@pytest.mark.parametrize("cls", [IndraEyeEO, IndraEyeIR])
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    assert (root / "classes.txt").read_text().splitlines() == CLASSES
    for split, (n_img, n_box) in EXPECTED[cls].items():
        ds = cls(split, root=root)
        assert len(ds) == n_img
        assert sum(len(s["labels"]) for s in ds) == n_box
