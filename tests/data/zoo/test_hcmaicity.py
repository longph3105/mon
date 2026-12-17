"""Tests for ``mon.data.zoo.hcmaicity``: a synthetic folder, plus checks on the real data when present."""

from collections import Counter
from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.hcmaicity import HCMAICity2020VehicleCount

NAME = "hcmaicity_2020_vehicle_count"


def test_registered():
    assert DATASETS.get(NAME) is HCMAICity2020VehicleCount
    assert DATASETS.entry(NAME).meta["tasks"] == {Task.DETECT}
    assert DATASETS.entry(NAME).meta["splits"] == {Split.TRAIN}


def test_samples(tmp_path: StdPath):
    write_image(torch.zeros((3, 10, 20), dtype=torch.uint8), tmp_path / "train" / "images" / "cam_01_1.jpg")
    for d in ("labels", "xml"):
        (tmp_path / "train" / d).mkdir()
    (tmp_path / "train" / "labels" / "cam_01_1.txt").write_text("3 0.5 0.5 0.5 0.4\n")
    (tmp_path / "train" / "xml" / "cam_01_1.xml").write_text("<annotation/>")  # not read
    ds = HCMAICity2020VehicleCount("train", root=tmp_path)
    assert len(ds) == 1
    assert ds[0]["boxes"].tolist() == [[5.0, 3.0, 15.0, 7.0]] and ds[0]["labels"].tolist() == [3]


@pytest.mark.slow
def test_real_counts():
    try:
        root = datasets_dir() / NAME
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / "train").is_dir():
        pytest.skip(f"{root} not on this machine")
    ds = HCMAICity2020VehicleCount("train", root=root)
    assert len(ds) == 8104 and ds[0]["image"].shape[-2:] == (450, 450)
    assert list(ds.classes.names) == (root / "classes.txt").read_text().split()
    counts = Counter(line.split()[0] for p in (root / "train" / "labels").glob("*.txt")
                     for line in p.read_text().splitlines())
    assert counts == {"0": 43636, "1": 16428, "2": 2898, "3": 6543, "4": 262}
    for split, n in (("test", 25), ("test_sample", 2)):
        videos = {p.stem for p in (root / split / "videos").glob("*.mp4")}
        assert len(videos) == n and videos == {p.stem for p in (root / split / "zones").glob("*.json")}
