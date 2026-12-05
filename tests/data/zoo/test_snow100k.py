"""Tests for ``mon.data.zoo.snow100k``: a synthetic folder, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.snow100k import Snow100K, Snow100KL, Snow100KM, Snow100KReal, Snow100KS

EXPECTED = {
    Snow100K:     {Split.TRAIN: 50000},
    Snow100KS:    {Split.TEST: 16611},
    Snow100KM:    {Split.TEST: 16588},
    Snow100KL:    {Split.TEST: 16801},
    Snow100KReal: {Split.TEST: 1329},
}
NAMES = {Snow100K: "snow100k", Snow100KS: "snow100k_s", Snow100KM: "snow100k_m", Snow100KL: "snow100k_l",
         Snow100KReal: "snow100k_real"}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name = NAMES[cls]
    assert DATASETS.get(name) is cls
    assert DATASETS.entry(name).meta["tasks"] == {Task.DESNOW}
    assert DATASETS.entry(name).meta["splits"] == set(EXPECTED[cls])


def test_triples_by_name(tmp_path: StdPath):
    for sub, v in (("images", 200), ("targets", 40), ("masks", 90)):
        write_image(torch.full((3, 5, 7), v, dtype=torch.uint8), tmp_path / "test_l" / sub / "city_00001.png")
    s = Snow100KL("test", root=tmp_path)[0]
    assert s["meta"].stem == "city_00001"
    assert (int(s["image"][0, 0, 0]), int(s["target"][0, 0, 0]), int(s["snow_mask"][0, 0, 0])) == (200, 40, 90)


def test_real_has_no_target(tmp_path: StdPath):
    write_image(torch.full((3, 5, 7), 120, dtype=torch.uint8), tmp_path / "real" / "images" / "crossing_02012.png")
    s = Snow100KReal("test", root=tmp_path)[0]
    assert "target" not in s and int(s["image"][0, 0, 0]) == 120


@pytest.mark.slow
@pytest.mark.parametrize("cls", list(EXPECTED))
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not (root / ("real" if cls is Snow100KReal else "train")).is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in EXPECTED[cls].items():
        assert len(cls(split, root=root)) == n
