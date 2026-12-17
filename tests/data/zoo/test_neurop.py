"""Tests for ``mon.data.zoo.neurop``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image

PPR = ("ppr10k_a", "ppr10k_b", "ppr10k_c")
COUNTS = {"fivek_dark": (4500, 500), "fivek_lite": (4500, 500), **dict.fromkeys(PPR, (8875, 2286))}


@pytest.mark.parametrize("name", COUNTS)
def test_registered(name: str):
    assert DATASETS.entry(name).meta["tasks"] == {Task.LLE}
    assert DATASETS.entry(name).meta["splits"] == {Split.TRAIN, Split.TEST}


def test_expert_targets(tmp_path: StdPath):
    write_image(torch.full((3, 4, 6), 1000, dtype=torch.uint16), tmp_path / "test/images/1356_0.tif")
    write_image(torch.full((1, 4, 6), 255, dtype=torch.uint8), tmp_path / "test/masks/1356_0.png")
    for value, expert in enumerate("abc", start=1):
        path = tmp_path / f"test/targets_{expert}/1356_0.tif"
        write_image(torch.full((3, 4, 6), value, dtype=torch.uint8), path)
    for value, name in enumerate(PPR, start=1):
        s = DATASETS.get(name)("test", root=tmp_path)[0]
        assert set(s) == {"image", "target", "human_mask", "meta"} and s["meta"].stem == "1356_0"
        assert s["image"].dtype == torch.uint16 and int(s["target"][0, 0, 0]) == value


@pytest.mark.slow
@pytest.mark.parametrize("name", COUNTS)
def test_real_data(name: str):
    try:
        root = datasets_dir() / DATASETS.get(name).folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    stems = []
    for split, n in zip(("train", "test"), COUNTS[name], strict=True):
        ds = DATASETS.build(name, split)
        assert len(ds) == n
        stems.append({stem.split("_")[0] for stem, _ in ds.items()})  # photo number, or PPR10K's group
        for i in range(0, n, n // 20):
            s = ds[i]
            assert s["image"].shape == s["target"].shape
            assert s["image"].dtype == (torch.uint8 if name == "fivek_lite" else torch.uint16)
            assert s["target"].dtype == torch.uint8
    assert not stems[0] & stems[1]
