"""Tests for ``mon.data.zoo.weather``: synthetic folders, plus checks on the real data when present."""

from pathlib import Path as StdPath

import pytest
import torch

from mon.core.enums import Split, Task
from mon.core.path import datasets_dir
from mon.data.dataset import DATASETS
from mon.data.io import write_image
from mon.data.zoo.weather import GTRain, WeatherStreamRain, WeatherStreamSnow

EXPECTED = {
    GTRain:            ("gt_rain", Task.DERAIN, {Split.TRAIN: 26_124, Split.VAL: 1_793, Split.TEST: 2_100}),
    WeatherStreamRain: ("weather_stream_rain", Task.DERAIN, {Split.TRAIN: 132_000, Split.TEST: 11_460}),
    WeatherStreamSnow: ("weather_stream_snow", Task.DESNOW, {Split.TRAIN: 32_100, Split.TEST: 11_460}),
}


@pytest.mark.parametrize("cls", list(EXPECTED))
def test_registered(cls):
    name, task, splits = EXPECTED[cls]
    assert DATASETS.get(name) is cls
    assert DATASETS.entry(name).meta["tasks"] == {task}
    assert DATASETS.entry(name).meta["splits"] == set(splits)


def test_many_frames_to_one_clean(tmp_path: StdPath):
    for k, v in ((0, 200), (1, 150)):
        write_image(torch.full((3, 5, 7), v, dtype=torch.uint8), tmp_path / "test" / "images" / "s1" / f"r{k}.png")
    write_image(torch.full((3, 5, 7), 40, dtype=torch.uint8), tmp_path / "test" / "targets" / "s1.png")
    ds = GTRain("test", root=tmp_path)
    assert len(ds) == 2
    assert {int(ds[i]["image"][0, 0, 0]) for i in range(2)} == {200, 150}
    assert all(int(ds[i]["target"][0, 0, 0]) == 40 for i in range(2))


def test_weather_stream_parts(tmp_path: StdPath):
    for w, v in (("rain", 10), ("snow", 20)):
        d = tmp_path / w / "train"
        write_image(torch.full((3, 4, 4), v, dtype=torch.uint8), d / "images" / "a" / "degraded_0.png")
        write_image(torch.full((3, 4, 4), v + 1, dtype=torch.uint8), d / "targets" / "a.png")
    write_image(torch.zeros(3, 4, 4, dtype=torch.uint8), tmp_path / "test" / "images" / "t" / "degraded_0.png")
    write_image(torch.zeros(3, 4, 4, dtype=torch.uint8), tmp_path / "test" / "targets" / "t.png")
    assert int(WeatherStreamSnow("train", root=tmp_path)[0]["target"][0, 0, 0]) == 21
    assert int(WeatherStreamRain("train", root=tmp_path)[0]["image"][0, 0, 0]) == 10
    assert len(WeatherStreamRain("test", root=tmp_path)) == len(WeatherStreamSnow("test", root=tmp_path)) == 1


@pytest.mark.slow
@pytest.mark.parametrize("cls", list(EXPECTED))
def test_real_counts(cls):
    try:
        root = datasets_dir() / cls.folder
    except RuntimeError:
        pytest.skip("DATA_DIR / DATASETS_DIR not set")
    if not root.is_dir():
        pytest.skip(f"{root} not on this machine")
    for split, n in EXPECTED[cls][2].items():
        assert len(cls(split, root=root)) == n
