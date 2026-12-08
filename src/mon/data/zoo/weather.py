"""Real paired deweathering sets from UCLA's Visual Machines Group: GT-RAIN and WeatherStream.

Both pair many degraded frames with one clean frame per scene (time-multiplexed: the clean frame was taken from the
same fixed camera shortly before or after the weather), stored grouped (workspace ``data/rules/datasets.md``):
``<split>/images/<scene>/<frame>.png`` with ``<split>/targets/<scene>.png``.

- ``gt_rain``: GT-RAIN, real rain (streaks and accumulation). Train 89 scenes / 26,124 rainy frames, val 305 /
  1,793 (val scene ``Gurutto_1-2`` has a clean frame per rainy frame, so each pair is its own scene
  ``Gurutto_1-2_<k>``), test 7 / 2,100 (``Oinari_0-0``, ``M1135_0-0``, ``Table_Rock_0-0`` are the dense
  accumulation split, the rest dense streaks). ``streaks_garg06/`` holds the RainMix streak masks (not read here).
- ``weather_stream_rain`` / ``weather_stream_snow``: WeatherStream train scenes by weather (rain 411 scenes /
  132,000 frames, snow 100 / 32,100), each with the shared test set (38 scenes / 11,460 frames, rain, fog and snow
  mixed; upstream doesn't tag them). Frames are crops of varying size, often 256 px on one side. Upstream trains on
  both weathers together: concatenate the two ``train`` splits.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("gt_rain").meta["tasks"] == {Task.DERAIN}
    True
    >>> WeatherStreamSnow.splits() == {Split.TRAIN, Split.TEST}
    True
    >>> WeatherStreamSnow.pair_key("target", "2888_0_0_2022_10_27/degraded_0")
    '2888_0_0_2022_10_27'

References:
    - Ba et al., "Not Just Streaks: Towards Ground Truth for Single Image Deraining", ECCV 2022.
      https://github.com/UCLA-VMG/GT-RAIN
    - Zhang et al., "WeatherStream: Light Transport Automation of Single Image Deweathering", CVPR 2023.
      https://github.com/UCLA-VMG/WeatherStream
    - Built by ``make_gt_rain.sh`` and ``make_weather_stream.sh`` inside the dataset folders.
"""

__all__ = [
    "GTRain",
    "WeatherStreamRain",
    "WeatherStreamSnow",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


class _Grouped(FolderDataset):
    """Degraded frames in ``images/<scene>/``, each paired with ``targets/<scene>``."""

    @classmethod
    def pair_key(cls, modality: str, key: str) -> str:
        """Degraded ``"<scene>/<name>"`` → target ``"<scene>"``."""
        return key.split("/", 1)[0] if modality == "target" else key


def _weather_stream_layout(weather: str) -> dict[Split, dict[str, Modality]]:
    return {
        Split.TRAIN: {"image": Modality(f"{weather}/train/images"), "target": Modality(f"{weather}/train/targets")},
        Split.TEST:  {"image": Modality("test/images"), "target": Modality("test/targets")},
    }


@register_dataset("gt_rain", tasks={Task.DERAIN})
class GTRain(_Grouped):
    """GT-RAIN: real rainy / clean pairs, 26,124 / 1,793 / 2,100 rainy frames (train / val / test)."""

    folder = "gt_rain"
    layout = paired_layout("train", "val", "test")


@register_dataset("weather_stream_rain", tasks={Task.DERAIN})
class WeatherStreamRain(_Grouped):
    """WeatherStream rain train (132,000 frames, 411 scenes) with the mixed-weather test set (11,460)."""

    folder = "weather_stream"
    layout = _weather_stream_layout("rain")


@register_dataset("weather_stream_snow", tasks={Task.DESNOW})
class WeatherStreamSnow(_Grouped):
    """WeatherStream snow train (32,100 frames, 100 scenes) with the mixed-weather test set (11,460)."""

    folder = "weather_stream"
    layout = _weather_stream_layout("snow")
