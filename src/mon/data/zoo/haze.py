"""Real-haze dehazing benchmarks by Ancuti et al. (NTIRE 2018–2020): O-HAZE, I-HAZE, Dense-Haze, NH-HAZE.

Each is its own dataset in the paired layout (``mon.data.dataset.paired_layout``; workspace ``data/rules/datasets.md``):
``<split>/images/<NN>.<ext>`` the hazy and ``<split>/targets/<NN>.<ext>`` the haze-free image of scene ``NN``,
split as in the NTIRE challenges (by scene number):

- ``o_haze``: 45 outdoor scenes, train 01–35 / val 36–40 / test 41–45; JPEG, up to 5456×3632.
- ``i_haze``: 30 of 35 indoor scenes, train 01–25 / test 31–35 (val 26–30 not released); JPEG, about 4657×2833.
- ``dense_haze``: 55 scenes, train 01–45 / val 46–50 / test 51–55; PNG, 1600×1200.
- ``nh_haze``: 55 scenes with non-homogeneous haze, same split; PNG, 1600×1200.

Warning:
    Many papers train on train + val and report on the five test scenes; the sets are tiny, so scores vary a lot.
    O-HAZE and I-HAZE images are very large: crop or resize for training.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {DATASETS.entry(n).meta["tasks"] == {Task.DEHAZE} for n in ("o_haze", "i_haze", "dense_haze", "nh_haze")}
    {True}
    >>> IHaze.splits() == {Split.TRAIN, Split.TEST} and NHHaze.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True

References:
    - Ancuti et al., "O-HAZE: a dehazing benchmark with real hazy and haze-free outdoor images", CVPRW 2018.
    - Ancuti et al., "I-HAZE: a dehazing benchmark with real hazy and haze-free indoor images", ACIVS 2018.
    - Ancuti et al., "Dense-Haze: A benchmark for image dehazing with dense-haze and haze-free images", ICIP 2019.
    - Ancuti et al., "NH-HAZE: An Image Dehazing Benchmark with Non-Homogeneous Hazy and Haze-Free Images",
      CVPRW 2020.
    - https://data.vision.ee.ethz.ch/cvl/ntire18/o-haze/ (and ``i-haze``, ``ntire19/dense-haze``, ``ntire20/nh-haze``).
    - Built by ``make_haze.sh`` inside each dataset folder.
"""

__all__ = [
    "DenseHaze",
    "IHaze",
    "NHHaze",
    "OHaze",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, paired_layout, register_dataset


@register_dataset("o_haze", tasks={Task.DEHAZE})
class OHaze(FolderDataset):
    """O-HAZE: 35 / 5 / 5 outdoor hazy / haze-free pairs (train / val / test)."""

    folder = "o_haze"
    layout = paired_layout("train", "val", "test")


@register_dataset("i_haze", tasks={Task.DEHAZE})
class IHaze(FolderDataset):
    """I-HAZE: 25 / 5 indoor hazy / haze-free pairs (train / test; val not released)."""

    folder = "i_haze"
    layout = paired_layout("train", "test")


@register_dataset("dense_haze", tasks={Task.DEHAZE})
class DenseHaze(FolderDataset):
    """Dense-Haze: 45 / 5 / 5 dense-haze / haze-free pairs (train / val / test)."""

    folder = "dense_haze"
    layout = paired_layout("train", "val", "test")


@register_dataset("nh_haze", tasks={Task.DEHAZE})
class NHHaze(FolderDataset):
    """NH-HAZE: 45 / 5 / 5 non-homogeneous-haze / haze-free pairs (train / val / test)."""

    folder = "nh_haze"
    layout = paired_layout("train", "val", "test")
