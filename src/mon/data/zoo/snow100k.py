"""Snow100K: synthetic snow removal by Liu et al. (DesnowNet, IEEE TIP 2018), plus its real snowy photos.

Built by ``make_snow100k.sh`` in ``snow100k/`` (workspace ``data/rules/datasets.md``). Each paired folder holds
``images/<name>.jpg`` (snowy), ``targets/<name>.jpg`` (snow-free) and ``masks/<name>.jpg`` (the snow layer's
opacity, grayscale), matched by name:

- ``snow100k``: ``train/``, 50,000 triples.
- ``snow100k_s`` / ``snow100k_m`` / ``snow100k_l``: ``test_s/``, ``test_m/``, ``test_l/``, 16,611 / 16,588 /
  16,801 triples with small, small + medium, and small + medium + large snowflakes (test only).
- ``snow100k_real``: ``real/images/``, 1,329 real snowy photos, no reference (test only).

The mask is read as an image under the sample key ``snow_mask``, not as a class-id ``Mask``.

Warning:
    No image is in both train and test. ``real/crossing_03017.jpg`` shares its name, not its image, with a train
    image. Papers usually report Snow100K-L, or all three test sets.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("snow100k").meta["tasks"] == {Task.DESNOW}
    True
    >>> Snow100K.splits() == {Split.TRAIN} and Snow100KL.splits() == {Split.TEST}
    True

References:
    - Liu et al., "DesnowNet: Context-Aware Deep Network for Snow Removal", IEEE TIP 27(6), 2018.
    - https://sites.google.com/view/yunfuliu/desnownet
"""

__all__ = [
    "Snow100K",
    "Snow100KL",
    "Snow100KM",
    "Snow100KReal",
    "Snow100KS",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, register_dataset


def _triples(split: Split, folder: str) -> dict[Split, dict[str, Modality]]:
    """``<folder>/images`` → ``image``, ``<folder>/targets`` → ``target``, ``<folder>/masks`` → ``snow_mask``."""
    return {
        split: {
            "image"    : Modality(f"{folder}/images"),
            "target"   : Modality(f"{folder}/targets"),
            "snow_mask": Modality(f"{folder}/masks"),
        }
    }


@register_dataset("snow100k", tasks={Task.DESNOW})
class Snow100K(FolderDataset):
    """Snow100K training set: 50,000 snowy / snow-free / snow-mask triples (train only)."""

    folder = "snow100k"
    layout = _triples(Split.TRAIN, "train")


@register_dataset("snow100k_s", tasks={Task.DESNOW})
class Snow100KS(FolderDataset):
    """Snow100K-S: 16,611 test triples with small snowflakes (test only)."""

    folder = "snow100k"
    layout = _triples(Split.TEST, "test_s")


@register_dataset("snow100k_m", tasks={Task.DESNOW})
class Snow100KM(FolderDataset):
    """Snow100K-M: 16,588 test triples with small and medium snowflakes (test only)."""

    folder = "snow100k"
    layout = _triples(Split.TEST, "test_m")


@register_dataset("snow100k_l", tasks={Task.DESNOW})
class Snow100KL(FolderDataset):
    """Snow100K-L: 16,801 test triples with small, medium and large snowflakes (test only)."""

    folder = "snow100k"
    layout = _triples(Split.TEST, "test_l")


@register_dataset("snow100k_real", tasks={Task.DESNOW})
class Snow100KReal(FolderDataset):
    """Snow100K realistic set: 1,329 real snowy photos, no reference (test only)."""

    folder = "snow100k"
    layout = {Split.TEST: {"image": Modality("real/images")}}
