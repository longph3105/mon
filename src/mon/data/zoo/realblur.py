"""RealBlur: real-world motion deblurring, blurry/sharp pairs from a dual-camera rig, two versions.

Each version is its own dataset in the paired layout (``mon.data.dataset.paired_layout``; workspace
``data/rules/datasets.md``): ``<split>/images/`` the blurry and ``<split>/targets/`` the sharp images, named
``scene<NNN>_<k>.png``, split by the official lists (3,758 train / 980 test pairs, by scene, none shared).
``realblur_j`` is RealBlur-J (the camera's JPEG pipeline); ``realblur_r`` is RealBlur-R (from raw, BM3D-denoised).
Papers report the two separately.

Warning:
    Image sizes vary (about 670×763, 317 distinct sizes), so batching needs cropping or resizing. A model trained
    on one version shouldn't be scored on the other's test split: both are the same scenes.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("realblur_j").meta["tasks"] == DATASETS.entry("realblur_r").meta["tasks"] == {Task.DEBLUR}
    True
    >>> RealBlurJ.splits() == RealBlurR.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Rim et al., "Real-World Blur Dataset for Learning and Benchmarking Deblurring Algorithms", ECCV 2020.
      https://github.com/rimchang/RealBlur
    - Built by ``make_realblur.sh`` inside each dataset folder (from RealBlur.tar.gz).
"""

__all__ = [
    "RealBlurJ",
    "RealBlurR",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, paired_layout, register_dataset


@register_dataset("realblur_j", tasks={Task.DEBLUR})
class RealBlurJ(FolderDataset):
    """RealBlur-J: 3,758 train / 980 test blurry/sharp pairs, the camera's JPEG pipeline."""

    folder = "realblur_j"
    layout = paired_layout("train", "test")


@register_dataset("realblur_r", tasks={Task.DEBLUR})
class RealBlurR(FolderDataset):
    """RealBlur-R: 3,758 train / 980 test blurry/sharp pairs, from raw images (BM3D-denoised)."""

    folder = "realblur_r"
    layout = paired_layout("train", "test")
