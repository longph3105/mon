"""GoPro (GOPRO_Large): dynamic-scene deblurring, blurry/sharp pairs from 240 fps GoPro video.

Stored in the paired layout (``mon.data.dataset.paired_layout``; workspace ``data/rules/datasets.md``):
``<split>/images/`` holds the blurry frames (upstream ``blur``), ``<split>/targets/`` the sharp frames, and
``<split>/images_gamma/`` the gamma-corrected blurry frames (upstream ``blur_gamma``), all ``<seq>_<NNNNNN>.png`` at
1280×720. ``gopro`` pairs ``images`` with ``targets``, as deblurring papers usually do; ``gopro_gamma`` pairs
``images_gamma`` with the same targets. Splits are upstream's, by clip: 2,103 train / 1,111 test frames.

Warning:
    Five raw videos (``GOPR0384``, ``GOPR0385``, ``GOPR0868``, ``GOPR0871``, ``GOPR0881``) have clips in both splits,
    as upstream splits it; consecutive frames of a clip are near-duplicates, so split any val set by clip.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("gopro").meta["tasks"] == {Task.DEBLUR}
    True
    >>> GoPro.splits() == GoProGamma.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Nah et al., "Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring", CVPR 2017.
      https://seungjunnah.github.io/Datasets/gopro.html
    - Built by ``make_gopro.sh`` inside the dataset folder (from GOPRO_Large.zip).
"""

__all__ = [
    "GoPro",
    "GoProGamma",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


@register_dataset("gopro", tasks={Task.DEBLUR})
class GoPro(FolderDataset):
    """GoPro: 2,103 train / 1,111 test blurry/sharp pairs (1280×720), blurry frames without gamma correction."""

    folder = "gopro"
    layout = paired_layout("train", "test")


@register_dataset("gopro_gamma", tasks={Task.DEBLUR})
class GoProGamma(GoPro):
    """GoPro with the gamma-corrected blurry frames (upstream ``blur_gamma``) as inputs; same targets."""

    layout = {
        Split(s): {"image": Modality(f"{s}/images_gamma"), "target": Modality(f"{s}/targets")}
        for s in ("train", "test")
    }
