"""LOL-Blur: joint low-light enhancement and deblurring, synthetic dark, blurry frames from video (LEDNet).

Stored in the paired layout (``mon.data.dataset.paired_layout``; workspace ``data/rules/datasets.md``): each split holds
``images/`` (upstream ``low_blur_noise``: dark, blurry and noisy), ``targets/`` (``high_sharp_scaled``: bright and
sharp), and three more upstream versions under their own names, ``low_blur/`` (dark and blurry, no noise),
``low_sharp/`` (dark only) and ``high_sharp_original/`` (the sharp frame before brightness scaling). Frames are
``<video>_<frame>.png`` at 1120×640; splits are upstream's, by video: 170 train / 30 test videos of 60 frames,
10,200 / 1,800 pairs.

``lol_blur`` pairs ``images`` with ``targets``, as LEDNet trains and tests. ``lol_blur_noiseless`` pairs
``low_blur`` with the same targets, as HVI-CIDNet scores LOL-Blur (``HVICIDNet_Weights.LOL_BLUR``).

Warning:
    The 60 frames of a video are consecutive and near-duplicates, so split any val set by video. Upstream's metadata
    also lists 20 ``test_challenge`` videos that are not released.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("lol_blur").meta["tasks"] == {Task.LLE, Task.DEBLUR}
    True
    >>> LOLBlur.splits() == LOLBlurNoiseless.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Zhou et al., "LEDNet: Joint Low-light Enhancement and Deblurring in the Dark", ECCV 2022.
      https://github.com/sczhou/LEDNet
    - Built by ``make_lol_blur.sh`` inside the dataset folder (from test.zip and train_separate_zip/*.zip).
"""

__all__ = [
    "LOLBlur",
    "LOLBlurNoiseless",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


@register_dataset("lol_blur", tasks={Task.LLE, Task.DEBLUR})
class LOLBlur(FolderDataset):
    """LOL-Blur: 10,200 train / 1,800 test pairs (1120×640), dark, blurry and noisy frames to bright, sharp ones."""

    folder = "lol_blur"
    layout = paired_layout("train", "test")


@register_dataset("lol_blur_noiseless", tasks={Task.LLE, Task.DEBLUR})
class LOLBlurNoiseless(LOLBlur):
    """LOL-Blur with the noise-free dark, blurry frames (upstream ``low_blur``) as inputs; same targets."""

    layout = {
        Split(s): {"image": Modality(f"{s}/low_blur"), "target": Modality(f"{s}/targets")}
        for s in ("train", "test")
    }
