"""NeurOp's retouching sets: MIT-Adobe FiveK-Dark, MIT-Adobe FiveK-Lite, and PPR10K at 360p.

As released with "Neural Color Operators for Sequential Image Retouching", in the normalized paired layout with the
upstream file names (``trainA``/``testA`` → ``images/``, ``trainB``/``testB`` → ``targets/``):

- ``fivek_dark`` (from CSRNet): 16-bit TIFF inputs, 8-bit JPEG targets, long side about 500 px.
- ``fivek_lite`` (from Distort-and-Recover): 8-bit JPEG inputs and targets, long side about 500 px.
- ``ppr10k_a``, ``ppr10k_b``, ``ppr10k_c``: portrait photos, 16-bit TIFF inputs with one of three experts' 8-bit
  TIFF retouches as the target and the person as ``human_mask``. Names are ``<group>_<k>``: the photos of a group
  belong together (PPR10K's group-level consistency).

Inputs can be ``uint16`` while targets are ``uint8``: scale each by its own range (``v2.ToDtype(scale=True)``).

Warning:
    ``fivek_dark`` and ``fivek_lite`` hold the same 5,000 photos under the same numbers, split differently: 451
    test photos of each are in the other's train split. Photo ``nnnn`` is FiveK's ``annnn``, so they share photos
    with ``mit_5k``, ``msec``, and ``lcdp`` across splits (e.g. 893 ``mit_5k`` test photos in ``fivek_dark`` train).
    Never evaluate a model trained on one of them on another's test split. The ``ppr10k_*`` sets share their
    inputs: never count them as separate data, and never re-split them by image (split by group).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"fivek_dark", "fivek_lite", "ppr10k_a"} <= set(DATASETS.names(tasks=Task.LLE))
    True
    >>> PPR10KA.splits() == {Split.TRAIN, Split.TEST}
    True
    >>> ds = DATASETS.build("ppr10k_a", "test")  # needs DATA_DIR  # doctest: +SKIP
    >>> len(ds)                                  # doctest: +SKIP
    2286

References:
    - Wang et al., "Neural Color Operators for Sequential Image Retouching", ECCV 2022.
      https://github.com/amberwangyili/neurop
    - Bychkovsky et al., "Learning Photographic Global Tonal Adjustment with a Database of Input / Output Image
      Pairs", CVPR 2011. https://data.csail.mit.edu/graphics/fivek/
    - Liang et al., "PPR10K: A Large-Scale Portrait Photo Retouching Dataset with Human-Region Mask and
      Group-Level Consistency", CVPR 2021. https://github.com/csjliang/PPR10K
"""

__all__ = [
    "PPR10KA",
    "PPR10KB",
    "PPR10KC",
    "FiveKDark",
    "FiveKLite",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, paired_layout, register_dataset


@register_dataset("fivek_dark", tasks={Task.LLE})
class FiveKDark(FolderDataset):
    """MIT-Adobe FiveK-Dark: 4,500 train / 500 test pairs, 16-bit inputs."""

    folder = "fivek_dark"
    layout = paired_layout("train", "test")


@register_dataset("fivek_lite", tasks={Task.LLE})
class FiveKLite(FolderDataset):
    """MIT-Adobe FiveK-Lite: 4,500 train / 500 test pairs, 8-bit inputs."""

    folder = "fivek_lite"
    layout = paired_layout("train", "test")


def _ppr10k_layout(expert: str) -> dict[Split, dict[str, Modality]]:
    return {
        s: {
            "image": Modality(f"{s.value}/images"),
            "target": Modality(f"{s.value}/targets_{expert}"),
            "human_mask": Modality(f"{s.value}/masks"),
        }
        for s in (Split.TRAIN, Split.TEST)
    }


@register_dataset("ppr10k_a", tasks={Task.LLE})
class PPR10KA(FolderDataset):
    """PPR10K at 360p with expert A's retouches: 8,875 train / 2,286 test photos, 16-bit inputs."""

    folder = "ppr10k"
    layout = _ppr10k_layout("a")


@register_dataset("ppr10k_b", tasks={Task.LLE})
class PPR10KB(FolderDataset):
    """PPR10K at 360p with expert B's retouches (``ppr10k_a``'s inputs)."""

    folder = "ppr10k"
    layout = _ppr10k_layout("b")


@register_dataset("ppr10k_c", tasks={Task.LLE})
class PPR10KC(FolderDataset):
    """PPR10K at 360p with expert C's retouches (``ppr10k_a``'s inputs)."""

    folder = "ppr10k"
    layout = _ppr10k_layout("c")
