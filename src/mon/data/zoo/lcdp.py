"""LCDP: images with both over- and underexposed regions and their references, from LCDPNet.

Raw images rendered through a camera ISP pipeline so one sRGB image holds both over- and underexposed
regions, each with a reference image; names are MIT-Adobe FiveK's (``a0003-NKIM_MG_8178``). 8-bit sRGB PNG,
long side 1440–1920 px, each input the size of its reference. Stored in the normalized paired layout
(``<split>/images/`` = input, ``<split>/targets/`` = reference) with the upstream names; upstream ``input``/``gt``
→ ``train``, ``valid-*`` → ``val``, ``test-*`` → ``test``.

Warning:
    Same FiveK photos as ``msec`` and ``mit_5k``, split differently: 189 ``lcdp`` train scenes are in ``msec``
    test and 150 ``lcdp`` test scenes in ``msec`` train (176 and 157 with ``mit_5k``). Never evaluate a model
    trained on one of them on another's test split. ``fivek_dark`` and ``fivek_lite`` train
    hold 196 and 192 ``lcdp`` test scenes. Three upstream train names carry `` (1)`` or
    `` (original)`` (one file per scene, kept).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> "lcdp" in DATASETS.names(tasks=Task.LLE)
    True
    >>> LCDP.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True
    >>> ds = DATASETS.build("lcdp", "test")  # needs DATA_DIR  # doctest: +SKIP
    >>> len(ds)                              # doctest: +SKIP
    218

References:
    - Wang, Xu, Lau, "Local Color Distributions Prior for Image Enhancement", ECCV 2022.
      https://github.com/onpix/LCDPNet (code MIT; data license not stated). Built by ``make_lcdp.sh`` inside
      the dataset folder.
"""

__all__ = [
    "LCDP",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, paired_layout, register_dataset


@register_dataset("lcdp", tasks={Task.LLE})
class LCDP(FolderDataset):
    """LCDP: 1,415 train, 100 val and 218 test pairs (1,733 in all)."""

    folder = "lcdp"
    layout = paired_layout("train", "val", "test")
