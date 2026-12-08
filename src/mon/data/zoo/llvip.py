"""LLVIP: low-light pedestrian detection on aligned visible-infrared pairs.

Stored in the detection layout (``mon.data.dataset.detection_layout``; workspace ``data/rules/datasets.md``) plus
``<split>/infrared/``: ``<split>/images/`` holds the visible images and ``<split>/infrared/`` the registered
infrared images under the same names (both JPEG, 1280×1024), sharing the YOLO labels in ``<split>/labels/``
(one class, ``person``). Samples are ``{"image", "infrared", "boxes", "labels", "meta"}``; the infrared image is
read as RGB (stored as three nearly equal channels). Splits are upstream's, by scene with none shared; there is
no ``val``. The visible images also serve as a low-light test set (no reference).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("llvip").meta["tasks"] == {Task.DETECT, Task.LLE}
    True
    >>> LLVIP.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Jia et al., "LLVIP: A Visible-infrared Paired Dataset for Low-light Vision", ICCV 2021 (as upstream cites it).
      https://github.com/bupt-ai-cz/LLVIP
    - Built by ``make_llvip.sh`` inside the dataset folder (from the authors' LLVIP.zip).
"""

__all__ = [
    "LLVIP",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, register_dataset
from mon.data.structures import ClassList


def _layout(*splits: str) -> dict[Split, dict[str, Modality]]:
    layout = detection_layout(*splits)
    return {
        s: {"image": m["image"], "infrared": Modality(f"{s.value}/infrared"), "objects": m["objects"]}
        for s, m in layout.items()
    }


@register_dataset("llvip", tasks={Task.DETECT, Task.LLE})
class LLVIP(FolderDataset):
    """LLVIP: 12,025 train / 3,463 test visible-infrared pairs (34,130 / 8,302 boxes), 1 class (person)."""

    folder  = "llvip"
    layout  = _layout("train", "test")
    classes = ClassList.from_names(["person"])
