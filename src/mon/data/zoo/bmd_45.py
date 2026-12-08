"""BMD-45: CCTV vehicle detection in Bengaluru traffic, by Sharma et al. (IISc, CVPR 2026 Findings).

Built by ``make_bmd_45.sh`` in ``bmd_45/``, in the detection layout (``mon.data.dataset.detection_layout``; workspace
``data/rules/datasets.md``): ``<split>/images/<id>.png`` (1920×1080), ``<split>/labels/<id>.txt`` (YOLO) and
``<split>/annotations.json`` (COCO, upstream with ``file_name`` reduced to ``<id>.png``). 35,752 train / 10,178 val
images, 372,890 / 106,292 boxes, 13 vehicle classes (ids 0–12 as upstream).

Warning:
    Daytime only (06:00–18:00, February 2025). Labels come from a pre-annotating detector corrected by volunteers
    and merged by majority vote. The card lists a 14th class, ``Other``, that no box uses. 56 upstream images
    (40 train, 16 val) are left out: they are 1620 or 1470 px wide but labelled as 1920 wide, and their boxes fit
    neither size (``bmd_45/left_out.txt``).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("bmd_45").meta["tasks"] == {Task.DETECT}
    True
    >>> BMD45.splits() == {Split.TRAIN, Split.VAL} and len(BMD45.classes)
    13

References:
    - Sharma et al., "BMD-45: A Large-Scale CCTV Vehicle Detection Dataset for Urban Traffic in Developing Cities",
      CVPR 2026 Findings (arXiv 2604.24419).
    - https://huggingface.co/datasets/iisc-aim/BMD-45 (CC BY 4.0).
"""

__all__ = [
    "BMD45",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, detection_layout, register_dataset
from mon.data.structures import ClassList

CLASSES = ["Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler", "Two-wheeler", "LCV", "Mini-bus",
           "Tempo-traveller", "Bicycle", "Van"]


@register_dataset("bmd_45", tasks={Task.DETECT})
class BMD45(FolderDataset):
    """BMD-45: 35,752 train / 10,178 val CCTV images (372,890 / 106,292 boxes), 13 vehicle classes."""

    folder  = "bmd_45"
    layout  = detection_layout("train", "val")
    classes = ClassList.from_names(CLASSES)
