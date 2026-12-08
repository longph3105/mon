"""MS COCO 2017: object detection, 80 classes.

Stored in the normalized detection layout (``mon.data.dataset.detection_layout``; workspace
``data/rules/datasets.md``): ``<split>/images/`` (JPEG, long side ≤ 640 px) with YOLO labels in ``<split>/labels/``
(``class cx cy w h``, normalized). Label ids are 0–79 in the order of the COCO category id; ``classes`` keeps
the COCO id (1–90, with gaps) as ``source_id``. ``train`` and ``val`` are upstream ``train2017`` and
``val2017``; test2017 has no public labels and isn't built.

Warning:
    Crowd regions (``iscrowd``) are left out of the YOLO labels, as in Ultralytics' ``convert_coco``. For
    COCO-style (pycocotools) scores use ``<split>/annotations.json``, the upstream file with them included
    (not read by this class). ``train`` holds 12 groups of byte-identical images, each with its own
    annotations; none is shared with ``val``.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("coco").meta["tasks"] == {Task.DETECT}
    True
    >>> COCO.splits() == {Split.TRAIN, Split.VAL}
    True
    >>> len(COCO.classes), COCO.classes.by_id(79).name, COCO.classes.by_id(79).source_id
    (80, 'toothbrush', 90)

References:
    - Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. https://cocodataset.org
    - Built by ``make_coco.sh`` inside the dataset folder (from the official 2017 zips).
"""

__all__ = [
    "COCO",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, detection_layout, register_dataset
from mon.data.structures import ClassList

# COCO category id → name, as in ``instances_{train,val}2017.json``.
_CATEGORIES = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train", 8: "truck",
    9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep", 21: "cow", 22: "elephant", 23: "bear", 24: "zebra",
    25: "giraffe", 27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee",
    35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange", 56: "broccoli",
    57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse",
    75: "remote", 76: "keyboard", 77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear", 89: "hair drier",
    90: "toothbrush",
}


@register_dataset("coco", tasks={Task.DETECT})
class COCO(FolderDataset):
    """MS COCO 2017: 118,287 train / 5,000 val images (849,947 / 36,335 boxes, crowd regions left out), 80 classes."""

    folder  = "coco"
    layout  = detection_layout("train", "val")
    classes = ClassList.from_coco(_CATEGORIES)
