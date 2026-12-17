"""India Driving Dataset (IDD): semantic segmentation and object detection on Indian roads, by IIIT Hyderabad.

``idd_segmentation`` (IDD Segmentation, also IDD 20k Part I, the "IDD" of most papers) and ``idd_20k_part_ii`` are
stored in the segmentation layout (workspace ``data/rules/datasets.md``): ``<split>/images/<drive>_<frame>.jpg`` and
``<split>/labels/`` with the official code's ``id``s (0–39), drawn from upstream's polygons as the official code does.
``mask`` holds the official **level 3 ids** (0–25, the benchmark's 26 classes, ``IDD_CLASSES``); other ids become
``IGNORE_INDEX`` (255). These are not Cityscapes ids. ``idd_lite`` is the small set for limited hardware (320×227) with
the 7 level 1 classes (``IDD_LITE_CLASSES``). ``test`` has no public labels in any of them.

``idd_detection`` is stored in the detection layout: 15 classes; ``test`` has no public labels. The official
evaluation scores 10 level 3 classes: it merges ``person`` and ``animal``, and leaves out ``caravan``, ``trailer``,
``train``, and ``vehicle fallback``.

Warning:
    ``idd_lite`` is a subset of the two segmentation parts in the same splits: never count it as extra data. In
    ``idd_detection``, 8,118 of 10,225 val and 4,042 of 4,794 test images come from a recording that also has train
    images (other cameras, sometimes the same view), so scores may be optimistic, and its train has frames of
    ``idd_segmentation``'s val and test: never train on one and test on the other. Consecutive frames are similar:
    split by drive.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"idd_segmentation", "idd_20k_part_ii", "idd_lite"} <= set(DATASETS.names(tasks=Task.SEGMENT))
    True
    >>> len(IDD_CLASSES), len(IDD_LITE_CLASSES), len(IDDDetection.classes)
    (26, 7, 15)
    >>> idd_level3_ids(torch.tensor([[0, 1, 2, 33, 35]], dtype=torch.uint8)).tolist()
    [[0, 1, 1, 25, 255]]

References:
    - Varma et al., "IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unconstrained Environments",
      WACV 2019. https://idd.insaan.iiit.ac.in
    - Label definitions: https://github.com/AutoNUE/public-code (``helpers/anue_labels.py``)
    - Built by ``make_<dataset>.sh`` inside each dataset folder.
"""

__all__ = [
    "IDD20kPartII",
    "IDDDetection",
    "IDDLite",
    "IDDSegmentation",
    "IDD_CLASSES",
    "IDD_LITE_CLASSES",
    "idd_level3_ids",
]

import torch
from torchvision import tv_tensors

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, register_dataset
from mon.data.structures import ClassDef, ClassList, Sample
from mon.data.zoo.cityscapes import IGNORE_INDEX

IDD_CLASSES = ClassList(
    ClassDef(name=name, id=i, color=color)
    for i, (name, color) in enumerate([
        ("road",                  (128, 64, 128)),
        ("drivable fallback",     (81, 0, 81)),
        ("sidewalk",              (244, 35, 232)),
        ("non-drivable fallback", (152, 251, 152)),
        ("person",                (220, 20, 60)),
        ("rider",                 (255, 0, 0)),
        ("motorcycle",            (0, 0, 230)),
        ("bicycle",               (119, 11, 32)),
        ("autorickshaw",          (255, 204, 54)),
        ("car",                   (0, 0, 142)),
        ("truck",                 (0, 0, 70)),
        ("bus",                   (0, 60, 100)),
        ("vehicle fallback",      (136, 143, 153)),
        ("curb",                  (220, 190, 40)),
        ("wall",                  (102, 102, 156)),
        ("fence",                 (190, 153, 153)),
        ("guard rail",            (180, 165, 180)),
        ("billboard",             (174, 64, 67)),
        ("traffic sign",          (220, 220, 0)),
        ("traffic light",         (250, 170, 30)),
        ("pole",                  (153, 153, 153)),
        ("obs-str-bar-fallback",  (169, 187, 214)),
        ("building",              (70, 70, 70)),
        ("bridge",                (150, 100, 100)),
        ("vegetation",            (107, 142, 35)),
        ("sky",                   (70, 130, 180)),
    ])
)
"""IDD's 26 evaluated classes (level 3), named as in the official evaluation code, with the official colors."""

IDD_LITE_CLASSES = ClassList.from_names(
    ["drivable", "non-drivable", "living things", "vehicles", "roadside objects", "far objects", "sky"],
)
"""IDD's 7 level 1 classes, the labels of IDD Lite."""

_LEVEL3 = [  # official id 0-34 -> level3Id; 35-39 are void
    0, 1, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 13, 14, 15, 16, 17, 18, 19, 20, 20, 21, 22,
    23, 23, 24, 25, 25,
]
_LUT = torch.full((256,), IGNORE_INDEX, dtype=torch.uint8)
_LUT[:len(_LEVEL3)] = torch.tensor(_LEVEL3, dtype=torch.uint8)


def idd_level3_ids(label_ids: torch.Tensor) -> torch.Tensor:
    """Map an IDD label map (official ``id``, uint8) to level 3 ids; void ids → ``IGNORE_INDEX``."""
    return _LUT[label_ids.long()]


def _segmentation_layout() -> dict[Split, dict[str, Modality]]:
    return {
        Split.TRAIN: {"image": Modality("train/images"), "mask": Modality("train/labels", kind="mask")},
        Split.VAL  : {"image": Modality("val/images"), "mask": Modality("val/labels", kind="mask")},
        Split.TEST : {"image": Modality("test/images")},
    }


class _IDDSegmentation(FolderDataset):
    """Base: ``mask`` is stored as official ids and returned as level 3 ids."""

    layout  = _segmentation_layout()
    classes = IDD_CLASSES

    def postprocess(self, sample: Sample) -> Sample:
        if "mask" in sample:
            sample["mask"] = tv_tensors.Mask(idd_level3_ids(sample["mask"]))
        return sample


@register_dataset("idd_segmentation", tasks={Task.SEGMENT})
class IDDSegmentation(_IDDSegmentation):
    """IDD Segmentation (20k Part I): 6,993 train / 981 val / 2,029 unlabeled test images, 26 classes."""

    folder = "idd_segmentation"


@register_dataset("idd_20k_part_ii", tasks={Task.SEGMENT})
class IDD20kPartII(_IDDSegmentation):
    """IDD 20k Part II: 7,034 train / 1,055 val / 2,009 unlabeled test images (1920×1080), 26 classes."""

    folder = "idd_20k_part_ii"


@register_dataset("idd_lite", tasks={Task.SEGMENT})
class IDDLite(FolderDataset):
    """IDD Lite: 1,403 train / 204 val / 404 unlabeled test images (320×227), 7 classes."""

    folder  = "idd_lite"
    layout  = _segmentation_layout()
    classes = IDD_LITE_CLASSES


@register_dataset("idd_detection", tasks={Task.DETECT})
class IDDDetection(FolderDataset):
    """IDD Detection: 31,569 train / 10,225 val images (381,515 / 126,059 boxes), 4,794 unlabeled test, 15 classes."""

    folder  = "idd_detection"
    layout  = {
        **detection_layout("train", "val"),
        Split.TEST: {"image": Modality("test/images")},
    }
    classes = ClassList.from_names([
        "person", "animal", "rider", "motorcycle", "bicycle", "autorickshaw", "car", "truck", "bus", "caravan",
        "trailer", "train", "vehicle fallback", "traffic sign", "traffic light",
    ])
