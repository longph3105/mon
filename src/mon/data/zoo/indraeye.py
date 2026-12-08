"""IndraEye: aerial (drone) object detection in visible (EO) and thermal (IR) images, day and night, 12 classes.

Stored once under ``indraeye/`` with one detection layout per sensor (workspace ``data/rules/datasets.md``):
``<sensor>/<split>/images/``, ``labels/`` (YOLO) and ``annotations.json`` (COCO), ``sensor`` = ``eo`` or ``ir``.
The EO and IR images are separate captures, not aligned pairs, so each sensor is its own dataset here:
``indraeye_eo`` (2,026 train / 60 val images) and ``indraeye_ir`` (2,963 / 58). Classes come from ``classes.txt``.

Warning:
    Upstream's "ignore" regions are left out of the YOLO labels (they read as background) and kept in each
    ``annotations.json`` as crowd boxes; each COCO image also has a ``time`` field (``day`` / ``night``). Image sizes
    differ (1280×720, 1280×634, 1000×530). Ten IR frames upstream puts in both splits are kept in val only.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("indraeye_ir").meta["tasks"] == {Task.DETECT}
    True
    >>> IndraEyeEO.splits() == IndraEyeIR.splits() == {Split.TRAIN, Split.VAL}
    True
    >>> IndraEyeIR.layout[Split.VAL]["objects"].dir
    'ir/val/labels'

References:
    - Manjunath et al., "IndraEye: Infrared Electro-Optical UAV-based Perception Dataset for Robust Downstream
      Tasks", 2024. https://github.com/airl-iisc/IndraEye
    - Built by ``indraeye/make_indraeye.sh`` (from the authors' Google Drive folder).
"""

__all__ = [
    "IndraEyeEO",
    "IndraEyeIR",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, register_dataset
from mon.data.structures import ClassList

CLASSES = ["backhoe loader", "bicycle", "bus", "car", "cargo trike", "motorcycle", "person", "rickshaw",
           "small truck", "tractor", "truck", "van"]


def _layout(sensor: str) -> dict[Split, dict[str, Modality]]:
    return {
        Split(s): {
            "image":   Modality(f"{sensor}/{s}/images"),
            "objects": Modality(f"{sensor}/{s}/labels", kind="yolo"),
        }
        for s in ("train", "val")
    }


@register_dataset("indraeye_eo", tasks={Task.DETECT})
class IndraEyeEO(FolderDataset):
    """IndraEye EO (visible): 2,026 train / 60 val images (74,440 / 2,447 boxes), 12 classes."""

    folder  = "indraeye"
    layout  = _layout("eo")
    classes = ClassList.from_names(CLASSES)


@register_dataset("indraeye_ir", tasks={Task.DETECT})
class IndraEyeIR(FolderDataset):
    """IndraEye IR (thermal): 2,963 train / 58 val images (50,968 / 1,188 boxes), 12 classes."""

    folder  = "indraeye"
    layout  = _layout("ir")
    classes = ClassList.from_names(CLASSES)
