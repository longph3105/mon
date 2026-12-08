"""UA-DETRACT: vehicle detection (and tracking) in traffic-camera video, 4 classes.

Stored in the detection layout (``mon.data.dataset.detection_layout``; workspace ``data/rules/datasets.md``): each
labelled frame is ``<split>/images/<seq>_img<NNNNN>.jpg`` (960×540) with YOLO labels in ``<split>/labels/``
(``car``, ``bus``, ``van``, ``others``). Sequences are split as upstream (60 train, 40 test); frames are
consecutive video frames, so the samples of a sequence are highly correlated. The upstream per-sequence XMLs
(track ids, attributes, weather, ignored regions) are kept in ``<split>/seq/`` and not read by this class.

Warning:
    Each sequence has ignored regions with unlabelled vehicles. The YOLO labels leave them out; the COCO
    ``<split>/annotations.json`` adds them to every frame as ``iscrowd`` boxes, so use it for scoring. 1,706 train
    and 173 test frames have no labels upstream and aren't stored. 28 sequences (16 train, 12 test) are at night.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("ua_detrac").meta["tasks"] == {Task.DETECT}
    True
    >>> UADETRAC.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Wen et al., "UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking", CVIU 2020.
      https://sites.google.com/view/daweidu/projects/ua-detrac
    - Built by ``make_ua_detrac.sh`` inside the dataset folder (from the authors' Google Drive release).
"""

__all__ = [
    "UADETRAC",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, detection_layout, register_dataset
from mon.data.structures import ClassList


@register_dataset("ua_detrac", tasks={Task.DETECT})
class UADETRAC(FolderDataset):
    """UA-DETRACT: 82,085 train / 56,167 test labelled frames (598,281 / 675,774 boxes), 4 classes."""

    folder  = "ua_detrac"
    layout  = detection_layout("train", "test")
    classes = ClassList.from_names(["car", "bus", "van", "others"])
