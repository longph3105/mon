"""UAVDT: vehicle detection and tracking in drone video, by Du et al. (ECCV 2018).

``uavdt`` (UAVDT-Benchmark-M, for detection and multi-object tracking) is stored in the tracking layout: each sequence
is ``<split>/seq/<seq>/`` (``img1/img<NNNNNN>.jpg``, the official labels in ``gt/``, ``attributes.txt``,
``seqinfo.ini``), plus a detection view, ``<split>/images/<seq>_img<NNNNNN>.jpg`` with ``<split>/labels/`` (YOLO) and
``<split>/annotations.json`` (COCO, with track ids). Samples are frames; track ids are not loaded.

``uavdt_sot`` (UAVDT-Benchmark-S) is stored in the single-object tracking layout
(``mon.data.dataset.SingleObjectDataset``): 50 other sequences, test only, with one labelled vehicle per frame.

Warning:
    Never use ``uavdt_sot`` for detection: the other vehicles in its frames are unlabelled. 274 frames of its
    ``S0301`` are byte-identical to frames of ``uavdt`` train's ``M0202``. ``uavdt`` has ignored regions with
    unlabelled vehicles: the YOLO labels leave them out; the COCO files have them as ``iscrowd`` boxes, so use those
    for scoring. Upstream left frames 572–885 of train's ``M0207`` (busy traffic) and 831–842 of test's ``M0203``
    unlabelled, with no ignored region: drop the first from training. Consecutive frames are near-duplicates: split
    by sequence, not by frame.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"uavdt", "uavdt_sot"} <= set(DATASETS.names(tasks=Task.TRACK))
    True
    >>> UAVDT.splits() == {Split.TRAIN, Split.TEST}, UAVDTSOT.splits() == {Split.TEST}
    (True, True)

References:
    - Du et al., "The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking", ECCV 2018.
      https://sites.google.com/view/grli-uavdt (research use only)
    - Built by ``make_uavdt.sh`` and ``make_uavdt_sot.sh`` inside each dataset folder (images from DatasetNinja's copy).
"""

__all__ = [
    "UAVDT",
    "UAVDTSOT",
]

from mon.core.enums import Task
from mon.data.dataset import (
    FolderDataset, SingleObjectDataset, detection_layout, register_dataset, single_object_layout,
)
from mon.data.structures import ClassList


@register_dataset("uavdt", tasks={Task.TRACK, Task.DETECT})
class UAVDT(FolderDataset):
    """UAVDT: 24,143 train / 16,592 test frames (30 / 20 sequences, 422,911 / 375,884 boxes), 3 vehicle classes."""

    folder  = "uavdt"
    layout  = detection_layout("train", "test")
    classes = ClassList.from_names(["car", "truck", "bus"])


@register_dataset("uavdt_sot", tasks={Task.TRACK})
class UAVDTSOT(SingleObjectDataset):
    """UAVDT-SOT: 37,084 test frames (50 sequences), one target vehicle each."""

    folder  = "uavdt_sot"
    layout  = single_object_layout("test")
    classes = ClassList.from_names(["vehicle"])
