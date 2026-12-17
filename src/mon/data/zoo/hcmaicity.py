"""HCMC AI City 2020: vehicle detection in traffic-camera frames, from Ho Chi Minh City's AI Challenge 2020.

Built by ``make_hcmaicity_2020_vehicle_count.sh`` in ``hcmaicity_2020_vehicle_count/``, in the detection layout
(``mon.data.dataset.detection_layout``; workspace ``data/rules/datasets.md``): ``train/images/<cam>_<k>.jpg``
(450×450, squeezed from 1280×720), ``train/labels/`` (YOLO) and ``train/annotations.json`` (COCO). 8,104 images from
25 videos, 69,767 boxes, 5 classes. The contest's counting videos, with their zones and directions, are kept in
``test/`` (25) and ``test_sample/`` (2) and not read here: the organizers released no counts for them.

Warning:
    The images are frames of the ``test/`` videos, so those videos are not unseen data for a model trained here. There
    is no val split: hold out whole cameras, because frames of a video are near-duplicates. 139 groups of images are
    byte-identical, mostly with different boxes (``duplicates.txt``). ``btc`` is not a contest class and is not
    explained upstream; its boxes look like three-wheelers and carts.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("hcmaicity_2020_vehicle_count").meta["tasks"] == {Task.DETECT}
    True
    >>> HCMAICity2020VehicleCount.splits() == {Split.TRAIN}
    True

References:
    - https://github.com/hcmcaic/ai-challenge-2020 (no license stated)
    - Built by ``make_hcmaicity_2020_vehicle_count.sh`` inside the dataset folder.
"""

__all__ = [
    "HCMAICity2020VehicleCount",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, detection_layout, register_dataset
from mon.data.structures import ClassList


@register_dataset("hcmaicity_2020_vehicle_count", tasks={Task.DETECT})
class HCMAICity2020VehicleCount(FolderDataset):
    """HCMC AI City 2020: 8,104 labelled traffic-camera frames (69,767 boxes), 5 classes; train only."""

    folder  = "hcmaicity_2020_vehicle_count"
    layout  = detection_layout("train")
    classes = ClassList.from_names(["bike", "car", "bus", "truck", "btc"])
