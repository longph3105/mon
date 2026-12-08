"""TrafficCAM: traffic-flow semantic segmentation from fixed street cameras in eight Indian cities.

Stored in the segmentation layout (workspace ``data/rules/datasets.md``): ``<split>/images/<video>_<frame>.jpg`` with
``<split>/labels/<video>_<frame>.png`` class-id masks (0 background, 1–10 in ``CLASSES`` order); each split's
``annotations.json`` holds the COCO instance polygons, which the dataset doesn't read. Splits are the official
benchmark ones (train 2,264 / val 210 / test 1,530 labelled frames). Two more folders: ``leave_out/`` (12 labelled
videos upstream keeps out of the benchmark) and ``unlabelled/images/`` (58,684 frames for semi-supervised training),
read by ``traffic_cam_unlabelled`` as its ``train`` split. Frames come from 30-frame clips, day, night and fog.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("traffic_cam").meta["tasks"] == {Task.SEGMENT}
    True
    >>> TrafficCAM.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True
    >>> len(TrafficCAM.classes)
    11

References:
    - Deng et al., "TrafficCAM: A Versatile Dataset for Traffic Flow Segmentation", IEEE T-ITS 2025.
      https://math-ml-x.github.io/TrafficCAM/
    - Built by ``make_traffic_cam.sh`` inside the dataset folder (from the authors' Google Drive zips).
"""

__all__ = [
    "CLASSES",
    "TrafficCAM",
    "TrafficCAMUnlabelled",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, register_dataset
from mon.data.structures import ClassList

CLASSES = ["background", "Motor Bike", "Bus", "LMV", "Auto", "Bike", "LCV", "E-rickshaw", "Tractor", "Truck",
           "Pedestrian"]


@register_dataset("traffic_cam", tasks={Task.SEGMENT})
class TrafficCAM(FolderDataset):
    """TrafficCAM: 2,264 train / 210 val / 1,530 test labelled frames, 10 classes plus background."""

    folder  = "traffic_cam"
    layout  = {
        s: {"image": Modality(f"{s.value}/images"), "mask": Modality(f"{s.value}/labels", kind="mask")}
        for s in (Split.TRAIN, Split.VAL, Split.TEST)
    }
    classes = ClassList.from_names(CLASSES)


@register_dataset("traffic_cam_unlabelled", tasks={Task.SEGMENT})
class TrafficCAMUnlabelled(FolderDataset):
    """TrafficCAM unlabelled frames (58,684), for semi-supervised training; no masks."""

    folder = "traffic_cam"
    layout = {Split.TRAIN: {"image": Modality("unlabelled/images")}}
