"""VisDrone: object detection in drone images, by the AISKYEYE team (Tianjin University).

VisDrone2019-DET is stored in ``visdrone2019_det/`` in the detection layout (``mon.data.dataset.detection_layout``;
workspace ``data/rules/datasets.md``): ``<split>/images/<stem>.jpg`` (native sizes, up to 2000×1500),
``<split>/labels/<stem>.txt`` (YOLO, upstream category − 1) and ``<split>/annotations.json`` (COCO, with truncation and
occlusion). ``test`` is upstream's test-dev. Test-challenge has no labels upstream, so it is a separate images-only id
(``visdrone2019_det_challenge``, stored in ``visdrone2019_det/test_challenge/``). The upstream label files are kept in
``<split>/visdrone/`` for the official toolkit and not read here.

Warning:
    Images have ignored regions with unlabelled objects. The YOLO labels leave them out; the COCO
    ``<split>/annotations.json`` has them as ``iscrowd`` boxes, so use it for scoring. 28 of the 548 val images come
    from clips (stem prefix) that also have train images, so val scores may be slightly optimistic; test shares no
    clip number with train or val. VisDrone2019-MOT and -VID use some of the same clips with other splits: train
    images here include frames of MOT val and test-dev sequences.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"visdrone2019_det", "visdrone2019_det_challenge"} <= set(DATASETS.names(tasks=Task.DETECT))
    True
    >>> VisDrone2019DET.splits() == {Split.TRAIN, Split.VAL, Split.TEST} and len(VisDrone2019DET.classes)
    10

References:
    - Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI 2021.
      https://github.com/VisDrone/VisDrone-Dataset
    - Built by ``make_visdrone2019_det.sh`` inside the dataset folder.
"""

__all__ = [
    "VisDrone2019DET",
    "VisDrone2019DETChallenge",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, register_dataset
from mon.data.structures import ClassList

CLASSES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


@register_dataset("visdrone2019_det", tasks={Task.DETECT})
class VisDrone2019DET(FolderDataset):
    """VisDrone2019-DET: 6,471 train / 548 val / 1,610 test images (343,200 / 38,759 / 75,102 boxes), 10 classes."""

    folder  = "visdrone2019_det"
    layout  = detection_layout("train", "val", "test")
    classes = ClassList.from_names(CLASSES)


@register_dataset("visdrone2019_det_challenge", tasks={Task.DETECT})
class VisDrone2019DETChallenge(FolderDataset):
    """VisDrone2019-DET test-challenge: 1,580 test images without labels (the challenge server scored them)."""

    folder = "visdrone2019_det"
    layout = {Split.TEST: {"image": Modality("test_challenge/images")}}
