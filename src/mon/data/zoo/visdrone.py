"""VisDrone: detection, tracking, and crowd counting in drone footage, by the AISKYEYE team (Tianjin University).

VisDrone2019-DET is stored in ``visdrone2019_det/`` in the detection layout (``mon.data.dataset.detection_layout``;
workspace ``data/rules/datasets.md``): ``<split>/images/<stem>.jpg`` (native sizes, up to 2000×1500),
``<split>/labels/<stem>.txt`` (YOLO, upstream category − 1) and ``<split>/annotations.json`` (COCO, with truncation and
occlusion). ``test`` is upstream's test-dev. Test-challenge has no labels upstream, so it is a separate images-only id
(``visdrone2019_det_challenge``, stored in ``visdrone2019_det/test_challenge/``). The upstream label files are kept in
``<split>/visdrone/`` for the official toolkit and not read here.

VisDrone2019-MOT is stored in ``visdrone2019_mot/`` in the tracking layout. Each sequence is ``<split>/seq/<seq>/``
(``img1/<frame>.jpg``, upstream's labels as ``gt/gt.txt``, ``seqinfo.ini``), and the labelled splits add the detection
view: ``<split>/images/<seq>_<frame>.jpg``, ``<split>/labels/`` (YOLO) and ``<split>/annotations.json`` (COCO, with
track ids). Samples here are frames; track ids are not loaded. ``test`` is test-dev, and the unlabelled test-challenge
is ``visdrone2019_mot_challenge``.

VisDrone2019-VID (video detection) has the same frames and labels as MOT, so ``visdrone2019_vid/`` stores only the
labels, and ``<split>/images.txt`` names the frames in ``visdrone2019_mot``, which must be extracted next to it. Its
test-challenge frames are ``visdrone2019_mot_challenge``.

VisDrone2019-SOT is stored in ``visdrone2019_sot/`` in the single-object tracking layout: ``<split>/seq/<seq>/`` holds
``img/<frame>.jpg``, ``groundtruth.txt`` (one ``x,y,w,h`` box per frame), and ``attributes.txt`` (12 flags, named in the
root's ``attributes.txt``). Samples are frames with the target's box; ``sequences()`` groups them and ``target_boxes()``
gives a sequence's boxes. ``test`` is test-dev. Test-challenge (``visdrone2019_sot_challenge``) publishes only the
first frame's box, so its samples have no ``boxes``.

VisDrone2020-CC is stored in ``visdrone2020_cc/`` in the crowd counting layout: ``<split>/images/<seq>_<frame>.jpg``
(1920×1080, 30 frames per sequence) and ``train/points/`` (``x y`` per head). Upstream has no test labels, so test
samples have no ``points``. Its images are every tenth frame of ``dronecrowd``, in the same splits, which has the test
labels: never count both.

Warning:
    Images have ignored regions with unlabelled objects. The YOLO labels leave them out; the COCO
    ``<split>/annotations.json`` has them as ``iscrowd`` boxes, so use it for scoring. 28 of the 548 val images come
    from clips (stem prefix) that also have train images, so val scores may be slightly optimistic; test shares no
    clip number with train or val. ``visdrone2019_mot`` uses some of the same clips with other splits:
    ``visdrone2019_det`` train includes near-identical frames of its val and test sequences, so never evaluate a model
    trained on one of them on the other. Consecutive video frames are near-duplicates: split by sequence, not by frame.
    ``visdrone2019_vid`` and ``visdrone2019_mot`` are the same data: never count both. In ``visdrone2019_sot``, 24 test
    frames are also in its test-challenge, and train sequences ``uav0000148_00840_s`` and ``uav0000149_00317_s`` share
    807 frames.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> {"visdrone2019_det", "visdrone2019_det_challenge"} <= set(DATASETS.names(tasks=Task.DETECT))
    True
    >>> {"visdrone2019_mot", "visdrone2019_mot_challenge"} <= set(DATASETS.names(tasks=Task.TRACK))
    True
    >>> VisDrone2019DET.splits() == {Split.TRAIN, Split.VAL, Split.TEST} and len(VisDrone2019DET.classes)
    10

References:
    - Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI 2021.
      https://github.com/VisDrone/VisDrone-Dataset
    - Built by ``make_<id>.sh`` inside each dataset folder.
"""

__all__ = [
    "VisDrone2019DET",
    "VisDrone2019DETChallenge",
    "VisDrone2019MOT",
    "VisDrone2019MOTChallenge",
    "VisDrone2019SOT",
    "VisDrone2019SOTChallenge",
    "VisDrone2019VID",
    "VisDrone2020CC",
]

from mon.core.enums import Split, Task
from mon.data.dataset import (
    FolderDataset, Modality, SharedImageDataset, SingleObjectDataset, counting_layout, detection_layout,
    register_dataset, shared_image_layout, single_object_layout,
)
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


@register_dataset("visdrone2019_mot", tasks={Task.TRACK, Task.DETECT})
class VisDrone2019MOT(FolderDataset):
    """VisDrone2019-MOT: 24,201 train / 2,846 val / 6,635 test frames (56 / 7 / 17 sequences), 10 classes.

    1,105,516 / 114,132 / 307,799 boxes; ``meta.stem`` is ``"<seq>_<frame>"``.
    """

    folder  = "visdrone2019_mot"
    layout  = detection_layout("train", "val", "test")
    classes = ClassList.from_names(CLASSES)


@register_dataset("visdrone2019_mot_challenge", tasks={Task.TRACK, Task.DETECT})
class VisDrone2019MOTChallenge(FolderDataset):
    """VisDrone2019-MOT test-challenge: 6,333 frames (16 sequences) without labels; stem ``"<seq>/img1/<frame>"``."""

    folder = "visdrone2019_mot"
    layout = {Split.TEST: {"image": Modality("test_challenge/seq")}}


@register_dataset("visdrone2019_vid", tasks={Task.DETECT})
class VisDrone2019VID(SharedImageDataset):
    """VisDrone2019-VID: video detection on the frames, boxes, and splits of ``visdrone2019_mot`` (read from there)."""

    folder       = "visdrone2019_vid"
    layout       = shared_image_layout("train", "val", "test")
    image_source = "visdrone2019_mot"
    classes      = ClassList.from_names(CLASSES)


@register_dataset("visdrone2019_sot", tasks={Task.TRACK})
class VisDrone2019SOT(SingleObjectDataset):
    """VisDrone2019-SOT: 69,941 train / 7,046 val / 32,922 test frames (86 / 11 / 35 sequences), one target each.

    Samples are ``{"image", "boxes", "labels", "meta"}`` with one box (class ``target``); ``meta.stem`` is
    ``"<seq>/img/<frame>"``.
    """

    folder  = "visdrone2019_sot"
    layout  = single_object_layout("train", "val", "test")
    classes = ClassList.from_names(["target"])


@register_dataset("visdrone2019_sot_challenge", tasks={Task.TRACK})
class VisDrone2019SOTChallenge(SingleObjectDataset):
    """VisDrone2019-SOT test-challenge: 112,011 frames (60 sequences); ``target_boxes()`` has the first frame only."""

    folder         = "visdrone2019_sot"
    layout         = {Split.TEST: {"image": Modality("test_challenge/seq")}}
    fully_labelled = False


@register_dataset("visdrone2020_cc", tasks={Task.COUNT})
class VisDrone2020CC(FolderDataset):
    """VisDrone2020-CC: 2,460 train frames (82 sequences, 362,727 heads) and 900 test frames (30, no labels)."""

    folder = "visdrone2020_cc"
    layout = {**counting_layout("train"), Split.TEST: {"image": Modality("test/images")}}
