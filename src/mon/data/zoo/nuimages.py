"""nuImages v1.0: 2D detection and instance segmentation on nuScenes camera keyframes (1600×900), 23 classes.

Stored as released (the nuImages devkit dataroot: ``samples/``, ``sweeps/``, ``v1.0-{train,val,test,mini}/``) plus a
detection view, ``det/`` (workspace ``data/rules/datasets.md``):

- ``det/<split>/images.txt``: the split's keyframes, one per sample, as ``nuimages/samples/<cam>/<stem>.jpg``
  (relative to the datasets folder), so no image is stored twice.
- ``det/<split>/labels/<stem>.txt``: YOLO boxes from ``object_ann.json``, label id = position in ``CLASSES``.
- ``det/<split>/annotations.json``: the same boxes in COCO format (category id = label id + 1), with each object's
  instance mask (COCO RLE; 3,706 of 693,782 objects have none), its attributes, and the upstream tokens. Not read
  by this class.
- ``det/classes.txt``: ``CLASSES``.

Only ``train`` (67,279 images, 557,709 boxes) and ``val`` (16,445 images, 136,073 boxes) have a view: test labels
are withheld (``v1.0-test`` has the 9,752 test samples). The two surface classes, ``flat.driveable_surface`` and
``vehicle.ego`` (``surface_ann.json``, semantic masks), are left out; so are 6 object annotations labelled
``vehicle.ego`` and 1 box with zero area after clipping to the image. The 12 sweeps per sample in ``sweeps/`` have no
labels.

Warning:
    nuImages ``v1.0-mini`` (50 samples) is part of ``train``: never train on ``train`` and test on ``mini``.
    nuImages and nuScenes come from the same fleet and cities but are separate recordings.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("nuimages").meta["tasks"] == {Task.DETECT}
    True
    >>> NuImages.splits() == {Split.TRAIN, Split.VAL}
    True
    >>> len(NuImages.classes), NuImages.classes.names[0]
    (23, 'animal')

References:
    - Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving", CVPR 2020 (nuImages: 2020 release).
      https://www.nuscenes.org/nuimages
    - Built by ``make_nuimages.sh`` inside the dataset folder (from the official v1.0 packages).
"""

__all__ = [
    "CLASSES",
    "NuImages",
]

from mon.core.enums import Split, Task
from mon.data.dataset import Modality, SharedImageDataset, register_dataset
from mon.data.structures import ClassList

CLASSES = [
    "animal",
    "human.pedestrian.adult",
    "human.pedestrian.child",
    "human.pedestrian.construction_worker",
    "human.pedestrian.personal_mobility",
    "human.pedestrian.police_officer",
    "human.pedestrian.stroller",
    "human.pedestrian.wheelchair",
    "movable_object.barrier",
    "movable_object.debris",
    "movable_object.pushable_pullable",
    "movable_object.trafficcone",
    "static_object.bicycle_rack",
    "vehicle.bicycle",
    "vehicle.bus.bendy",
    "vehicle.bus.rigid",
    "vehicle.car",
    "vehicle.construction",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
    "vehicle.motorcycle",
    "vehicle.trailer",
    "vehicle.truck",
]


@register_dataset("nuimages", tasks={Task.DETECT})
class NuImages(SharedImageDataset):
    """nuImages detection: 67,279 train / 16,445 val keyframes (557,709 / 136,073 boxes), 23 classes."""

    folder       = "nuimages"
    layout       = {
        s: {
            "image":   Modality(f"det/{s.value}/images.txt"),
            "objects": Modality(f"det/{s.value}/labels", kind="yolo"),
        }
        for s in (Split.TRAIN, Split.VAL)
    }
    image_source = "nuimages"
    classes      = ClassList.from_names(CLASSES)
