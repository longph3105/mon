"""BDD100K: driving scenes (1280×720) for detection, semantic segmentation and drivable-area segmentation.

Stored once under ``bdd100k/`` with one subfolder per task (workspace ``data/rules/datasets.md``):

- ``det/``: detection layout, 70,000 / 10,000 / 20,000 images (train / val / test), 10 classes, from the 2018
  per-image labels. Each COCO image keeps ``weather``, ``scene`` and ``timeofday`` (28,028 train images at night).
- ``seg/``: segmentation layout, the 10K subset (6,996 / 998 labelled; 2,000 test images, no labels), Cityscapes'
  19 classes as train ids, 255 = ignore.
- ``drivable/``: segmentation masks for the ``det`` train / val images (0 background, 1 direct, 2 alternative); no
  image copies: ``drivable/<split>/images.txt`` lists ``bdd100k/det/<split>/images/<stem>.jpg``.

Warning:
    ``seg`` images are a separate set: 3,430 of its train images are also ``det`` train images, so don't score a
    detector trained on ``det`` on ``seg`` or the reverse without checking. Six portrait images whose masks are
    landscape are left out of ``seg`` (4 train, 2 val), so val has 998 images, not 1,000.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> BDD100KDet.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True
    >>> {DATASETS.entry(n).meta["tasks"] == {Task.SEGMENT} for n in ("bdd100k_seg", "bdd100k_drivable")}
    {True}
    >>> BDD100KDrivable.classes.names
    ['background', 'direct', 'alternative']

References:
    - Yu et al., "BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning", CVPR 2020.
      https://bdd-data.berkeley.edu
    - Built by ``bdd100k/make_bdd100k.sh`` (from the authors' mirror http://dl.yf.io/bdd100k/).
"""

__all__ = [
    "BDD100KDet",
    "BDD100KDrivable",
    "BDD100KSeg",
    "DET_CLASSES",
]

from mon.core.enums import Split, Task
from mon.core.path import Path
from mon.data.dataset import FolderDataset, Modality, register_dataset
from mon.data.structures import ClassList
from mon.data.zoo.cityscapes import CITYSCAPES_CLASSES

DET_CLASSES = ["person", "rider", "car", "truck", "bus", "train", "motor", "bike", "traffic light", "traffic sign"]


@register_dataset("bdd100k_det", tasks={Task.DETECT})
class BDD100KDet(FolderDataset):
    """BDD100K detection: 70,000 / 10,000 / 20,000 images (1,288,010 / 185,526 / 367,621 boxes), 10 classes."""

    folder  = "bdd100k"
    layout  = {
        s: {"image": Modality(f"det/{s.value}/images"), "objects": Modality(f"det/{s.value}/labels", kind="yolo")}
        for s in (Split.TRAIN, Split.VAL, Split.TEST)
    }
    classes = ClassList.from_names(DET_CLASSES)


@register_dataset("bdd100k_seg", tasks={Task.SEGMENT})
class BDD100KSeg(FolderDataset):
    """BDD100K semantic segmentation: 6,996 train / 998 val images, Cityscapes' 19 classes (train ids, 255 ignore)."""

    folder  = "bdd100k"
    layout  = {
        s: {"image": Modality(f"seg/{s.value}/images"), "mask": Modality(f"seg/{s.value}/labels", kind="mask")}
        for s in (Split.TRAIN, Split.VAL)
    }
    classes = CITYSCAPES_CLASSES


@register_dataset("bdd100k_drivable", tasks={Task.SEGMENT})
class BDD100KDrivable(FolderDataset):
    """BDD100K drivable area: 70,000 train / 10,000 val masks on the ``det`` images (background, direct, alternative).

    The images are read from ``bdd100k/det/`` through ``drivable/<split>/images.txt``.
    """

    folder  = "bdd100k"
    layout  = {
        s: {
            "image": Modality(f"drivable/{s.value}/images.txt"),
            "mask":  Modality(f"drivable/{s.value}/labels", kind="mask"),
        }
        for s in (Split.TRAIN, Split.VAL)
    }
    classes = ClassList.from_names(["background", "direct", "alternative"])

    def _build_index(self, on_missing: str) -> list[tuple[str, dict[str, Path]]]:
        name = type(self).__name__
        listing = self.root / self.modalities["image"].dir
        masks = self.root / self.modalities["mask"].dir
        if not listing.is_file():
            raise FileNotFoundError(f"{name}: image list not found: {listing}")
        images = [self.root.parent / line for line in listing.read_text().splitlines() if line.strip()]
        if not images:
            raise ValueError(f"{name}: no images listed in {listing}")
        missing = [p for p in images if not p.is_file()]
        missing += [p for p in images if not (masks / f"{p.stem}.png").is_file()]
        if missing:
            detail = f"{len(missing)} image or mask file(s) missing (e.g. {[str(p) for p in missing[:3]]})"
            if on_missing == "error":
                raise FileNotFoundError(f"{name} [{self.split.value}]: {detail}")
            skip = {p.stem for p in missing}
            images = [p for p in images if p.stem not in skip]
        return [(p.stem, {"image": p, "mask": masks / f"{p.stem}.png"}) for p in images]
