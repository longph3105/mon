"""LVIS v1: long-tail object detection on the COCO 2017 images, 1,203 classes.

Stored in the detection layout (``mon.data.dataset.detection_layout``; workspace ``data/rules/datasets.md``) without
images: LVIS labels the COCO images again, so ``<split>/images.txt`` names each sample's image in the ``coco``
dataset (one path per line, relative to the datasets folder, e.g. ``coco/train/images/000000000009.jpg``), and
``coco`` must be extracted next to ``lvis``. YOLO labels are in ``<split>/labels/`` (``class cx cy w h``,
normalized); label ids are the LVIS category id − 1 (0–1202). ``classes`` is read from the folder's
``classes.txt`` per instance (as ``ClassFolderDataset`` does), so it is ``None`` on the class.
``train`` and ``val`` are upstream ``lvis_v1_train`` and ``lvis_v1_val``; test-dev and challenge (COCO
test2017, no public labels) aren't built.

Warning:
    LVIS is labelled federatedly: an image's boxes are complete only for the classes it was checked for. A class
    in neither its boxes nor ``neg_category_ids`` may still be in it, and ``not_exhaustive_category_ids`` lists
    classes with some instances unlabelled. The YOLO labels drop this; score with the LVIS API on
    ``<split>/annotations.json`` (the upstream file, with masks; not read by this class). ``val`` holds 15,000
    COCO ``train2017`` images: never score a model trained on ``coco`` on LVIS ``val``.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("lvis").meta["tasks"] == {Task.DETECT}
    True
    >>> LVIS.splits() == {Split.TRAIN, Split.VAL}
    True

References:
    - Gupta et al., "LVIS: A Dataset for Large Vocabulary Instance Segmentation", CVPR 2019.
      https://www.lvisdataset.org
    - Built by ``make_lvis.sh`` inside the dataset folder (from the official v1 annotation zips).
"""

__all__ = [
    "LVIS",
]

import os
from collections.abc import Callable
from typing import Literal

from mon.core.enums import Split, Task
from mon.data.dataset import SharedImageDataset, register_dataset, shared_image_layout
from mon.data.structures import ClassList, Sample


@register_dataset("lvis", tasks={Task.DETECT})
class LVIS(SharedImageDataset):
    """LVIS v1: 100,170 train / 19,809 val COCO images (1,270,141 / 244,707 boxes), 1,203 classes."""

    folder       = "lvis"
    layout       = shared_image_layout("train", "val")
    image_source = "coco"

    def __init__(
        self,
        split     : Split | str,
        *,
        root      : str | os.PathLike[str] | None = None,
        transform : Callable[[Sample], Sample] | None = None,
        on_missing: Literal["error", "skip"] = "error",
    ) -> None:
        super().__init__(split, root=root, transform=transform, on_missing=on_missing)
        path = self.root / "classes.txt"
        if not path.is_file():
            raise FileNotFoundError(f"{type(self).__name__}: classes.txt not found in {self.root}")
        self.classes = ClassList.from_names([n for n in path.read_text().splitlines() if n.strip()])
