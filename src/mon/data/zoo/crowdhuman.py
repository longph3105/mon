"""CrowdHuman: person detection in crowds, by Shao et al. (Megvii, 2018).

Stored in ``crowdhuman/`` in the detection layout (``mon.data.dataset.detection_layout``; workspace
``data/rules/datasets.md``): ``<split>/images/<ID>.jpg`` (web photos, native sizes up to 10800×7200) and, for ``train``
and ``val``, ``<split>/labels/`` (YOLO), ``<split>/annotations.json`` (COCO), and upstream's odgt file.
``test`` has no released labels.

Upstream labels each person with a full-body, a visible-region, and a head box. ``boxes`` are the **full-body** boxes,
the paper's main benchmark: they include occluded parts and are clipped to the image. The COCO file has all three as
released (``fbox``, ``vbox``, ``hbox``).

Warning:
    Images have ignored regions (crowds, reflections, statues, …) that may show unlabelled people. The YOLO labels
    leave them out; the COCO files have them as ``iscrowd`` boxes, so use those for scoring. No image is in two
    splits; one pair of ``train`` and 12 pairs of ``test`` images are byte-identical. At
    least five photos are also in ``widerperson`` at other sizes, one of them in this ``test`` and its ``train``.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> "crowdhuman" in DATASETS.names(tasks=Task.DETECT)
    True
    >>> CrowdHuman.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True

References:
    - Shao et al., "CrowdHuman: A Benchmark for Detecting Human in a Crowd", arXiv 2018.
      https://arxiv.org/abs/1805.00123, https://www.crowdhuman.org
    - Built by ``make_crowdhuman.sh`` inside the dataset folder.
"""

__all__ = [
    "CrowdHuman",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, register_dataset
from mon.data.structures import ClassList


@register_dataset("crowdhuman", tasks={Task.DETECT})
class CrowdHuman(FolderDataset):
    """CrowdHuman: 15,000 train / 4,370 val images (339,565 / 99,481 full-body boxes), 5,018 test images, no labels."""

    folder  = "crowdhuman"
    layout  = {
        **detection_layout("train", "val"),
        Split.TEST: {"image": Modality("test/images")},
    }
    classes = ClassList.from_names(["person"])
