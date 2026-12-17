"""WiderPerson: dense pedestrian detection in web images of many kinds of scenes.

Stored in the detection layout (``mon.data.dataset.detection_layout``; workspace ``data/rules/datasets.md``):
``<split>/images/`` (native sizes, up to 6016 pixels wide) with YOLO labels in ``<split>/labels/`` and
``<split>/annotations.json`` (COCO). The three classes are upstream's labels 1–3. ``test`` has no released labels
(``{"image", "meta"}`` samples). The upstream label files and MATLAB evaluation code are kept in the folder, not read.

Warning:
    Images also have regions that aren't single persons, 3,649 ignore regions (posters, statues, shadows) and 9,640
    crowds: the YOLO labels leave them out; the COCO files have them as ``iscrowd`` boxes, so use those for scoring.
    The official evaluation counts pedestrians only and ignores riders and partially visible persons too. Pedestrian
    boxes are full-body, with a fixed width-to-height ratio of 0.41. Some photos repeat across splits in other
    encodings (at least 1 train-val, 3 train-test, and 1 val-test pair).

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("widerperson").meta["tasks"] == {Task.DETECT}
    True
    >>> WiderPerson.splits() == {Split.TRAIN, Split.VAL, Split.TEST}
    True

References:
    - Zhang et al., "WiderPerson: A Diverse Dataset for Dense Pedestrian Detection in the Wild", IEEE TMM 2019.
      http://www.cbsr.ia.ac.cn/users/sfzhang/WiderPerson/
    - Built by ``make_widerperson.sh`` inside the dataset folder (from the official ``WiderPerson.zip``).
"""

__all__ = [
    "WiderPerson",
]

from mon.core.enums import Split, Task
from mon.data.dataset import FolderDataset, Modality, detection_layout, register_dataset
from mon.data.structures import ClassList


@register_dataset("widerperson", tasks={Task.DETECT})
class WiderPerson(FolderDataset):
    """WiderPerson: 8,000 train / 1,000 val images (232,830 / 27,353 boxes), 3 classes, 4,382 unlabeled test images."""

    folder  = "widerperson"
    layout  = {
        **detection_layout("train", "val"),
        Split.TEST: {"image": Modality("test/images")},
    }
    classes = ClassList.from_names(["pedestrian", "rider", "partially-visible person"])
