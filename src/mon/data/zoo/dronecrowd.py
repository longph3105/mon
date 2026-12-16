"""DroneCrowd: crowd counting, localization, and tracking in drone clips, by the VisDrone team (CVPR 2021).

Stored in ``dronecrowd/`` in the crowd counting layout (``mon.data.dataset.counting_layout``; workspace
``data/rules/datasets.md``): ``<split>/images/img<SSS><FFF>.jpg`` (1920×1080; sequence, then frame 001–300) and
``<split>/points/`` (``x y`` per head, in pixels). Samples are ``{"image", "points", "meta"}``; the count is
``len(sample["points"])``. The upstream tracks (boxes with person ids, 0-based frames, occlusion flags) are kept in
``<split>/seq/<seq>.xml`` and not read here.

Warning:
    Points leave out occluded people, as upstream counts them. Upstream's val set is 360 test images
    (``val_images.txt``), so there is no val split here: hold out train sequences instead. Frames of a sequence are
    near-duplicates: split by sequence, not by frame. ``visdrone2020_cc`` is every tenth frame of this dataset, in the
    same splits: never count both.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("dronecrowd").meta["tasks"] == {Task.COUNT}
    True
    >>> DroneCrowd.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Wen et al., "Detection, Tracking, and Counting Meets Drones in Crowds: A Benchmark", CVPR 2021.
      https://github.com/VisDrone/DroneCrowd (academic and non-commercial use only)
    - Built by ``make_dronecrowd.sh`` inside the dataset folder.
"""

__all__ = [
    "DroneCrowd",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, counting_layout, register_dataset


@register_dataset("dronecrowd", tasks={Task.COUNT})
class DroneCrowd(FolderDataset):
    """DroneCrowd: 24,600 train / 9,000 test frames (82 / 30 sequences, 3,629,202 / 1,235,078 heads)."""

    folder = "dronecrowd"
    layout = counting_layout("train", "test")
