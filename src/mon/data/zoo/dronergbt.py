"""DroneRGBT: crowd counting in aligned RGB and thermal drone images, by the VisDrone team (ACCV 2020).

Stored in ``dronergbt/`` in the crowd counting layout (``mon.data.dataset.counting_layout``; workspace
``data/rules/datasets.md``) plus thermal images: ``<split>/images/<n>.jpg`` and ``<split>/infrared/<n>.jpg`` (640×512,
same names) share ``<split>/points/<n>.txt`` (``x y`` per person, in pixels). Samples are
``{"image", "infrared", "points", "meta"}``; the count is ``len(sample["points"])``.

Warning:
    The points were marked on the thermal images, so a person invisible in a dark RGB image still has a point. Train
    and test reuse the same numbers as names for different images.

Examples:
    >>> from mon.core.enums import Split, Task
    >>> from mon.data.dataset import DATASETS
    >>> DATASETS.entry("dronergbt").meta["tasks"] == {Task.COUNT}
    True
    >>> DroneRGBT.splits() == {Split.TRAIN, Split.TEST}
    True

References:
    - Peng et al., "RGB-T Crowd Counting from Drone: A Benchmark and MMCCN Network", ACCV 2020.
      https://github.com/VisDrone/DroneRGBT
    - Built by ``make_dronergbt.sh`` inside the dataset folder.
"""

__all__ = [
    "DroneRGBT",
]

from mon.core.enums import Task
from mon.data.dataset import FolderDataset, Modality, counting_layout, register_dataset


@register_dataset("dronergbt", tasks={Task.COUNT})
class DroneRGBT(FolderDataset):
    """DroneRGBT: 1,807 train / 1,800 test RGB-thermal pairs (121,558 / 54,391 people)."""

    folder = "dronergbt"
    layout = {
        s: {"image": m["image"], "infrared": Modality(f"{s.value}/infrared"), "points": m["points"]}
        for s, m in counting_layout("train", "test").items()
    }
